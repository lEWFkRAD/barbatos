#!/usr/bin/env python3
"""Merge a Hugging Face PEFT full-attention LoRA (`adapter_model.safetensors` + `adapter_config.json`)
directly into a Qwen4-35B-A3B BASALTMF v2 (`.basalt`) model pack without needing BF16 shards.

Why this works cleanly:
  - HF's Harness Adapters (`harness-hub/Qwen4-35B-A3B-*-adapted`) and Modesty's own Track 3B
    LoRA adapters target ONLY the 10 QSA full-attention layers (`3, 7, 11, 15, 19, 23, 27, 31, 35, 39`)
    across `q_proj, k_proj, v_proj, o_proj` (40 tensors total, ~289 MiB in Q8_0).
  - In `.basalt` v2 packs, those 40 matrices live as contiguous raw Q8_0 (`34 B / 32 elems`,
    stored in row-major `[out_features, in_features]` matching PyTorch `Linear.weight`) inside
    the `gguf` section.
  - Because every other section (`experts`, `ple`, `vision/mmproj`, `tokenizer/*`) is copied
    verbatim byte-for-byte, merging any HF Harness LoRA into a fresh `.basalt` takes ~30–60s
    and requires ~2 GB RAM, with zero BF16 download.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

BASALT_TOOLS = Path("/home/jeffrey-watts/model-tests/basalt-inkling-20261121/basalt-0.6-main/tools")
if str(BASALT_TOOLS) not in sys.path:
    sys.path.insert(0, str(BASALT_TOOLS))
from model_file import ModelFile, ModelWriter  # noqa: E402

PROJ_TO_GGUF = {
    "q_proj": "attn_q.weight",
    "k_proj": "attn_k.weight",
    "v_proj": "attn_v.weight",
    "o_proj": "attn_output.weight",
}

LORA_KEY_RE = re.compile(
    r"(?:^|\.)layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.lora_([AB])(?:\.default)?\.weight$"
)


def dequantize_q8_0(buf: bytes, out_features: int, in_features: int) -> np.ndarray:
    """Dequantize raw GGML Q8_0 bytes into FP32 `[out_features, in_features]`."""
    n_elems = out_features * in_features
    nb = n_elems // 32
    expected = nb * 34
    if len(buf) != expected:
        raise ValueError(f"Q8_0 byte mismatch: got {len(buf)}, expected {expected} for [{out_features}, {in_features}]")
    raw = np.frombuffer(buf, dtype=np.uint8).reshape(nb, 34)
    scales = np.frombuffer(raw[:, :2].tobytes(), dtype=np.float16).astype(np.float32).reshape(nb, 1)
    qs = raw[:, 2:].view(np.int8).astype(np.float32)
    return (qs * scales).reshape(out_features, in_features)


def quantize_q8_0(arr: np.ndarray) -> bytes:
    """Quantize FP32 `[out_features, in_features]` back to exact GGML Q8_0 (`34 B / 32 elems`)."""
    x = np.asarray(arr, dtype=np.float32).reshape(-1, 32)
    amax = np.max(np.abs(x), axis=1, keepdims=True)
    d = np.where(amax > 0.0, amax / 127.0, 0.0).astype(np.float32)
    d_f16 = d.astype(np.float16)
    d_eff = d_f16.astype(np.float32)
    inv = np.where(d_eff > 0.0, 1.0 / d_eff, 0.0)
    q = np.clip(np.rint(x * inv), -127, 127).astype(np.int8)
    out = np.empty((x.shape[0], 34), dtype=np.uint8)
    out[:, :2] = np.frombuffer(d_f16.tobytes(), dtype=np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def load_safetensors_dict(path: Path) -> dict[str, np.ndarray]:
    """Minimal zero-dependency safetensors reader supporting F32, F16, and BF16."""
    data = path.read_bytes()
    hdr_len = struct.unpack("<Q", data[:8])[0]
    hdr = json.loads(data[8 : 8 + hdr_len].decode("utf-8"))
    base = 8 + hdr_len
    tensors: dict[str, np.ndarray] = {}
    for k, info in hdr.items():
        if k == "__metadata__":
            continue
        dtype = info["dtype"]
        shape = tuple(int(d) for d in info["shape"])
        s, e = info["data_offsets"]
        raw = memoryview(data)[base + s : base + e]
        if dtype == "F32":
            arr = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        elif dtype == "F16":
            arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
        elif dtype == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16)
            u32 = u16.astype(np.uint32) << 16
            arr = u32.view(np.float32).reshape(shape)
        else:
            raise ValueError(f"Unsupported safetensors dtype {dtype!r} for {k}")
        tensors[k] = arr
    return tensors


def parse_lora_pairs(
    adapter_dir: Path,
    *,
    scale_override: float | None = None,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], float, dict[str, Any]]:
    """Load `(lora_A, lora_B)` pairs mapped to `.basalt` `blk.<L>.<gguf_suffix>` names."""
    cfg_path = adapter_dir / "adapter_config.json"
    st_path = adapter_dir / "adapter_model.safetensors"
    if not st_path.is_file():
        raise FileNotFoundError(f"Missing {st_path}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    rank = int(cfg.get("r") or 32)
    alpha = float(cfg.get("lora_alpha") or rank)
    use_rslora = bool(cfg.get("use_rslora", False))
    scaling = (alpha / (rank ** 0.5)) if use_rslora else (alpha / float(rank))
    if scale_override is not None:
        scaling *= float(scale_override)

    raw_tensors = load_safetensors_dict(st_path)
    by_target: dict[str, dict[str, np.ndarray]] = {}
    unmatched: list[str] = []
    for k, arr in raw_tensors.items():
        m = LORA_KEY_RE.search(k)
        if not m:
            unmatched.append(k)
            continue
        layer = int(m.group(1))
        proj = m.group(2)
        side = m.group(3)  # 'A' or 'B'
        dst = f"blk.{layer}.{PROJ_TO_GGUF[proj]}"
        by_target.setdefault(dst, {})[side] = arr

    pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for dst, parts in sorted(by_target.items()):
        if "A" not in parts or "B" not in parts:
            raise ValueError(f"Incomplete LoRA pair for {dst}: got keys {list(parts.keys())}")
        pairs[dst] = (parts["A"], parts["B"])
    if not pairs:
        raise ValueError(f"No Qwen4 self_attn LoRA tensors found in {st_path} (unmatched={len(unmatched)})")
    info = {
        "adapter_dir": str(adapter_dir),
        "r": rank,
        "lora_alpha": alpha,
        "use_rslora": use_rslora,
        "effective_scaling": round(scaling, 6),
        "matched_targets": len(pairs),
        "unmatched_tensors": len(unmatched),
    }
    return pairs, scaling, info


def merge_lora_into_basalt(
    base_pack: Path,
    adapter_dir: Path,
    out_pack: Path | None,
    *,
    scale_override: float | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    pairs, scaling, adapter_info = parse_lora_pairs(adapter_dir, scale_override=scale_override)

    mf = ModelFile(str(base_pack))
    meta = json.loads(mf.read("meta").decode("utf-8"))
    if meta.get("arch") != "qwen4_moe":
        raise ValueError(f"Expected arch='qwen4_moe', got {meta.get('arch')!r}")
    tensors_meta = meta.get("tensors") or {}
    gguf_off, gguf_size = mf.section("gguf")

    # Plan in-section replacements keyed by exact byte offset inside `gguf`
    replacements: list[tuple[int, int, str, np.ndarray, np.ndarray]] = []
    rel_deltas: list[dict[str, Any]] = []
    for dst, (lora_a, lora_b) in pairs.items():
        tinfo = tensors_meta.get(dst)
        if not tinfo:
            raise KeyError(f"Base pack missing target tensor {dst}")
        if tinfo.get("section") != "gguf" or tinfo.get("type") != "Q8_0":
            raise ValueError(f"Tensor {dst} must be Q8_0 in gguf section, got {tinfo}")
        # Pack stores GGUF shape reversed (`[in_features, out_features]`)
        in_f, out_f = int(tinfo["shape"][0]), int(tinfo["shape"][1])
        if lora_b.shape[0] != out_f or lora_a.shape[1] != in_f or lora_b.shape[1] != lora_a.shape[0]:
            raise ValueError(
                f"Shape mismatch for {dst}: pack expects [{out_f}, {in_f}], "
                f"LoRA B={lora_b.shape} @ A={lora_a.shape}"
            )
        replacements.append((int(tinfo["offset"]), int(tinfo["bytes"]), dst, lora_a, lora_b))
    replacements.sort(key=lambda x: x[0])

    if dry_run:
        # Verify one representative tensor roundtrip + delta norm without writing 34 GiB
        with open(base_pack, "rb") as f:
            for off, nbytes, dst, la, lb in replacements:
                f.seek(gguf_off + off)
                raw = f.read(nbytes)
                in_f, out_f = int(tensors_meta[dst]["shape"][0]), int(tensors_meta[dst]["shape"][1])
                w = dequantize_q8_0(raw, out_f, in_f)
                dw = (lb @ la) * np.float32(scaling)
                rel = float(np.linalg.norm(dw) / max(float(np.linalg.norm(w)), 1e-8))
                rel_deltas.append({"tensor": dst, "shape": [out_f, in_f], "rel_l2_delta": round(rel, 6)})
        return {
            "mode": "dry_run",
            "base_pack": str(base_pack),
            "adapter": adapter_info,
            "verified_tensors": len(rel_deltas),
            "mean_rel_l2_delta": round(sum(r["rel_l2_delta"] for r in rel_deltas) / len(rel_deltas), 6),
            "max_rel_l2_delta": max(r["rel_l2_delta"] for r in rel_deltas),
            "sample": rel_deltas[:6],
            "elapsed_s": round(time.time() - t0, 2),
        }

    if out_pack is None:
        raise ValueError("--out is required when not using --dry-run")
    out_pack.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_pack.with_suffix(out_pack.suffix + f".tmp.{os.getpid()}")

    writer = ModelWriter(str(tmp_out))
    try:
        for sec_name in mf.names():
            if sec_name == "meta":
                continue
            sec_off, sec_size = mf.section(sec_name)
            if sec_name != "gguf":
                print(f"[merge-lora] Copying section `{sec_name}` ({sec_size / (1 << 30):.2f} GiB)...", flush=True)
                writer.add_file(sec_name, str(base_pack), offset=sec_off, size=sec_size)
                continue

            # Stream `gguf` section while patching the 40 attention Q8_0 matrices in-place
            print(f"[merge-lora] Streaming & patching `gguf` ({len(replacements)} Q8_0 tensors)...", flush=True)
            dst_off = writer._start("gguf")
            h = hashlib.sha256()
            cursor = 0
            chunk_sz = 32 << 20
            with open(base_pack, "rb") as src_f:
                for off, nbytes, dst, la, lb in replacements:
                    # Copy unchanged bytes before this tensor
                    if off > cursor:
                        src_f.seek(sec_off + cursor)
                        left = off - cursor
                        while left > 0:
                            b = src_f.read(min(chunk_sz, left))
                            if not b:
                                raise IOError("Short read copying gguf gap")
                            h.update(b)
                            writer.f.write(b)
                            left -= len(b)
                    # Read, dequantize, add LoRA delta, requantize
                    src_f.seek(sec_off + off)
                    raw = src_f.read(nbytes)
                    in_f, out_f = int(tensors_meta[dst]["shape"][0]), int(tensors_meta[dst]["shape"][1])
                    w = dequantize_q8_0(raw, out_f, in_f)
                    dw = (lb @ la) * np.float32(scaling)
                    rel = float(np.linalg.norm(dw) / max(float(np.linalg.norm(w)), 1e-8))
                    rel_deltas.append({"tensor": dst, "rel_l2_delta": round(rel, 6)})
                    patched = quantize_q8_0(w + dw)
                    assert len(patched) == nbytes
                    h.update(patched)
                    writer.f.write(patched)
                    cursor = off + nbytes

                # Copy trailing bytes of `gguf`
                if cursor < sec_size:
                    src_f.seek(sec_off + cursor)
                    left = sec_size - cursor
                    while left > 0:
                        b = src_f.read(min(chunk_sz, left))
                        if not b:
                            raise IOError("Short read copying gguf tail")
                        h.update(b)
                        writer.f.write(b)
                        left -= len(b)

            writer.entries.append(("gguf", dst_off, sec_size, h.digest()))

        # Record provenance in `meta`
        meta["merged_harness_lora"] = {
            **adapter_info,
            "merged_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "mean_rel_l2_delta": round(sum(r["rel_l2_delta"] for r in rel_deltas) / len(rel_deltas), 6),
            "max_rel_l2_delta": max(r["rel_l2_delta"] for r in rel_deltas),
        }
        writer.add_bytes("meta", json.dumps(meta, indent=2).encode("utf-8"))
        writer.close()
        os.replace(tmp_out, out_pack)
    except Exception:
        try:
            writer.f.close()
        except Exception:
            pass
        tmp_out.unlink(missing_ok=True)
        raise

    return {
        "mode": "merged",
        "base_pack": str(base_pack),
        "out_pack": str(out_pack),
        "adapter": adapter_info,
        "patched_tensors": len(rel_deltas),
        "mean_rel_l2_delta": meta["merged_harness_lora"]["mean_rel_l2_delta"],
        "max_rel_l2_delta": meta["merged_harness_lora"]["max_rel_l2_delta"],
        "elapsed_s": round(time.time() - t0, 2),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Merge HF PEFT full-attention LoRA into a Qwen4-35B-A3B .basalt pack.")
    ap.add_argument("--base-pack", type=Path, required=True, help="Source Qwen4 BASALTMF v2 .basalt pack")
    ap.add_argument("--adapter-dir", type=Path, required=True, help="Directory with adapter_config.json + adapter_model.safetensors")
    ap.add_argument("--out", type=Path, default=None, help="Output .basalt path")
    ap.add_argument("--scale", type=float, default=1.0, help="Multiplier on LoRA alpha/r scaling (default 1.0)")
    ap.add_argument("--dry-run", action="store_true", help="Verify shapes & compute relative delta norms without writing pack")
    args = ap.parse_args(argv)

    rep = merge_lora_into_basalt(
        args.base_pack,
        args.adapter_dir,
        args.out,
        scale_override=args.scale,
        dry_run=args.dry_run,
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
