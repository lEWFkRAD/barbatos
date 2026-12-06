#!/usr/bin/env python3
"""Offline Isometric Orthogonal Procrustes Trainer for Level 3 Plato's Key (`2304 <-> 2048`).

Runs 100% on CPU + NVMe (0% GPU impact to prod!).
Reads exact BF16 unembedding (`output.weight`) + tokenizers + `meta` SHA-256 from both `.basalt` packs,
aligns the shared UTF-8 anchor vocabulary (85% train / 15% blind held-out validation) plus any paired
hidden states in `dual_motor_journal.jsonl` via closed-form Stiefel-manifold Orthogonal Procrustes:

    M = E_B^T E_A = U Sigma V^T
    W_{A->B} = U V^T  (2048 x 2304, W W^T = I_2048)
    W_{B->A} = V U^T  (2304 x 2048, W^T W = I_2048)

Exports version-pinned `.pkey` (`PKEY0001`, BF16, SHA-256 footer) readable directly by Rust
`barbatos_core::coupling::PlatosKeyBridge::load_file` and `PlatosKeyGpu::upload`.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import pathlib
import struct
import sys
import time

import numpy as np

BASALT_TOOLS = pathlib.Path("/home/jeffrey-watts/model-tests/basalt-inkling-20261121/basalt-0.6-main/tools")
sys.path.insert(0, str(BASALT_TOOLS))
from model_file import ModelFile  # noqa: E402

PKEY_MAGIC = b"PKEY0001"
PKEY_FLAG_BF16 = 1


def _bytes_to_unicode_inv() -> dict[str, int]:
    """Standard GPT-2 / HuggingFace ByteLevel BPE unicode char -> raw byte inverse table."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def read_section_bytes(pack_path: str, mf: ModelFile, name: str) -> bytes:
    off, sz, _sha = mf.sections[name]
    with open(pack_path, "rb") as f:
        f.seek(off)
        return f.read(sz)


def load_inkling_vocab(pack_path: str, mf: ModelFile) -> dict[bytes, int]:
    raw = json.loads(read_section_bytes(pack_path, mf, "tokenizer/vocab.json"))
    inv = _bytes_to_unicode_inv()
    out: dict[bytes, int] = {}
    skipped_non_bytelevel = 0
    for tok_str, tid in raw.items():
        if tok_str.startswith("<|") and tok_str.endswith("|>"):
            continue
        if not tok_str or any(ch not in inv for ch in tok_str):
            skipped_non_bytelevel += 1
            continue
        b = bytes(inv[ch] for ch in tok_str)
        if b:
            out[b] = int(tid)
    if skipped_non_bytelevel:
        print(f"  [vocab] skipped {skipped_non_bytelevel} non-ByteLevel tokens from Inkling vocab.json")
    return out


def load_qwen4_vocab(pack_path: str, mf: ModelFile) -> dict[bytes, int]:
    raw = read_section_bytes(pack_path, mf, "tokenizer/tiktoken.model").decode("utf-8")
    out: dict[bytes, int] = {}
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 2:
            continue
        b = base64.b64decode(parts[0])
        out[b] = int(parts[1])
    return out


def read_bf16_rows(pack_path: str, mf: ModelFile, meta: dict, tensor_name: str, row_ids: np.ndarray) -> np.ndarray:
    """Read selected rows from a BF16 [dim, vocab] (row-major [vocab, dim]) tensor in `gguf`."""
    tinfo = meta["tensors"][tensor_name]
    if tinfo.get("type") != "BF16":
        raise ValueError(f"{pack_path}:{tensor_name} expected type BF16, got {tinfo.get('type')!r}")
    dim, vocab = int(tinfo["shape"][0]), int(tinfo["shape"][1])
    gguf_off, gguf_sz, _gguf_sha = mf.sections["gguf"]
    rel_off = int(tinfo["offset"])
    expected_bytes = vocab * dim * 2
    if rel_off < 0 or rel_off + expected_bytes > gguf_sz:
        raise ValueError(
            f"{pack_path}:{tensor_name} range [{rel_off}, {rel_off + expected_bytes}) exceeds gguf section ({gguf_sz} B)"
        )
    t_base = gguf_off + rel_off
    mm = np.memmap(pack_path, dtype=np.uint16, mode="r", offset=t_base, shape=(vocab, dim))
    u16 = np.array(mm[row_ids], dtype=np.uint16)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    round_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    out = ((u32 + round_bias) >> np.uint32(16)).astype(np.uint16)
    if np.isnan(f32).any():
        out = np.where(np.isnan(f32), np.uint16(0x7FC0), out).astype(np.uint16)
    return out


def save_pkey(
    out_path: str,
    w_a_to_b: np.ndarray,
    w_b_to_a: np.ndarray,
    sha_a: str,
    sha_b: str,
    g_max: float = 0.25,
    bias_g: float = -6.0,
    lambda_div: float = 0.75,
) -> str:
    dim_b, dim_a = w_a_to_b.shape
    assert w_b_to_a.shape == (dim_a, dim_b)
    hdr = bytearray()
    hdr += PKEY_MAGIC
    hdr += struct.pack("<IIfffI", dim_a, dim_b, g_max, bias_g, lambda_div, PKEY_FLAG_BF16)
    sa = sha_a.encode("ascii")[:64].ljust(64, b"\x00")
    sb = sha_b.encode("ascii")[:64].ljust(64, b"\x00")
    hdr += sa + sb
    payload = bytes(hdr) + f32_to_bf16_u16(w_a_to_b).tobytes() + f32_to_bf16_u16(w_b_to_a).tobytes()
    digest = hashlib.sha256(payload).digest()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(payload)
        f.write(digest)
    return digest.hex()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--inkling",
        default="/home/jeffrey-watts/model-tests/basalt-inkling-20261121/models/Inkling-2-Mini-Uncensored-Onyx-RSI-v7-TIR-s5-DFlash2-NVFP4-q8coda.basalt",
    )
    ap.add_argument(
        "--qwen4",
        default="/home/jeffrey-watts/models/Qwen4-35B-A3B-Looped-Gen4-NVFP4-q8coda.basalt",
    )
    ap.add_argument("--journal", default="/home/jeffrey-watts/barbatos/dual_motor_journal.jsonl")
    ap.add_argument("--tensor", default="output.weight", choices=["output.weight", "token_embd.weight"])
    ap.add_argument("--out", default="/home/jeffrey-watts/barbatos/platos_key_v1.pkey")
    args = ap.parse_args()

    t0 = time.perf_counter()
    mf_a = ModelFile(args.inkling)
    mf_b = ModelFile(args.qwen4)
    sha_a = mf_a.sections["meta"][2].hex()
    sha_b = mf_b.sections["meta"][2].hex()
    meta_a = json.loads(read_section_bytes(args.inkling, mf_a, "meta"))
    meta_b = json.loads(read_section_bytes(args.qwen4, mf_b, "meta"))

    vocab_a = load_inkling_vocab(args.inkling, mf_a)
    vocab_b = load_qwen4_vocab(args.qwen4, mf_b)
    max_va = int(meta_a["tensors"][args.tensor]["shape"][1])
    max_vb = int(meta_b["tensors"][args.tensor]["shape"][1])

    shared = sorted(
        (b, vocab_a[b], vocab_b[b])
        for b in (vocab_a.keys() & vocab_b.keys())
        if vocab_a[b] < max_va and vocab_b[b] < max_vb and len(b) >= 2
    )
    print(f"Inkling vocab={len(vocab_a)}, Qwen4 vocab={len(vocab_b)}, shared anchors (len>=2)={len(shared)}")
    if len(shared) < 1000:
        raise SystemExit(f"Too few shared anchor tokens: {len(shared)}")

    rng = np.random.default_rng(20261204)
    perm = rng.permutation(len(shared))
    n_val = min(5000, len(shared) // 7)
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    ids_a_all = np.array([s[1] for s in shared], dtype=np.int64)
    ids_b_all = np.array([s[2] for s in shared], dtype=np.int64)

    print(f"Loading BF16 `{args.tensor}` rows for {len(shared)} shared anchors (CPU/NVMe, 0 VRAM)...")
    ea = read_bf16_rows(args.inkling, mf_a, meta_a, args.tensor, ids_a_all)
    eb = read_bf16_rows(args.qwen4, mf_b, meta_b, args.tensor, ids_b_all)

    # Filter out any degenerate zero-norm rows
    na = np.linalg.norm(ea, axis=1)
    nb = np.linalg.norm(eb, axis=1)
    valid_tr = tr_idx[(na[tr_idx] > 1e-6) & (nb[tr_idx] > 1e-6)]
    valid_val = val_idx[(na[val_idx] > 1e-6) & (nb[val_idx] > 1e-6)]

    # Mean-center (fit on train only!) and L2-normalize
    mu_a = ea[valid_tr].mean(axis=0, keepdims=True)
    mu_b = eb[valid_tr].mean(axis=0, keepdims=True)
    ea_tr = ea[valid_tr] - mu_a
    eb_tr = eb[valid_tr] - mu_b
    ea_tr /= np.maximum(np.linalg.norm(ea_tr, axis=1, keepdims=True), 1e-8)
    eb_tr /= np.maximum(np.linalg.norm(eb_tr, axis=1, keepdims=True), 1e-8)

    # Optionally fold in any real paired hidden states from dual_motor_journal.jsonl
    n_journal_pairs = 0
    if args.journal and os.path.exists(args.journal):
        ja_list, jb_list = [], []
        with open(args.journal, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                    ha = row.get("hidden_a_2304")
                    hb = row.get("hidden_b_2048")
                    if isinstance(ha, list) and len(ha) == 2304 and isinstance(hb, list) and len(hb) == 2048:
                        ja_list.append(ha)
                        jb_list.append(hb)
                except Exception:
                    continue
        if ja_list:
            ja = np.array(ja_list, dtype=np.float32)
            jb = np.array(jb_list, dtype=np.float32)
            ja /= np.maximum(np.linalg.norm(ja, axis=1, keepdims=True), 1e-8)
            jb /= np.maximum(np.linalg.norm(jb, axis=1, keepdims=True), 1e-8)
            n_journal_pairs = len(ja_list)
            ea_tr = np.vstack([ea_tr, ja * 2.0])
            eb_tr = np.vstack([eb_tr, jb * 2.0])

    if n_journal_pairs == 0:
        print(
            f"WARNING: n_journal_pairs == 0 — Plato's Key is trained ONLY on `{args.tensor}` "
            "(unembedding/embedding space) and does NOT align mid-network L6/L16 hidden-state spaces! "
            "Collect paired hidden states in dual_motor_journal.jsonl before enabling mid-network latent steering.",
            file=sys.stderr,
        )

    print(f"Solving exact Orthogonal Procrustes SVD on {len(ea_tr)} train anchors (+{n_journal_pairs} journal pairs)...")
    t_svd = time.perf_counter()
    # M = E_B^T E_A  [2048, 2304]
    M = (eb_tr.T @ ea_tr).astype(np.float64)
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    W_a2b = (U @ Vt).astype(np.float32)   # [2048, 2304]
    W_b2a = np.ascontiguousarray(W_a2b.T) # [2304, 2048]
    svd_s = time.perf_counter() - t_svd

    # Verify exact Stiefel manifold isometry: W_a2b W_a2b^T = I_2048
    gram_err = float(np.linalg.norm(W_a2b @ W_a2b.T - np.eye(W_a2b.shape[0], dtype=np.float32)))

    # Blind held-out cross-model validation
    ea_val = ea[valid_val] - mu_a
    eb_val = eb[valid_val] - mu_b
    ea_val /= np.maximum(np.linalg.norm(ea_val, axis=1, keepdims=True), 1e-8)
    eb_val /= np.maximum(np.linalg.norm(eb_val, axis=1, keepdims=True), 1e-8)

    # Baseline (truncated identity I_{2048x2304})
    base_cos = float(np.mean(np.sum(ea_val[:, :2048] * eb_val, axis=1)))
    # Procrustes projection A -> B
    proj_b = ea_val @ W_a2b.T
    proj_b /= np.maximum(np.linalg.norm(proj_b, axis=1, keepdims=True), 1e-8)
    proc_cos = float(np.mean(np.sum(proj_b * eb_val, axis=1)))

    # Held-out Retrieval Recall@1 / @5 / @10 on 2,000 unseen tokens
    n_ret = min(2000, len(valid_val))
    sims = proj_b[:n_ret] @ eb_val[:n_ret].T
    ranks = np.argsort(-sims, axis=1)
    targets = np.arange(n_ret)[:, None]
    r1 = float(np.mean(ranks[:, :1] == targets))
    r5 = float(np.mean(np.any(ranks[:, :5] == targets, axis=1)))
    r10 = float(np.mean(np.any(ranks[:, :10] == targets, axis=1)))

    # BF16 quantization check
    w_bf16 = (f32_to_bf16_u16(W_a2b).astype(np.uint32) << 16).view(np.float32)
    bf16_proj = ea_val @ w_bf16.T
    bf16_proj /= np.maximum(np.linalg.norm(bf16_proj, axis=1, keepdims=True), 1e-8)
    bf16_cos = float(np.mean(np.sum(bf16_proj * eb_val, axis=1)))

    file_sha = save_pkey(args.out, W_a2b, W_b2a, sha_a, sha_b)
    meta_out_path = args.out + ".meta.json"
    meta_payload = {
        "pkey_path": os.path.abspath(args.out),
        "pkey_sha256": file_sha,
        "tensor": args.tensor,
        "sha_a": sha_a,
        "sha_b": sha_b,
        "dim_a": int(W_a2b.shape[1]),
        "dim_b": int(W_a2b.shape[0]),
        "n_train_anchors": int(len(valid_tr)),
        "n_val_anchors": int(len(valid_val)),
        "n_journal_pairs": int(n_journal_pairs),
        "mid_network_aligned": bool(n_journal_pairs > 0),
        "centering_applied_in_training": True,
        "mu_a": mu_a.reshape(-1).astype(np.float32).tolist(),
        "mu_b": mu_b.reshape(-1).astype(np.float32).tolist(),
        "metrics": {
            "gram_err": gram_err,
            "baseline_cos": base_cos,
            "procrustes_fp32_cos": proc_cos,
            "procrustes_bf16_cos": bf16_cos,
            "recall_at_1": r1,
            "recall_at_5": r5,
            "recall_at_10": r10,
        },
    }
    with open(meta_out_path, "w", encoding="utf-8") as mf_out:
        json.dump(meta_payload, mf_out)
    dt = time.perf_counter() - t0
    print(f"\n=== Plato's Key v1 Trained & Exported ({dt:.2f}s, SVD {svd_s:.2f}s) ===")
    print(f"  Output:             {args.out} ({os.path.getsize(args.out) / (1024*1024):.2f} MiB, sha256={file_sha[:16]}...)")
    print(f"  Centering metadata: {meta_out_path} (mu_a[{len(meta_payload['mu_a'])}], mu_b[{len(meta_payload['mu_b'])}])")
    print(f"  Pinned pack A SHA:  {sha_a}")
    print(f"  Pinned pack B SHA:  {sha_b}")
    print(f"  Isometry ||WW^T-I||: {gram_err:.6f}")
    print(f"  Held-out Cosine:    baseline={base_cos:.4f} -> Procrustes FP32={proc_cos:.4f} (BF16={bf16_cos:.4f})")
    print(f"  Held-out Retrieval (N={n_ret} unseen tokens): R@1={100*r1:.1f}%  R@5={100*r5:.1f}%  R@10={100*r10:.1f}%")


if __name__ == "__main__":
    main()
