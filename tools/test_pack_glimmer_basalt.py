#!/usr/bin/env python3
"""Tests for tools/pack_glimmer_basalt.py.

Run:
  python3 tools/test_pack_glimmer_basalt.py

Covers:
  (a) synthetic ModelOpt NVFP4 -> 36-byte Barbatos repack bit-exact decode parity
  (b) pre-shifted per-layer norms (+1) vs unshifted final norm (0)
  (c) OpenUncensored rank-1 + mrfakename rank-2 ablation loading from the REAL
      files under /data/models/Muse-Glimmer-1.5-30B-abliteration/
  (d) full BASALTMF v2 container header/TOC/SHA256/meta.tensors round-trip
  (e) rejection of bad shapes and non-multiple-of-64 in_dim
  (f) DFlash-2 sidecar pack repack parity and non-NVFP4 tensor preservation
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import shutil
import struct
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pack_glimmer_basalt as pg  # noqa: E402

ABLATION_DIR = pathlib.Path("/data/models/Muse-Glimmer-1.5-30B-abliteration")
OPENUNC_PATH = ABLATION_DIR / "openuncensored_abliteration_edit.safetensors"
MR_PATH = ABLATION_DIR / "mrfakename_abliteration_edit.npz"

MAGIC = b"BASALTMF"
HEADER = struct.Struct("<8sIIQ40s")
ENTRY = struct.Struct("<64sQQ32s16s")


# ------------------------------------------------------------------ fixture helpers
def write_safetensors(path, tensors, metadata=None):
    """tensors: list of (name, dtype, shape, raw_bytes)."""
    header = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    offset = 0
    for name, dtype, shape, raw in tensors:
        n = len(raw)
        header[name] = {
            "dtype": dtype, "shape": [int(d) for d in shape],
            "data_offsets": [offset, offset + n],
        }
        offset += n
    hdr = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hdr += b" " * ((-len(hdr)) % 8)
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr)))
        f.write(hdr)
        for _name, _dtype, _shape, raw in tensors:
            f.write(raw)
    return path


def rand_nvfp4(rng, rows, in_dim, scale_cols=None):
    w = rng.integers(0, 256, size=(rows, in_dim // 2), dtype=np.uint8)
    sc = scale_cols if scale_cols is not None else in_dim // 16
    s = rng.integers(1, 127, size=(rows, sc), dtype=np.uint8)
    return w, s


def nv_tensors(name, w, s, gs, extra_input_scale=None):
    out = [
        (name + ".weight", "U8", list(w.shape), w.tobytes()),
        (name + ".weight_scale", "U8", list(s.shape), s.tobytes()),
        (name + ".weight_scale_2", "F32", [],
         np.array(np.float32(gs), dtype="<f4").tobytes()),
    ]
    if extra_input_scale is not None:
        out.append((name + ".input_scale", "F32", [],
                    np.array(np.float32(extra_input_scale), dtype="<f4").tobytes()))
    return out


class TextFixture:
    def __init__(self, root, hidden=128, inter=256, vocab=64, layers=4,
                 n_head=4, n_head_kv=2, head_dim=32, bad_shape=False,
                 bad_in_dim=False):
        self.root = pathlib.Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.hidden = hidden
        self.inter = inter
        self.vocab = vocab
        self.layers = layers
        self.n_head = n_head
        self.n_head_kv = n_head_kv
        self.head_dim = head_dim
        if bad_in_dim:
            self.inter = 96  # not a multiple of 64 (ffn_down in_dim)
        self.quant = {}
        self.norms = {}
        self.config = self._config()
        (self.root / "config.json").write_text(json.dumps(self.config), encoding="utf-8")
        self.tokenizer = b'{"version":"1.0","model":{"type":"BPE","vocab":{"a":0}}}'
        self.chat_template = b"{% for m in messages %}{{ m.content }}{% endfor %}\n"
        (self.root / "tokenizer.json").write_bytes(self.tokenizer)
        (self.root / "chat_template.jinja").write_bytes(self.chat_template)
        self._write_weights(bad_shape=bad_shape)

    def _config(self):
        swa = ["full_attention" if l % 4 == 3 else "sliding_attention"
               for l in range(self.layers)]
        theta = [0.0 if l % 4 == 3 else 500000.0 for l in range(self.layers)]
        return {
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "model_type": "muse_glimmer",
            "text_config": {
                "model_type": "muse_glimmer_text",
                "hidden_size": self.hidden,
                "intermediate_size": self.inter,
                "num_hidden_layers": self.layers,
                "vocab_size": self.vocab,
                "num_attention_heads": self.n_head,
                "num_key_value_heads": self.n_head_kv,
                "head_dim": self.head_dim,
                "sliding_window": 2048,
                "layer_types": swa,
                "layer_rope_theta": theta,
                "rms_norm_eps": 1e-5,
                "post_norm_eps": 1e-8,
                "qk_scale_factor": 3.87,
                "output_multiplier": 0.19611613513818404,
                "final_logit_softcapping": 20.0,
                "bos_token_id": 200000,
                "eos_token_id": 200001,
                "pad_token_id": 200018,
                "max_position_embeddings": 1048576,
                "tie_word_embeddings": False,
                "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
            },
        }

    def _norm(self, name, n, rng):
        raw_f32 = rng.normal(0.0, 0.08, size=n).astype(np.float32)
        u16 = pg.f32_to_bf16_u16(raw_f32)
        self.norms[name] = u16
        return (name, "BF16", [n], u16.astype("<u2").tobytes())

    def _write_weights(self, bad_shape=False):
        rng = np.random.default_rng(12345)
        tensors = []
        q_out = self.n_head * self.head_dim
        kv_out = self.n_head_kv * self.head_dim
        h = self.hidden

        def add_nv(canonical, module, out_dim, in_dim):
            w, s = rand_nvfp4(rng, out_dim, in_dim)
            if bad_shape and canonical == "blk.0.attn_q.weight":
                s = s[:, :-1]
            gs = np.float32(rng.uniform(0.001, 0.02))
            iscale = np.float32(rng.uniform(0.5, 2.0)) if "mlp." in module else None
            self.quant[canonical] = {
                "src": module + ".weight", "rows": out_dim, "in_dim": in_dim,
                "w": w, "s": s, "gs": gs,
            }
            tensors.extend(nv_tensors(module, w, s, gs, iscale))

        add_nv("token_embd.weight", "model.language_model.embed_tokens", self.vocab, h)
        add_nv("output.weight", "lm_head", self.vocab, h)
        tensors.append(self._norm("model.language_model.norm.weight", h, rng))
        for i in range(self.layers):
            p = f"model.language_model.layers.{i}."
            for suf in ("input_layernorm", "post_attention_layernorm",
                        "pre_feedforward_layernorm", "post_feedforward_layernorm"):
                tensors.append(self._norm(p + suf + ".weight", h, rng))
            add_nv(f"blk.{i}.attn_q.weight", p + "self_attn.q_proj", q_out, h)
            add_nv(f"blk.{i}.attn_k.weight", p + "self_attn.k_proj", kv_out, h)
            add_nv(f"blk.{i}.attn_v.weight", p + "self_attn.v_proj", kv_out, h)
            add_nv(f"blk.{i}.attn_gate.weight", p + "self_attn.gate_proj", q_out, h)
            add_nv(f"blk.{i}.attn_output.weight", p + "self_attn.o_proj", h, q_out)
            add_nv(f"blk.{i}.ffn_gate.weight", p + "mlp.gate_proj", self.inter, h)
            add_nv(f"blk.{i}.ffn_up.weight", p + "mlp.up_proj", self.inter, h)
            add_nv(f"blk.{i}.ffn_down.weight", p + "mlp.down_proj", h, self.inter)

        # Split across 2 shards in a way that deliberately splits some
        # weight/scale sibling pairs across shard files.
        shard1, shard2 = [], []
        for idx, t in enumerate(tensors):
            (shard2 if idx % 3 == 2 else shard1).append(t)
        index = {"metadata": {"total_size": sum(len(t[3]) for t in tensors)},
                 "weight_map": {}}
        for shard_name, group in (("model-00001-of-00002.safetensors", shard1),
                                  ("model-00002-of-00002.safetensors", shard2)):
            write_safetensors(self.root / shard_name, group)
            for name, _dt, _sh, _raw in group:
                index["weight_map"][name] = shard_name
        (self.root / "model.safetensors.index.json").write_text(
            json.dumps(index), encoding="utf-8"
        )


def write_openuncensored(path, n_layers, hidden, seed=7):
    rng = np.random.default_rng(seed)
    tensors = []
    values = {}
    for i in range(n_layers):
        for comp in ("attn", "mlp"):
            v = rng.normal(0.0, 1.0, size=hidden).astype(np.float32)
            v /= np.linalg.norm(v)
            s = np.array([1.0], dtype=np.float32)
            values[(i, comp)] = (v.reshape(1, hidden), s)
            tensors.append((f"V.layers.{i}.{comp}.V", "F32", [hidden, 1],
                            v.reshape(hidden, 1).tobytes()))
            tensors.append((f"V.layers.{i}.{comp}.s", "F32", [1], s.tobytes()))
    write_safetensors(path, tensors,
                      metadata={"recipe": "rmean28_s1.0", "format": "pt"})
    return values


def write_mrfakename_npz(path, n_layers, hidden, rank=2, seed=11):
    rng = np.random.default_rng(seed)
    q = rng.normal(0.0, 1.0, size=(hidden, rank)).astype(np.float32)
    q /= np.linalg.norm(q, axis=0, keepdims=True)
    g = rng.uniform(0.5, 2.0, size=(n_layers, 2, hidden)).astype(np.float64)
    scales = rng.uniform(0.8, 1.5, size=(n_layers, 2)).astype(np.float32)
    np.savez(
        str(path), Q=q, G=g, scales=scales,
        comps=np.array(["attn", "mlp"]),
        families=np.array(["chat", "think"]), params=np.array("{}"), trial=np.array(1),
    )
    return q, g, scales


class DflashFixture:
    def __init__(self, root, hidden=128, inter=256, layers=2, n_head=4,
                 n_head_kv=2, head_dim=32, vocab=64):
        self.root = pathlib.Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.hidden = hidden
        self.quant = {}
        self.nonquant = {}
        cfg = {
            "architectures": ["DFlash2DraftModel"],
            "model_type": "qwen3",
            "hidden_size": hidden,
            "intermediate_size": inter,
            "num_hidden_layers": layers,
            "num_attention_heads": n_head,
            "num_key_value_heads": n_head_kv,
            "head_dim": head_dim,
            "rms_norm_eps": 1e-5,
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
            "vocab_size": vocab,
            "hidden_act": "silu",
            "tie_word_embeddings": False,
            "is_causal": False,
            "num_target_layers": 52,
            "bos_token_id": 200000,
            "eos_token_id": [200001, 200008],
            "pad_token_id": 200018,
            "dflash_config": {
                "block_size": 16, "mask_token_id": 201818,
                "target_layer_ids": [1, 3],
                "conv_kernel_size": 2, "conv_group_size": 16,
                "selector_rank": 256, "selector_top_k": 16,
            },
            "sliding_window": 2048,
            "layer_types": ["sliding_attention"] * layers,
            "quantization_config": {
                "quant_method": "modelopt", "quant_algo": "W4A16_NVFP4",
                "group_size": 16,
            },
        }
        (self.root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        rng = np.random.default_rng(999)
        tensors = []

        def add_nv(name, out_dim, in_dim):
            w, s = rand_nvfp4(rng, out_dim, in_dim)
            gs = np.float32(rng.uniform(0.001, 0.02))
            self.quant[name] = {"rows": out_dim, "in_dim": in_dim, "w": w, "s": s, "gs": gs}
            tensors.extend(nv_tensors(name[:-len(".weight")], w, s, gs))

        def add_bf16(name, shape):
            raw = rng.normal(0.0, 0.1, size=shape).astype(np.float32)
            u16 = pg.f32_to_bf16_u16(raw).astype("<u2")
            raw_bytes = u16.tobytes()
            self.nonquant[name] = ("BF16", list(shape), raw_bytes)
            tensors.append((name, "BF16", list(shape), raw_bytes))

        def add_f32(name, shape):
            raw = rng.normal(0.0, 0.1, size=shape).astype("<f4")
            raw_bytes = raw.tobytes()
            self.nonquant[name] = ("F32", list(shape), raw_bytes)
            tensors.append((name, "F32", list(shape), raw_bytes))

        n_targets = 2
        add_nv("fc.weight", hidden, n_targets * hidden)
        add_bf16("hidden_norm.weight", (hidden,))
        add_bf16("candidate_selector.hidden_projection.weight", (256, hidden))
        add_bf16("candidate_selector.predecessor_codebook", (64, 256))
        add_bf16("candidate_selector.successor_codebook", (64, 256))
        q_out = n_head * head_dim
        kv_out = n_head_kv * head_dim
        for i in range(layers):
            p = f"layers.{i}."
            add_bf16(p + "input_layernorm.weight", (hidden,))
            add_bf16(p + "post_attention_layernorm.weight", (hidden,))
            add_bf16(p + "self_attn.q_norm.weight", (head_dim,))
            add_bf16(p + "self_attn.k_norm.weight", (head_dim,))
            add_bf16(p + "attention_conv.base_kernel", (head_dim, 2))
            add_f32(p + "attention_conv.kernel_projection.weight", (hidden, 16))
            add_bf16(p + "mlp_conv.base_kernel", (head_dim, 2))
            add_f32(p + "mlp_conv.kernel_projection.weight", (hidden, 16))
            add_nv(p + "self_attn.q_proj.weight", q_out, hidden)
            add_nv(p + "self_attn.k_proj.weight", kv_out, hidden)
            add_nv(p + "self_attn.v_proj.weight", kv_out, hidden)
            add_nv(p + "self_attn.o_proj.weight", hidden, q_out)
            add_nv(p + "mlp.gate_proj.weight", inter, hidden)
            add_nv(p + "mlp.up_proj.weight", inter, hidden)
            add_nv(p + "mlp.down_proj.weight", hidden, inter)
        add_bf16("norm.weight", (hidden,))
        write_safetensors(self.root / "model.safetensors", tensors)


class Container:
    """Standalone BASALTMF v2 parser/verifier for tests."""

    def __init__(self, path):
        self.path = pathlib.Path(path)
        raw = self.path.read_bytes()
        self.raw = raw
        magic, version, n_sections, file_bytes, _res = HEADER.unpack_from(raw, 0)
        assert magic == MAGIC, magic
        assert version == 2, version
        assert file_bytes == len(raw), (file_bytes, len(raw))
        assert 0 < n_sections <= 511
        self.entries = {}
        toc_end = 64 + n_sections * 128
        spans = []
        for i in range(n_sections):
            ent = ENTRY.unpack_from(raw, 64 + i * 128)[:4]
            name = ent[0].split(b"\0", 1)[0].decode("utf-8")
            off, nbytes, digest = ent[1], ent[2], ent[3]
            assert off % (2 << 20) == 0, (name, off)
            assert off >= toc_end, (name, off, toc_end)
            assert off + nbytes <= len(raw)
            assert name not in self.entries
            spans.append((off, off + nbytes, name))
            self.entries[name] = {"offset": off, "bytes": nbytes, "sha256": digest}
        spans.sort()
        for (s0, e0, n0), (s1, _e1, n1) in zip(spans, spans[1:]):
            assert e0 <= s1, (n0, n1)
        for name, ent in self.entries.items():
            data = raw[ent["offset"]:ent["offset"] + ent["bytes"]]
            assert hashlib.sha256(data).digest() == ent["sha256"], name
        self.sections = {
            name: raw[e["offset"]:e["offset"] + e["bytes"]]
            for name, e in self.entries.items()
        }
        self.meta = json.loads(self.sections["meta"].decode("utf-8"))

    def tensor_bytes(self, name):
        t = self.meta["tensors"][name]
        assert t["section"] == "weights"
        assert t["offset"] % 4096 == 0, (name, t["offset"])
        sec = self.sections["weights"]
        assert t["offset"] + t["bytes"] <= len(sec)
        return sec[t["offset"]:t["offset"] + t["bytes"]]

    def tensor_array(self, name):
        t = self.meta["tensors"][name]
        assert t["type"] == "F32"
        arr = np.frombuffer(self.tensor_bytes(name), dtype="<f4")
        return arr.reshape(t["shape"])


# ------------------------------------------------------------------ (a) repack tests
class RepackTests(unittest.TestCase):
    def test_repack_nibble_mapping_exact(self):
        # 64 values per block: val[j] = j % 16 for subblock 0..3; deterministic.
        rows, in_dim = 2, 128
        vals = np.empty((rows, in_dim), np.uint8)
        for r in range(rows):
            vals[r] = (np.arange(in_dim, dtype=np.int32) + r) % 16
        # Encode as ModelOpt lo=even col, hi=odd col.
        w = (vals[:, 0::2] | (vals[:, 1::2] << 4)).astype(np.uint8)
        scales = np.full((rows, in_dim // 16), 0x38, dtype=np.uint8)  # 1.0 in e4m3
        blocks = pg.repack_nvfp4(w, scales, in_dim, "lo-even")
        self.assertEqual(blocks.shape, (rows, in_dim // 64, 36))
        # Scale bytes 0..3
        np.testing.assert_array_equal(blocks[:, :, :4], scales.reshape(rows, -1, 4))
        # Explicit split-half byte check for row0 block0 subblock0:
        # byte 4+8*0+j has lo = val[j], hi = val[j+8].
        blk = blocks[0, 0]
        for sb in range(4):
            for j in range(8):
                expect = vals[0, 16 * sb + j] | (vals[0, 16 * sb + j + 8] << 4)
                self.assertEqual(int(blk[4 + 8 * sb + j]), int(expect),
                                 f"row0 block0 sb{sb} j{j}")
        dec = pg.decode_barbatos_nvfp4(blocks, rows, in_dim, 1.0)
        np.testing.assert_array_equal(dec, pg.E2M1[vals.astype(np.int32)])

    def test_repack_bit_exact_decode_parity(self):
        rng = np.random.default_rng(4242)
        for rows, in_dim in ((1, 64), (3, 128), (5, 192), (8, 256)):
            w, s = rand_nvfp4(rng, rows, in_dim)
            # Include a zero scale byte and the maximum positive fp8 scale (0x7E).
            s[0, 0] = 0x00
            s[-1, -1] = 0x7E
            gs = np.float32(rng.uniform(1e-4, 0.05))
            blocks = pg.repack_nvfp4(w, s, in_dim, "lo-even")
            dec_b = pg.decode_barbatos_nvfp4(blocks, rows, in_dim, gs)
            dec_m = pg.decode_modelopt_nvfp4(w, s, gs, "lo-even")
            self.assertTrue(np.array_equal(dec_b, dec_m),
                            f"bit-exact mismatch rows={rows} in_dim={in_dim}")
            self.assertEqual(blocks.nbytes, rows * (in_dim // 64) * 36)

    def test_nibble_order_helper_and_hi_even(self):
        rng = np.random.default_rng(77)
        rows, in_dim = 4, 128
        w_lo, s = rand_nvfp4(rng, rows, in_dim)
        gs = np.float32(0.0123)
        ref = pg.decode_modelopt_nvfp4(w_lo, s, gs, "lo-even")
        rep = pg.check_nibble_order(w_lo, s, gs, ref)
        self.assertEqual(rep["detected"], "lo-even")
        self.assertEqual(rep["mse"]["lo-even"], 0.0)
        self.assertGreater(rep["mse"]["hi-even"], 0.0)
        self.assertEqual(pg.check_nibble_order(w_lo, s, gs)["detected"], None)

        # Represent the same logical values with hi=even nibble order.
        w_hi = (((w_lo & 0x0F) << 4) | (w_lo >> 4)).astype(np.uint8)
        rep_hi = pg.check_nibble_order(w_hi, s, gs, ref)
        self.assertEqual(rep_hi["detected"], "hi-even")
        self.assertEqual(rep_hi["mse"]["hi-even"], 0.0)

        # Packing with --nibble-order hi-even normalizes to identical blocks.
        b_lo = pg.repack_nvfp4(w_lo, s, in_dim, "lo-even")
        b_hi = pg.repack_nvfp4(w_hi, s, in_dim, "hi-even")
        np.testing.assert_array_equal(b_lo, b_hi)

    def test_repack_rejections(self):
        rng = np.random.default_rng(5)
        w, s = rand_nvfp4(rng, 2, 128)
        # non-multiple-of-64 in_dim
        with self.assertRaisesRegex(pg.ConvertError, "multiple of 64"):
            pg.repack_nvfp4(w, s, 96)
        # bad weight shape for given in_dim
        with self.assertRaisesRegex(pg.ConvertError, "weight shape"):
            pg.repack_nvfp4(w, s, 256)
        # bad scale shape
        with self.assertRaisesRegex(pg.ConvertError, "scale shape"):
            pg.repack_nvfp4(w, s[:, :-1], 128)
        # row mismatch
        with self.assertRaisesRegex(pg.ConvertError, "row mismatch"):
            pg.repack_nvfp4(w, s[:1], 128)
        # non-2D
        with self.assertRaisesRegex(pg.ConvertError, "2D"):
            pg.repack_nvfp4(w.reshape(-1), s, 128)
        # NaN / negative fp8 scale byte (0x7F/0x80)
        s_bad = s.copy()
        s_bad[0, 0] = 0x7F
        with self.assertRaisesRegex(pg.ConvertError, "weight_scale"):
            pg.repack_nvfp4(w, s_bad, 128)
        s_bad[0, 0] = 0x80
        with self.assertRaisesRegex(pg.ConvertError, "weight_scale"):
            pg.repack_nvfp4(w, s_bad, 128)
        # wrong dtype
        with self.assertRaisesRegex(pg.ConvertError, "uint8"):
            pg.repack_nvfp4(w.astype(np.int16), s, 128)
        # bad nibble order
        with self.assertRaisesRegex(pg.ConvertError, "nibble order"):
            pg.repack_nvfp4(w, s, 128, "bogus")


# ------------------------------------------------------------------ (b) norm shift tests
class NormShiftTests(unittest.TestCase):
    def test_bf16_conversion_and_shift_values(self):
        rng = np.random.default_rng(31)
        f32 = rng.normal(0.0, 0.5, size=256).astype(np.float32)
        u16 = pg.f32_to_bf16_u16(f32)
        w = pg.bf16_to_f32(u16)
        shifted = (w.astype(np.float32) + np.float32(1.0)).astype(np.float32)
        # +1 shift is exact f32 addition of 1.0
        for a, b in zip(w[:8], shifted[:8]):
            self.assertEqual(np.float32(b), np.float32(a) + np.float32(1.0))
        # unshifted differs from shifted everywhere
        self.assertFalse(np.array_equal(w, shifted))
        # bf16 zero -> 1.0 shifted, 0.0 unshifted
        z = pg.bf16_to_f32(np.zeros(4, np.uint16))
        self.assertTrue(np.array_equal(z, np.zeros(4, np.float32)))
        self.assertTrue(np.array_equal(z + np.float32(1.0), np.ones(4, np.float32)))


# ------------------------------------------------------------------ (c) real ablation
@unittest.skipUnless(OPENUNC_PATH.is_file() and MR_PATH.is_file(),
                     "real ablation files not present under /data/models")
class RealAblationTests(unittest.TestCase):
    def test_openuncensored_rank1_real(self):
        abl = pg.load_ablation("openuncensored", n_layers=52, n_embd=6656)
        self.assertEqual(abl["kind"], "openuncensored")
        self.assertEqual(abl["rank"], 1)
        self.assertEqual(abl["recipe"], "openuncensored_rmean28_s1.0")
        self.assertEqual(len(abl["layers"]), 52)
        st = pg.SafetensorsFile(OPENUNC_PATH)
        try:
            raw_v = st.read_array("V.layers.0.attn.V").astype(np.float32).reshape(-1)
            raw_s = st.read_array("V.layers.0.attn.s").astype(np.float32).reshape(-1)
        finally:
            st.close()
        for i in range(52):
            for comp in ("attn", "mlp"):
                v, s = abl["layers"][i][comp]
                self.assertEqual(v.shape, (1, 6656))
                self.assertEqual(v.dtype, np.float32)
                self.assertEqual(s.shape, (1,))
                self.assertEqual(s.dtype, np.float32)
                self.assertAlmostEqual(float(s[0]), 1.0, places=7)
                self.assertAlmostEqual(float(np.linalg.norm(v[0])), 1.0, places=4)
        v0, s0 = abl["layers"][0]["attn"]
        np.testing.assert_array_equal(v0[0], raw_v)
        np.testing.assert_array_equal(s0, raw_s)
        # layer 28 attn direction differs from layer 0
        self.assertFalse(np.array_equal(abl["layers"][28]["attn"][0],
                                        abl["layers"][0]["attn"][0]))

    def test_mrfakename_rank2_real(self):
        abl = pg.load_ablation("mrfakename", n_layers=52, n_embd=6656)
        self.assertEqual(abl["kind"], "mrfakename")
        self.assertEqual(abl["rank"], 2)
        self.assertEqual(abl["recipe"], "mrfakename_rank2")
        self.assertEqual(len(abl["layers"]), 52)
        z = np.load(str(MR_PATH), allow_pickle=False)
        try:
            q = z["Q"].astype(np.float64)
            g = z["G"]
            scales = z["scales"]
            comps = [str(x) for x in z["comps"]]
        finally:
            z.close()
        comp_idx = {c: comps.index(c) for c in ("attn", "mlp")}
        for i in range(52):
            for comp in ("attn", "mlp"):
                p, s = abl["layers"][i][comp]
                self.assertEqual(p.shape, (2, 6656))
                self.assertEqual(p.dtype, np.float32)
                self.assertEqual(s.shape, (2,))
                self.assertEqual(s.dtype, np.float32)
                # unit orthonormal rows
                gram = p.astype(np.float64) @ p.astype(np.float64).T
                np.testing.assert_allclose(gram, np.eye(2), atol=1e-4)
                # strengths = scales[layer, comp], replicated for both rows
                np.testing.assert_array_equal(
                    s, np.full(2, np.float32(scales[i, comp_idx[comp]]), dtype=np.float32)
                )
        # Subspace of P must equal span of G[i,comp] * Q for sample layers.
        for i, comp in ((0, "attn"), (0, "mlp"), (18, "attn"), (40, "mlp"), (51, "attn")):
            p, _s = abl["layers"][i][comp]
            m = g[i, comp_idx[comp]].astype(np.float64)[:, None] * q
            coeff = p.astype(np.float64) @ m            # [2, 2]
            recon = p.astype(np.float64).T @ coeff      # [hidden, 2]
            rel = np.linalg.norm(m - recon) / np.linalg.norm(m)
            self.assertLess(rel, 1e-5, f"layer {i} {comp} subspace residual {rel}")

    def test_ablation_dim_mismatch_rejected(self):
        with self.assertRaisesRegex(pg.ConvertError, "expected 51"):
            pg.load_ablation("openuncensored", n_layers=51, n_embd=6656)
        with self.assertRaisesRegex(pg.ConvertError, "expected 128"):
            pg.load_ablation("openuncensored", n_layers=52, n_embd=128)
        with self.assertRaisesRegex(pg.ConvertError, "expected 51"):
            pg.load_ablation("mrfakename", n_layers=51, n_embd=6656)
        with self.assertRaisesRegex(pg.ConvertError, "expected 128"):
            pg.load_ablation("mrfakename", n_layers=52, n_embd=128)

    def test_ablation_none(self):
        abl = pg.load_ablation("none")
        self.assertEqual(abl["rank"], 0)
        self.assertEqual(abl["recipe"], "none")
        self.assertEqual(abl["layers"], {})


# ------------------------------------------------------------------ (d)/(e) synthetic pack
class SyntheticTextPackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = pathlib.Path(tempfile.mkdtemp(prefix="glimmer_pack_test_"))
        cls.fx = TextFixture(cls.tmp / "model")
        cls.pack0 = cls.tmp / "glimmer_none.basalt"
        pg.pack_text_model(cls.fx.root, cls.pack0, ablation="none",
                           chunk_bytes=512, quiet=True)
        cls.c0 = Container(cls.pack0)

        # Synthetic OpenUncensored rank-1 ablation fixture matching fixture dims.
        cls.open_path = cls.tmp / "open_ablation.safetensors"
        cls.open_values = write_openuncensored(cls.open_path, cls.fx.layers,
                                               cls.fx.hidden)
        cls.pack_open = cls.tmp / "glimmer_open.basalt"
        pg.pack_text_model(cls.fx.root, cls.pack_open, ablation="openuncensored",
                           ablation_path=cls.open_path, chunk_bytes=512, quiet=True)
        cls.c_open = Container(cls.pack_open)

        # Synthetic mrfakename rank-2 ablation fixture.
        cls.mr_path = cls.tmp / "mr_ablation.npz"
        write_mrfakename_npz(cls.mr_path, cls.fx.layers, cls.fx.hidden, rank=2)
        cls.pack_mr = cls.tmp / "glimmer_mr.basalt"
        pg.pack_text_model(cls.fx.root, cls.pack_mr, ablation="mrfakename",
                           ablation_path=cls.mr_path, chunk_bytes=512, quiet=True)
        cls.c_mr = Container(cls.pack_mr)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _expected_names(self):
        names = {"token_embd.weight", "output.weight", "output_norm.weight"}
        for i in range(self.fx.layers):
            for suf in ("attn_norm", "post_attn_norm", "ffn_norm", "post_ffn_norm"):
                names.add(f"blk.{i}.{suf}.weight")
            for suf in ("attn_q", "attn_k", "attn_v", "attn_gate", "attn_output",
                        "ffn_gate", "ffn_up", "ffn_down"):
                names.add(f"blk.{i}.{suf}.weight")
        return names

    def test_container_header_toc_sha256_meta_roundtrip(self):
        c = self.c0
        meta = c.meta
        self.assertEqual(meta["format"], "basalt")
        self.assertEqual(meta["version"], 2)
        self.assertEqual(meta["arch"], "muse_glimmer")
        g = meta["geometry"]
        self.assertEqual(g["n_layers"], self.fx.layers)
        self.assertEqual(g["n_embd"], self.fx.hidden)
        self.assertEqual(g["n_ff"], self.fx.inter)
        self.assertEqual(g["n_vocab"], self.fx.vocab)
        self.assertEqual(g["n_head"], self.fx.n_head)
        self.assertEqual(g["n_head_kv"], self.fx.n_head_kv)
        self.assertEqual(g["head_dim"], self.fx.head_dim)
        self.assertEqual(g["sliding_window"], 2048)
        self.assertEqual(g["swa_pattern"], [True, True, True, False])
        self.assertEqual(g["layer_rope_theta"],
                         [500000.0, 500000.0, 500000.0, 0.0])
        self.assertEqual(g["rms_norm_eps"], 1e-5)
        self.assertEqual(g["post_norm_eps"], 1e-8)
        self.assertEqual(g["qk_scale_factor"], 3.87)
        self.assertEqual(g["output_multiplier"], 0.19611613513818404)
        self.assertEqual(g["final_logit_softcapping"], 20.0)
        self.assertEqual(g["bos_token_id"], 200000)
        self.assertEqual(g["eos_token_id"], 200001)
        self.assertEqual(g["eom_token_id"], 200008)
        self.assertEqual(g["pad_token_id"], 200018)
        self.assertTrue(g["norms_pre_shifted"])
        self.assertEqual(g["ablation_rank"], 0)
        self.assertEqual(g["ablation_recipe"], "none")
        # tokenizer sections exact round-trip
        self.assertEqual(c.sections["tokenizer.json"], self.fx.tokenizer)
        self.assertEqual(c.sections["chat_template.jinja"], self.fx.chat_template)
        # canonical tensor set
        expected = self._expected_names()
        self.assertEqual(set(meta["tensors"]), expected)
        self.assertEqual(len(expected), 3 + self.fx.layers * 12)
        # every tensor offset is 4096-aligned and lies inside weights section
        weights_bytes = meta["sections"]["weights"]["bytes"]
        self.assertEqual(weights_bytes, len(c.sections["weights"]))
        end = 0
        for name, t in meta["tensors"].items():
            self.assertEqual(t["section"], "weights")
            self.assertEqual(t["offset"] % 4096, 0, name)
            self.assertLessEqual(t["offset"] + t["bytes"], weights_bytes, name)
            self.assertGreater(t["bytes"], 0, name)
            end = max(end, t["offset"] + t["bytes"])
        self.assertEqual(end, weights_bytes)
        # NVFP4 global scales exact
        nv_names = set(self.fx.quant)
        self.assertEqual(set(meta["nvfp4_scales"]), nv_names)
        self.assertEqual(len(nv_names), 2 + self.fx.layers * 8)
        for name in nv_names:
            got = np.float32(meta["nvfp4_scales"][name])
            want = self.fx.quant[name]["gs"]
            self.assertEqual(got.tobytes(), want.tobytes(), name)
            t = meta["tensors"][name]
            self.assertEqual(t["type"], "NVFP4")
            self.assertEqual(t["type_id"], 40)
            self.assertEqual(t["shape"], [self.fx.quant[name]["rows"],
                                           self.fx.quant[name]["in_dim"]])
            self.assertEqual(
                t["bytes"],
                self.fx.quant[name]["rows"] * (self.fx.quant[name]["in_dim"] // 64) * 36,
            )
        # mlp static activation input scales
        mlp_names = {f"blk.{i}.{r}.weight" for i in range(self.fx.layers)
                     for r in ("ffn_gate", "ffn_up", "ffn_down")}
        self.assertEqual(set(meta["mlp_input_scales"]), mlp_names)
        for name, val in meta["mlp_input_scales"].items():
            self.assertTrue(np.isfinite(val))
            self.assertGreater(val, 0.0)

    def test_nvfp4_decode_parity_every_tensor_from_pack(self):
        c = self.c0
        checked = 0
        for canonical, q in self.fx.quant.items():
            gs = np.float32(c.meta["nvfp4_scales"][canonical])
            self.assertEqual(gs.tobytes(), q["gs"].tobytes())
            blocks = np.frombuffer(c.tensor_bytes(canonical), dtype=np.uint8)
            dec_pack = pg.decode_barbatos_nvfp4(blocks, q["rows"], q["in_dim"], gs)
            dec_ref = pg.decode_modelopt_nvfp4(q["w"], q["s"], gs, "lo-even")
            self.assertTrue(
                np.array_equal(dec_pack, dec_ref),
                f"bit-exact parity failed for {canonical}",
            )
            checked += 1
        self.assertEqual(checked, 2 + self.fx.layers * 8)
        self.assertEqual(checked, 34)

    def test_norm_shift_end_to_end(self):
        c = self.c0
        h = self.fx.hidden
        # final norm: UNSHIFTED raw w
        fin_src = "model.language_model.norm.weight"
        raw_u16 = self.fx.norms[fin_src]
        want_final = pg.bf16_to_f32(raw_u16).astype(np.float32)
        arr_final = c.tensor_array("output_norm.weight")
        self.assertEqual(arr_final.shape, (h,))
        self.assertEqual(c.meta["tensors"]["output_norm.weight"]["type_id"], 0)
        np.testing.assert_array_equal(arr_final, want_final)
        self.assertFalse(np.array_equal(arr_final, want_final + np.float32(1.0)))
        # 4 per-layer norms: PRE-SHIFTED 1.0 + w
        mapping = (
            ("attn_norm", "input_layernorm"),
            ("post_attn_norm", "post_attention_layernorm"),
            ("ffn_norm", "pre_feedforward_layernorm"),
            ("post_ffn_norm", "post_feedforward_layernorm"),
        )
        count = 0
        for i in range(self.fx.layers):
            for canon, src_suf in mapping:
                src = f"model.language_model.layers.{i}.{src_suf}.weight"
                w = pg.bf16_to_f32(self.fx.norms[src]).astype(np.float32)
                want = (w + np.float32(1.0)).astype(np.float32)
                name = f"blk.{i}.{canon}.weight"
                arr = c.tensor_array(name)
                self.assertEqual(arr.shape, (h,))
                self.assertEqual(c.meta["tensors"][name]["type"], "F32")
                np.testing.assert_array_equal(arr, want, err_msg=name)
                # explicitly ensure it is NOT the raw unshifted value
                self.assertFalse(np.array_equal(arr, w), name)
                count += 1
        self.assertEqual(count, self.fx.layers * 4)
        self.assertTrue(c.meta["geometry"]["norms_pre_shifted"])

    def test_ablation_pack_synthetic_openuncensored(self):
        c = self.c_open
        self.assertEqual(c.meta["geometry"]["ablation_rank"], 1)
        self.assertEqual(c.meta["geometry"]["ablation_recipe"],
                         "openuncensored_rmean28_s1.0")
        expected_names = self._expected_names()
        for i in range(self.fx.layers):
            for comp, tag in (("attn", "ablate_attn"), ("mlp", "ablate_mlp")):
                v, s = self.open_values[(i, comp)]
                v_name = f"blk.{i}.{tag}.v"
                s_name = f"blk.{i}.{tag}.s"
                expected_names.add(v_name)
                expected_names.add(s_name)
                self.assertEqual(c.meta["tensors"][v_name]["shape"], [1, self.fx.hidden])
                self.assertEqual(c.meta["tensors"][s_name]["shape"], [1])
                self.assertEqual(c.tensor_array(v_name).shape, (1, self.fx.hidden))
                np.testing.assert_array_equal(c.tensor_array(v_name), v.astype(np.float32))
                np.testing.assert_array_equal(c.tensor_array(s_name), s.astype(np.float32))
        self.assertEqual(set(c.meta["tensors"]), expected_names)
        self.assertEqual(c.meta["ablation"]["kind"], "openuncensored")
        self.assertEqual(c.meta["ablation"]["rank"], 1)

    def test_ablation_pack_synthetic_mrfakename(self):
        c = self.c_mr
        self.assertEqual(c.meta["geometry"]["ablation_rank"], 2)
        self.assertEqual(c.meta["geometry"]["ablation_recipe"], "mrfakename_rank2")
        z = np.load(str(self.mr_path), allow_pickle=False)
        scales = z["scales"]
        z.close()
        expected_names = self._expected_names()
        for i in range(self.fx.layers):
            for ci, (comp, tag) in enumerate((("attn", "ablate_attn"),
                                               ("mlp", "ablate_mlp"))):
                v_name = f"blk.{i}.{tag}.v"
                s_name = f"blk.{i}.{tag}.s"
                expected_names.add(v_name)
                expected_names.add(s_name)
                self.assertEqual(c.meta["tensors"][v_name]["shape"],
                                 [2, self.fx.hidden])
                self.assertEqual(c.meta["tensors"][s_name]["shape"], [2])
                v = c.tensor_array(v_name)
                s = c.tensor_array(s_name)
                gram = v.astype(np.float64) @ v.astype(np.float64).T
                np.testing.assert_allclose(gram, np.eye(2), atol=1e-5)
                np.testing.assert_array_equal(
                    s, np.full(2, np.float32(scales[i, ci]), dtype=np.float32)
                )
        self.assertEqual(set(c.meta["tensors"]), expected_names)
        self.assertEqual(c.meta["ablation"]["rank"], 2)

    def test_reject_non_multiple_of_64_in_dim(self):
        root = self.tmp / "bad_in_dim"
        TextFixture(root, bad_in_dim=True)
        with self.assertRaisesRegex(pg.ConvertError, "multiple of 64"):
            pg.pack_text_model(root, self.tmp / "bad_in_dim.basalt", quiet=True)

    def test_reject_bad_source_shape(self):
        root = self.tmp / "bad_shape"
        TextFixture(root, bad_shape=True)
        with self.assertRaisesRegex(pg.ConvertError, "weight_scale shape"):
            pg.pack_text_model(root, self.tmp / "bad_shape.basalt", quiet=True)

    def test_reject_missing_and_existing_out(self):
        with self.assertRaisesRegex(pg.ConvertError, "exists"):
            pg.pack_text_model(self.fx.root, self.pack0, quiet=True)
        with self.assertRaisesRegex(pg.ConvertError, "missing"):
            pg.pack_text_model(self.tmp / "nope", self.tmp / "x.basalt", quiet=True)

    def test_nibble_order_cli_helper_on_fixture(self):
        # Reference BF16-like tensor is unavailable in a quantized fixture, but
        # the fixture's own dequantized reference confirms lo-even detection.
        q = self.fx.quant["blk.0.attn_q.weight"]
        ref = pg.decode_modelopt_nvfp4(q["w"], q["s"], q["gs"], "lo-even")
        rep = pg.check_nibble_order(q["w"], q["s"], q["gs"], ref)
        self.assertEqual(rep["detected"], "lo-even")
        # CLI report path writes JSON and returns the same detection.
        out = self.tmp / "nibble_report.json"
        old = sys.stdout
        try:
            import io
            buf = io.StringIO()
            sys.stdout = buf
            report = pg.run_nibble_order_check(
                self.fx.root, tensor="model.language_model.layers.0.self_attn.q_proj.weight",
                rows=4, nibble_order="lo-even",
            )
        finally:
            sys.stdout = old
        self.assertEqual(report["tensor"],
                         "model.language_model.layers.0.self_attn.q_proj.weight")
        self.assertEqual(report["rows_checked"], 4)
        self.assertEqual(report["full_shape"], [self.fx.n_head * self.fx.head_dim,
                                                self.fx.hidden])
        self.assertEqual(report["shape"], [4, self.fx.hidden])


# ------------------------------------------------------------------ (f) DFlash-2 sidecar
class Dflash2PackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = pathlib.Path(tempfile.mkdtemp(prefix="glimmer_df2_test_"))
        cls.fx = DflashFixture(cls.tmp / "assistant")
        cls.pack = cls.tmp / "df2.basalt"
        pg.pack_dflash2_model(cls.fx.root, cls.pack, chunk_bytes=512, quiet=True)
        cls.c = Container(cls.pack)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_dflash2_container_geometry_and_tensors(self):
        c = self.c
        meta = c.meta
        self.assertEqual(meta["arch"], "muse_glimmer_dflash2")
        self.assertEqual(meta["role"], "dflash2_assistant")
        g = meta["geometry"]
        self.assertEqual(g["n_layers"], 2)
        self.assertEqual(g["n_embd"], 128)
        self.assertEqual(g["n_ff"], 256)
        self.assertEqual(g["n_head"], 4)
        self.assertEqual(g["n_head_kv"], 2)
        self.assertEqual(g["head_dim"], 32)
        self.assertEqual(g["block_size"], 16)
        self.assertEqual(g["mask_token_id"], 201818)
        self.assertEqual(g["target_layer_ids"], [1, 3])
        self.assertEqual(g["conv_kernel_size"], 2)
        self.assertEqual(g["conv_group_size"], 16)
        self.assertEqual(g["selector_rank"], 256)
        self.assertEqual(g["selector_top_k"], 16)
        self.assertFalse(g["norms_pre_shifted"])
        # scale sidecars are not emitted as tensors or section data
        all_names = set(meta["tensors"])
        for name in all_names:
            self.assertFalse(name.endswith(".weight_scale"))
            self.assertFalse(name.endswith(".weight_scale_2"))
            self.assertFalse(name.endswith(".input_scale"))
        # NVFP4 tensors present with global scales and exact decode parity
        self.assertEqual(set(meta["nvfp4_scales"]), set(self.fx.quant))
        checked = 0
        for name, q in self.fx.quant.items():
            t = meta["tensors"][name]
            self.assertEqual(t["type"], "NVFP4")
            self.assertEqual(t["type_id"], 40)
            self.assertEqual(t["shape"], [q["rows"], q["in_dim"]])
            self.assertEqual(t["bytes"], q["rows"] * (q["in_dim"] // 64) * 36)
            gs = np.float32(meta["nvfp4_scales"][name])
            self.assertEqual(gs.tobytes(), q["gs"].tobytes())
            blocks = np.frombuffer(c.tensor_bytes(name), dtype=np.uint8)
            dec = pg.decode_barbatos_nvfp4(blocks, q["rows"], q["in_dim"], gs)
            ref = pg.decode_modelopt_nvfp4(q["w"], q["s"], gs, "lo-even")
            self.assertTrue(np.array_equal(dec, ref), name)
            checked += 1
        self.assertEqual(checked, len(self.fx.quant))
        # non-quantized conv/selector/norm tensors preserved bit-exactly
        for name, (dtype, shape, raw) in self.fx.nonquant.items():
            t = meta["tensors"][name]
            self.assertEqual(t["type"], dtype, name)
            self.assertEqual(t["type_id"], 30 if dtype == "BF16" else 0, name)
            self.assertEqual(t["shape"], shape, name)
            self.assertEqual(t["bytes"], len(raw), name)
            self.assertEqual(c.tensor_bytes(name), raw, name)
        # FC + per-layer quantized matrices: 1 + 2*7 = 15
        self.assertEqual(checked, 15)

    def test_dflash2_weights_section_size_matches_plan(self):
        c = self.c
        end = max(t["offset"] + t["bytes"] for t in c.meta["tensors"].values())
        self.assertEqual(end, c.meta["sections"]["weights"]["bytes"])
        self.assertEqual(end, len(c.sections["weights"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
