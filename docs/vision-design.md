# Barbatos Native Vision for Qwen4 — Design (Phase 0) + Loader Support (Phase 1)

Date: 2026-12-08. Branch: `feat/qwen4-vision` (off Gitea main `5f479ce`).
Direction (Jeff, 2026-12-08): "Barbatos absolutely needs to give images to Qwen."

Ground rules: production Barbatos (:8012) is never touched, restarted, or
reconfigured by this work. Everything happens in a branch/worktree on onyx.
This document covers Phase 0 (inventory + design) and Phase 1 (loader
support). Phases 2+ are planned here, not built.

---

## 1. Pack inventory (verified 2026-12-08, read-only parse)

Deployed pack: `/home/jeffrey-watts/models/Qwen4-35B-A3B-Obliterated-NVFP4-q8coda.basalt`
(BASALTMF v2, 36,530,554,702 bytes, 12 sections, meta SHA-256 verified).

| Section | Bytes | Notes |
|---|---|---|
| `experts` | 19,730,153,472 | MoE blobs |
| `ple` | 11,520,258,048 | PLE n-gram table |
| `gguf` | 4,337,291,264 | dense text weights (904 tensors in `meta.tensors`) |
| `vision/mmproj` | **893,575,168** | **vision tower (333 tensors in `meta.tensors`)** |
| `meta` + 6 tokenizer sections | ~29 MB | |

The second Qwen4 pack on the box (`Qwen4-35B-A3B-Looped-Gen4-NVFP4-q8coda.basalt`)
carries a byte-size-identical `vision/mmproj` section with the identical
333-tensor table. Vision support in the loader therefore serves both packs.

`meta.tensors` total: 1,237 entries (904 `gguf` + 333 `vision/mmproj`).
All 333 vision tensors are **BF16** (type_id 30). Tensor bytes sum to
893,142,496; the 432,672-byte difference vs the section size is inter-tensor
alignment padding inside the section.

## 2. Vision tensor inventory

Per-block tensors (×27 blocks, `model.visual.blocks.{0..26}`), shapes in
`meta.tensors` stored order (GGUF dimension order, fastest axis first —
i.e. `[in, out]` for linear weights):

| Tensor (per block) | Shape | Bytes each |
|---|---|---|
| `attn.qkv.weight` | [1152, 3456] | 7,962,624 |
| `attn.qkv.bias` | [3456] | 6,912 |
| `attn.proj.weight` | [1152, 1152] | 2,654,208 |
| `attn.proj.bias` | [1152] | 2,304 |
| `mlp.linear_fc1.weight` | [1152, 4304] | 9,916,416 |
| `mlp.linear_fc1.bias` | [4304] | 8,608 |
| `mlp.linear_fc2.weight` | [4304, 1152] | 9,916,416 |
| `mlp.linear_fc2.bias` | [1152] | 2,304 |
| `norm1.weight` / `norm1.bias` | [1152] | 2,304 |
| `norm2.weight` / `norm2.bias` | [1152] | 2,304 |

Non-block tensors (×1 each):

| Tensor | Shape | Bytes |
|---|---|---|
| `model.visual.patch_embed.proj.weight` | [16, 16, 2, 3, 1152] | 3,538,944 |
| `model.visual.patch_embed.proj.bias` | [1152] | 2,304 |
| `model.visual.pos_embed.weight` | [1152, 2304] | 5,308,416 |
| `model.visual.merger.norm.weight` / `.bias` | [1152] | 2,304 |
| `model.visual.merger.linear_fc1.weight` | [4608, 4608] | 42,467,328 |
| `model.visual.merger.linear_fc1.bias` | [4608] | 9,216 |
| `model.visual.merger.linear_fc2.weight` | [4608, 2048] | 18,874,368 |
| `model.visual.merger.linear_fc2.bias` | [2048] | 4,096 |

Count check: 27 blocks × 12 + 6 merger/patch/pos tensors = **333**. ✔
No other `model.visual.*` names exist — in particular **no deepstack
merger tensors** (see §4).

## 3. Derived vision configuration

This is a **Qwen3-VL vision encoder + `qwen3vl_merger` projector**
(confirmed by the GGUF twin's `clip.projector_type = qwen3vl_merger`).

| Parameter | Value | Source |
|---|---|---|
| ViT depth | 27 blocks | block indices 0..26 |
| ViT hidden size | 1152 | all block shapes |
| ViT attention heads | 16 (head_dim 72) | GGUF `clip.vision.attention.head_count` (not derivable from pack shapes; see §5) |
| ViT MLP intermediate | 4304 | `linear_fc1` shapes |
| MLP activation | GELU | GGUF `clip.use_gelu = true` |
| Norms | pre-LayerNorm, eps 1e-6, with bias | norm tensors + GGUF `clip.vision.attention.layer_norm_epsilon` |
| QKV | fused single projection [1152→3456], biased | shapes |
| Patch size | 16×16 px | `patch_embed.proj.weight` |
| Temporal patch | 2 frames | patch_embed 3rd axis (images: frame duplicated, per reference impl) |
| Patch in-channels | 3 (RGB) | patch_embed 4th axis |
| Position embedding | 2304 learned rows × 1152 (= 48×48 grid), bilinear-interpolated at runtime in the reference | `pos_embed.weight` |
| Spatial merge factor | 2 (2×2 patches → 1 token) | merger fc1 in-features 4608 = 4 × 1152; GGUF `clip.vision.spatial_merge_size = 2` |
| Merger | LayerNorm(1152) → fc1 4608→4608 (GELU) → fc2 4608→**2048** | shapes; GGUF `clip.vision.projection_dim = 2048` |
| Output dim | 2048 = LLM `n_embd` | merger fc2 out; pack `qwen4_moe.embedding_length` |
| Image tokens per image | (H/32) × (W/32) merged tokens (grid H/16 × W/16 patches, 2×2 merged) | derived |
| Preprocessing | per-channel mean 0.5 / std 0.5; reference resize keeps aspect, rounds to factor-32 multiples (nominal `clip.vision.image_size = 768`) | GGUF `clip.vision.image_mean/std` |
| `image_token_id` | **248056** = `<\|image_pad\|>` | pack `gguf_kv qwen4_moe.image_token_id`; tokenizer_config added tokens |
| Vision bracket tokens | `<\|vision_start\|>` 248053, `<\|vision_end\|>` 248054 | pack tokenizer_config |
| Deepstack | **none** | GGUF `clip.vision.is_deepstack_layers` = 27 × false; no deepstack tensors in either artifact |

Token-stream convention (Qwen3-VL family): a user image renders as
`<|vision_start|>` + `<|image_pad|>` × (merged token count) + `<|vision_end|>`,
and the vision tower's output rows replace the `<|image_pad|>` positions'
embeddings during prefill.

## 4. Cross-check against the GGUF mmproj (golden reference)

Reference asset: `/home/jeffrey-watts/models/Qwen4-35B-A3B-GGUF/mmproj-BF16.gguf`
(334 tensors, `clip` arch, Unsloth conversion), served natively by the
estate's llama.cpp fork at `~/llama.cpp/src-qwen4/build/bin/llama-server`
(`launch-qwen4-35b.sh` passes it via `--mmproj`).

Tensor-for-tensor mapping is exact: 334 GGUF = 333 pack + 1, the single
difference being the patch-embed conv — the pack stores it fused as one
5-D tensor `[16,16,2,3,1152]` (temporal=2), llama.cpp splits it into
`v.patch_embd.weight` + `v.patch_embd.weight.1` (one 16×16×3 kernel per
temporal slice). Every other tensor maps 1:1 (`v.blk.N.*` ↔
`model.visual.blocks.N.*`, `v.post_ln` ↔ `model.visual.merger.norm`,
`mm.0`/`mm.2` ↔ `merger.linear_fc1`/`linear_fc2`,
`v.position_embd.weight` ↔ `model.visual.pos_embed.weight`), with
identical shapes and dtypes. All `clip.vision.*` metadata values agree
with the pack-derived configuration in §3.

## 5. Does anything contradict "the weights are all present"?

**No missing weights.** The full expected Qwen3-VL tower + merger set is
present, shapes are self-consistent, the merger output lands exactly on
the LLM embedding width, and the independent GGUF conversion agrees
tensor-for-tensor. Four caveats, none of them missing weights:

1. **The pack carries no vision config keys.** `gguf_kv` has exactly one
   vision-related entry (`qwen4_moe.image_token_id`). Every other ViT
   hyperparameter must be derived from tensor shapes (done in §3 and
   implemented in the Phase 1 loader) or taken from the GGUF twin.
   Attention head count (16) is *not* shape-derivable — Phase 2 must
   source it deliberately (family constant or a future kv key), not
   guess it silently.
2. **No deepstack.** Consistent between pack and GGUF, so it is a
   property of this conversion, not a gap — but it means the tower is
   the plain Qwen3-VL form; do not import deepstack assumptions from
   upstream Qwen3-VL code.
3. **The pack's chat template has no image handling.** The shipped
   `chat_template.jinja` renders `message['content']` as a plain string.
   Barbatos renders chat by hand (`Qwen4Tokenizer::render_chat_tokens`),
   so this is expected — the work lands in the renderer, not the jinja.
4. **Section presence ≠ enumerated tower.** The archived Inkling pack
   `Inkling-2-Mini-Uncensored-Onyx-RSI-v3-NVFP4-q8coda.basalt` also has a
   `vision/mmproj` section (641,805,664 B) but **zero** vision tensors in
   its `meta.tensors`. The Phase 1 loader therefore keys vision support
   off the *tensor enumeration*, never off section presence alone, and
   reports `None` for that pack.

Open design question (Phase 3, parity will arbitrate): upstream
Qwen3-VL gives vision tokens 3-D M-RoPE positions in the language model.
Barbatos's Qwen4 text path uses flat sequence positions with partial
1-D RoPE (`rope_dim = 64`). This pack is a custom arch, so which position
scheme its multimodal training used cannot be read off the weights.
Phase 5's end-to-end parity gate against the llama.cpp fork (which runs
this same model + mmproj) is the arbiter; the splice design in §6 keeps
positions flat by default so the two variants can be A/B-tested.

## 6. Integration map (files and functions, current code)

| Layer | Where | What has to change |
|---|---|---|
| Pack loader | `crates/barbatos-loader/src/basalt_mf.rs` — `BasaltContainer::open` | **Phase 1 (done in this branch):** enumerate the `vision/mmproj` tensors, derive `VisionTowerSpec`, mmap the section. Nothing else in `open` changes. |
| Geometry types | `crates/barbatos-loader/src/traits.rs` | `VisionTowerSpec` (Phase 1); `ModelPack::vision_tower()` default-`None` trait method (Phase 1). |
| Weight upload | `crates/barbatos-core/src/qwen4_weights.rs` — `Qwen4Weights` (line 168) | Phase 2: add `vision: Option<Qwen4VisionWeights>` (device buffers for the 333 BF16 tensors, read via the loader's existing `read_tensor_into`, which already resolves vision names through the global tensor map). |
| Embedding splice | `crates/barbatos-core/src/qwen4/forward.rs` — `run_embed_and_ple` (line 856) | Phase 3: after token embedding produces `scratch.x_emb` (rows × 2048) and **before** `barbatos_qwen4_hc_expand_f32`, overwrite rows whose token id == `image_token_id` (248056) with vision-tower output rows. Host path first (`read_token_embd_rows_f32` fills a host Vec — trivially spliceable); GPU-embed path and the secondary embed sites (`graphs.rs:137/147/342`, `speculative.rs:386/697`, `qwen4_dflash2.rs:460`) follow once the host path proves parity. |
| Image preprocessing | new module, `barbatos-core` (or server) | Phase 2/4: decode (PNG/JPEG), resize per reference rules, normalize 0.5/0.5, patchify 16×16×(t=2). Must match llama.cpp's `clip` preprocessing bit-for-bit enough to pass the Phase 5 embedding gate. |
| Server normalizer | `crates/barbatos-server/src/multimodal.rs` — `flatten_content` (line 485), `format_image_placeholder` (line 311), applied at line 206 | Phase 4: stop flattening `image_url` parts to `[image: …]` text. Carry the image payload (bytes or a decoded-image handle) through `FlexibleChatMessage` → `barbatos_loader::ChatMessage` (server.rs lines ~1532, ~2000). Placeholder path stays for packs without a vision tower. |
| Message type | `crates/barbatos-loader` — `ChatMessage { content: Option<String>, … }` | Phase 4: add an images/parts field (today content is `Option<String>` and cannot carry an image at all). |
| Renderer | `crates/barbatos-loader/src/qwen4_tokenizer.rs` — `render_chat_prompt` (436), `render_chat_tokens` (520) | Phase 4: when a message carries images, emit `<\|vision_start\|>` + `<\|image_pad\|>` × merged-count + `<\|vision_end\|>` in place of the image part, and hand the decoded images to the forward path alongside the token stream. |
| KV / positions | `crates/barbatos-kv`, `qwen4/slot.rs`, `scheduler.rs` | Phase 3: image tokens occupy ordinary sequence positions and KV rows (count = merged tokens). No structural change; the M-RoPE question in §5 is the only unknown. |
| Generation entry | `crates/barbatos-core/src/qwen4/generate.rs` — `generate_chat_with_tools_tir_*` family | Phase 4: thread optional per-request image data from the server call into `run_embed_and_ple`. Decode/generate paths without images must be byte-identical to today. |

## 7. Remaining phases

- **Phase 2 — ViT + merger forward (CUDA).** Patch embed (as two
  temporal-slice convs, matching the reference split), 27 pre-LN blocks
  (fused QKV, GELU MLP), interpolated position embeddings, merger.
  Weights via the Phase 1 loader map. *Effort: the largest single build
  item. Risk: MEDIUM-HIGH — GELU variant (exact vs tanh), pos-embed
  interpolation mode, and patch ordering (row-major grid, temporal
  concat order) are all silent-wrong-answer hazards; only the Phase 5
  embedding gate catches them.*
- **Phase 3 — Embedding splice + KV/position handling.** Splice in
  `run_embed_and_ple` (host path), image-token position bookkeeping,
  flat-vs-M-RoPE A/B switch. *Effort: small-medium. Risk: MEDIUM —
  position scheme is genuinely unknown until parity speaks (§5).*
- **Phase 4 — Server + template support.** `multimodal.rs` stops
  flattening, `ChatMessage` grows an image channel, renderer emits the
  vision token bracket, generate entry threads images through.
  *Effort: medium. Risk: LOW-MEDIUM — mostly plumbing; the trap is
  keeping text-only behavior byte-identical for existing clients.*
- **Phase 5 — Parity gates.** (a) Tower gate: fixed test images →
  Barbatos tower output vs llama.cpp fork's mmproj embeddings
  (cosine similarity + max abs error per image; this isolates the
  tower from every LLM-side question). (b) End-to-end gate: same
  images + fixed prompts through llama-server (`--mmproj`) and
  Barbatos; compare first-token logits / greedy continuations.
  *Effort: small-medium. Risk: LOW as a gate, but it is where Phases
  2–3 mistakes surface — budget iteration time here, not in Phase 2.*
- **Phase 6 — Staging-window live test.** Branch build on a staging
  port against the production pack, image prompts through the real
  server path, then Jeff's call on merge/deploy. Production :8012 is
  not touched until this phase and only on Jeff's order.
  *Risk: LOW (isolated staging), gated on Phase 5 passing.*

**Riskiest item overall: Phase 2's silent-numerics surface** (GELU
flavor, position-embedding interpolation, patch/temporal ordering).
None of these fail loudly — the model would simply see slightly wrong
images. The Phase 5 tower-embedding gate exists precisely to catch
them before any end-to-end test conflates tower error with LLM error.

## 8. Phase 1 — what this branch implements

Loader only; no inference, no server wiring, no behavior change for any
existing pack.

- `traits.rs`: new `VisionTowerSpec` (section name/offset/bytes, block
  count, hidden size, MLP size, patch size, temporal patch, in-channels,
  position-embedding length, spatial merge factor, merger inner dim,
  output dim, dtype) + `ModelPack::vision_tower()` (default `None`).
- `basalt_mf.rs` (`BasaltContainer::open`): after the existing
  `meta.tensors` parse, collect tensors whose `section` is
  `vision/mmproj`. If none: `vision_tower()` stays `None` and loading
  is unchanged (covers every current non-Qwen4 pack, including the
  Inkling pack whose vision section has no enumerated tensors). If
  present: validate the anchor tensors and per-block tensor sets,
  derive the configuration from shapes (failing `open` loudly on a
  partial/inconsistent tower — a corrupt pack must not silently lose
  its vision weights), and mmap the section read-only via the existing
  `MmapRegion::map_section` (same pattern as `ple_mmap` /
  `token_embd_mmap`).
- Accessors: `BasaltContainer::vision_tower()`,
  `vision_tensor(name) -> Option<&TensorSpec>`,
  `vision_tensors() -> &BTreeMap<String, TensorSpec>`,
  `vision_mmap() -> Option<&MmapRegion>`.
- Tests (synthetic packs via the existing test builder, plus env-gated
  live-pack tests in the established `BARBATOS_TEST_*` style):
  section opens and tensor table parses; derived spec matches the
  Phase 0 inventory on the real Obliterated pack; a pack without
  enumerated vision tensors (real Inkling RSI-v3 pack) opens with its
  text path unchanged and `vision_tower() == None`; a synthetic
  partial tower fails `open` loudly.
