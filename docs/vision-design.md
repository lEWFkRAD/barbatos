# Barbatos Native Vision for Qwen4 — Design & Loader Specification

> **Status: Shipped.** Native Qwen4 vision is live end-to-end on main (BASALTMF `vision/mmproj` loader, Pillow-exact bicubic image preprocessor, 27-block GPU ViT vision tower, LM prefill embedding splice, and OpenAI multimodal `/v1/chat/completions` image handling). The sections below preserve the original Phase 0/1 design inventory and tensor specification.

Original design date: 2026-12-08 (branch `feat/qwen4-vision`, off `5f479ce`).
Direction (Jeff, 2026-12-08): "Barbatos absolutely needs to give images to Qwen."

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

## 9. Phase 2 — what this branch implements (ViT + merger forward)

Implemented in this branch on top of Phase 1 (head after Phase 2: see git
log). Production (:8012) untouched; all work in the worktree/branch.

- `cuda/src/qwen4_vision.cu` — new kernels (F32 activations, BF16 weights):
  per-row LayerNorm with BF16 weight/bias, broadcast bias add, GELU,
  row permutation, fused position-embedding sampling (bilinear table
  lookup + add), vision M-RoPE, and a full bidirectional SDPA over the
  fused QKV buffer. All tower GEMMs reuse the existing
  `barbatos_bf16_gemm_f32`: GGUF storage of a linear weight with meta
  shape `[in, out]` is row-major `[out][in]` in memory, which is exactly
  that kernel's layout, so no transposes are needed anywhere.
- `crates/barbatos-cuda-sys/src/ffi/vision.rs` + header declarations —
  the seven `barbatos_vit_*` entry points.
- `crates/barbatos-core/src/qwen4/vision.rs` —
  `Qwen4VisionConfig::from_spec` (config from the Phase 1
  `VisionTowerSpec`), `Qwen4VisionWeights::load` (uploads all 333 BF16
  tensors through the loader map, byte-count-validated per tensor), and
  `Qwen4VisionTower::forward` / `forward_host`.
- Input boundary for Phase 3 preprocessing: F32 patch vectors in natural
  raster order, each of length `in_channels * temporal_patch *
  patch_size^2` ordered `[channel][temporal][dy][dx]`, values already
  normalized. The patch embedding is a GEMM with the fused
  `[16,16,2,3,1152]` weight plus bias — equivalent to the reference's
  two temporal Conv2D slices summed over a duplicated still frame
  (`build_inp_temporal_merge`).
- The merger needs no gather kernel: tokens are permuted into
  spatial-merge order immediately after patch embedding, so the merger's
  4608-wide input is a plain reinterpretation of consecutive rows.

Tests: host tests for the config derivation and the merge permutation;
a tiny synthetic tower (2 blocks, hidden 64) run end to end on GPU
through the same code path (shape, finiteness, determinism); a live-pack
test (env-gated on `BARBATOS_TEST_VISION_PACK`, the Phase 1 variable)
uploading the real tower — 333 tensors, 893,142,496 bytes, 27 blocks —
plus an optional (`BARBATOS_TEST_VISION_FWD=1`) real-tower forward on a
2x2 patch grid producing a finite 2048-wide embedding. All green;
`cargo build --workspace` green; no new clippy warnings or fmt debt in
touched files.

### Pinned numerics (each from estate evidence, not assumption)

| Choice | Pinned value | Evidence |
|---|---|---|
| GELU flavor | **tanh approximation** `0.5x(1+tanh(sqrt(2/pi) x (1+0.044715 x^2)))` | Reference graph's `FFN_GELU` maps to `ggml_gelu` (mtmd-graph.cpp `build_ffn`); `ggml_gelu_f32` in ggml-cpu `vec.h` and `ggml_cuda_op_gelu_single` in ggml-cuda `unary.cuh` are both the tanh form. NOTE: HF transformers' Qwen3-VL uses erf-exact GELU — a real divergence from the llama.cpp reference. The Phase 5 gate is llama.cpp, so tanh is pinned; if an HF-side gate is ever adopted, this one kernel is the knob. |
| Pos-embed interpolation | bilinear, **align-corners**: `src = dst * (side-1)/(grid-1)` per axis, indices clamped, weights from the unclamped fraction | `resize_position_embeddings(GGML_SCALE_MODE_BILINEAR \| GGML_SCALE_FLAG_ALIGN_CORNERS)` in models/qwen3vl.cpp; coordinate math from the ggml upscale bilinear branch (ggml-cpu ops.cpp). |
| Pos table layout | row-major over (y, x): row `y*48 + x` | Verified by simulating the exact ggml reshape/permute chain of qwen3vl `build()` on an index-encoded table (the chain assigns row `y*48+x` to the token at (x, y)). |
| Token permutation | merge blocks row-major; inside a block (dx, dy) = (0,0), (1,0), (0,1), (1,1) | Same ggml chain simulation (permute -> cont_4d -> reshape -> permute -> cont_3d in qwen3vl `build()`); encoded as a host unit test. Position rows and RoPE coordinates follow the same permuted order, as in the reference. |
| Vision RoPE | split-half pairing (j, j+36); pairs j<18 rotated by **y**, j>=18 by **x**; angle = pos * 10000^(-(j mod 18)/18); theta 10000 | ggml-cuda `rope_vision` kernel + `rope_vision_cuda` (`theta_scale = freq_base^(-2/n_dims)`, n_dims = 36) and the `ggml_rope_multi(..., GGML_ROPE_TYPE_VISION, 32768, 10000, ...)` call in qwen3vl.cpp with sections [18,18,18,18] (only the first two sections are used by the vision kernel). Position planes [y, x, y, x] per the QWEN3VL case in mtmd-subcontext.cpp. This **corrects the Phase 0 picture**, which listed only the learned pos-embed: the tower applies BOTH the learned embedding AND vision M-RoPE. |
| Attention | bidirectional, no mask, scale `1/sqrt(head_dim)` = 1/sqrt(72) | mtmd_graph constructor: `kq_scale = 1.0f / sqrtf(d_head)`; qwen3vl `build_attn` called with a null mask. |
| Head count | 16 (head_dim 72) | GGUF twin `clip.vision.attention.head_count` (design doc section 3); stated as a named constant in code, not derived — the pack carries no such key (section 5 caveat 1). |
| Pre-LN | none | No pre-norm tensor exists in the pack inventory (section 2); the reference applies `pre_ln` only when the artifact carries one. |
| Deepstack | none | Unchanged from section 3 (no tensors; GGUF flags all false); the reference's deepstack branches are inert for this artifact. |

Phase 5 scaffolding note: `Qwen4VisionTower` is a standalone,
deterministic entry point (pack in -> embeddings out), which is the
Barbatos half of the tower-parity gate. The llama.cpp half (dumping the
reference tower's embeddings for identical patch inputs) is NOT built
here; the gate also still depends on Phase 3 preprocessing parity if it
is run end-to-end from pixels rather than from shared patch tensors.

## 10. Phase 3 — what this branch implements (image preprocessing)

Implemented in this branch on top of Phase 2. Production (:8012)
untouched; all work in the worktree/branch. Note on numbering: §6–§7
were written in Phase 0, where preprocessing shared a line with the
splice phase. As built, the order is Phase 2 = tower forward,
**Phase 3 = preprocessing (this section)**, Phase 4 = embedding
splice, Phase 5 = parity gates, Phase 6 = server/template wiring +
staging.

- `crates/barbatos-core/src/qwen4/vision_preprocess.rs` —
  `Qwen4ImagePreprocessor::from_vision_config` (parameters taken from
  the Phase 2 `Qwen4VisionConfig`: patch 16, temporal 2, merge 2,
  3 channels), `preprocess_image_bytes` (decode + pipeline),
  `preprocess_rgb8` (pipeline from an interleaved RGB8 buffer),
  `smart_resize` (the sizing rule, also public for testing), and
  `resize_bicubic_pillow` (the resampler). Output is
  `PreprocessedImage { patches, grid_w, grid_h, resized_width,
  resized_height }` — exactly the Phase 2 input boundary (§9):
  F32 patch vectors in natural raster order, each
  `[channel][temporal][dy][dx]`, pre-normalized.
- Decode: new dependency `image` 0.25 (`default-features = false`,
  features `png` + `jpeg` only) in `barbatos-core`. Decoded output is
  converted to interleaved RGB8 (`to_rgb8()`; alpha dropped, never
  composited — the reference's stb_image 3-channel load behaves the
  same way).
- Tests: 17 host tests in the module (exact patch-tensor values for
  solid color / gradient / checkerboard synthetics, token-grid sizes
  for several aspect ratios, sizing-rule cases including the
  half-to-even edge, resampler identity/solid/single-pixel cases,
  PNG round-trip exactness, JPEG shape/range, malformed-input
  errors) plus an env-gated live test
  (`BARBATOS_TEST_VISION_PACK` + `BARBATOS_TEST_VISION_IMAGE`)
  running a real image through preprocessing and the real Phase 2
  tower. Live result 2026-12-08: the reference's own
  `tools/mtmd/test-1.jpeg` (640×488) → resized 640×480, grid 40×30,
  **300 image tokens**, finite (300, 2048) embeddings.
  `cargo test -p barbatos-core`: 77/77 green; `cargo build
  --workspace` green; no clippy warnings or fmt debt in touched
  files (the workspace carries pre-existing fmt debt in unrelated
  files; it was deliberately left alone).

### Pinned preprocessing rules (each from estate evidence)

| Choice | Pinned value | Evidence |
|---|---|---|
| Sizing algorithm | `calc_size_preserved_ratio`: round each edge to the nearest multiple of 32 (half-to-even), floor of one factor; if over max_pixels, scale by `beta = sqrt(w*h/max)` and floor to the factor; if under min_pixels, scale by `beta = sqrt(min/(w*h))` and ceil to the factor; f32 arithmetic | Qwen3-VL images use the dyn-size preprocessor (`mtmd_image_preprocessor_qwen3vl` inherits `dyn_size` — "same as dyn_size for images", mtmd-image.h); `dyn_size::get_target_size` calls `img_tool::calc_size_preserved_ratio` with align = patch × merge and `image_round_half_even = true` (set in the QWEN3VL case of mtmd-model.cpp). The class's own HF-style `smart_resize` static is the video/LFM path, not the image path. |
| Pixel budget | min 8,192; max 4,194,304 | The mmproj GGUF carries **no** `clip.vision.image_min_pixels` / `image_max_pixels` keys (verified by dumping its metadata), so the reference falls back to `set_limit_image_tokens(8, 4096)` in the QWEN3VL case: bounds = tokens × (16×2)². |
| Resize filter | Pillow-compatible **bicubic**, separable, horizontal pass then vertical; Catmull-Rom-style kernel a = −0.5, support 2, filter widened by the scale on downscale (antialiasing); weights normalized, quantized to 22-bit fixed point; per-pass +0.5 rounding bias, output clipped to [0, 255]; a dimension already at target size is copied, not resampled | QWEN3VL case sets `image_resize_algo = RESIZE_ALGO_BICUBIC`, `image_resize_pad = PAD_NONE`; algorithm ported line-for-line from `img_tool::resize_pillow` in mtmd-image.cpp. |
| Normalize | `(px/255 − mean) / std` per channel, f32; mean = std = [0.5, 0.5, 0.5] | `mtmd_image_f32::from_u8` + `normalize` (mtmd-impl.h); values from GGUF `clip.vision.image_mean` / `image_std`. |
| Temporal handling | still image duplicated over both temporal slots of the patch vector | `build_inp_temporal_merge` (mtmd-graph.cpp): for a still (n_batch == 1) both temporal Conv2D slices run over the same frame and sum — identical to the Phase 2 GEMM boundary (§9). |
| Token count | `(H/32) × (W/32)` merged tokens for the resized H×W | factor 32 = patch 16 × merge 2 (§3). |

### Parity-gate-pending marks (Phase 5 arbitrates; nothing silently guessed)

- **JPEG/PNG decode deltas:** the reference decodes with stb_image;
  this branch decodes with the `image` crate (png + zune-jpeg).
  IDCT and PNG-filter implementations can differ by ±1 per pixel, and
  16-bit PNG down-conversion differs in method (stb takes the high
  byte; the `image` crate scales). The Phase 5 tower gate run
  end-to-end from pixels will measure whether any of this matters.
- **CMYK / exotic color spaces:** conversion formulas differ between
  stb_image and the `image` crate; untested either way. sRGB inputs
  (the overwhelmingly common case) are unaffected.
- **EXIF orientation:** neither the reference nor this implementation
  applies it — consistent, recorded so it is a decision, not an
  oversight.
- **Custom pixel budgets:** the reference CLI can override the budget
  (`--image-min-tokens` / custom tokens in hparams). Barbatos exposes
  no such knob yet; the pinned defaults above are the only behavior.

## 11. Phase 4 — what this branch implements (embedding splice)

Implemented in this branch on top of Phase 3. Production (:8012)
untouched; all work in the worktree/branch. The tower and preprocessor
are NOT wired to the server in this phase (that is Phase 6); the splice
is exercised at the core level only.

- `crates/barbatos-core/src/qwen4/vision_splice.rs` — the splice
  contract and its implementations:
  - `Qwen4VisionEmbeddings`: host bundle of tower output rows
    (`row_count * hidden` F32, validated as a non-zero multiple of the
    LM embedding width at construction).
  - `validate_vision_splice`: the exact-match check, run before any
    embedding work so a mismatch aborts the forward cleanly.
  - `splice_vision_rows_host` / `splice_vision_rows_device`: overwrite
    the `x_emb` rows at `<|image_pad|>` positions with vision rows, in
    token-stream order — host path splices the host embedding buffer
    before upload; device path copies each vision row into its row
    offset in the device `x_emb` on the forward stream, after the
    embedding kernel and before HC expansion.
  - `vision_row_position` / `image_row_positions`: the position
    scheme for image rows, stated in exactly one place (see below).
- `crates/barbatos-core/src/qwen4/forward.rs` —
  `run_embed_and_ple` gained a `vision: Option<&Qwen4VisionEmbeddings>`
  parameter, threaded from `forward_chunk_inner` (all seven existing
  call sites in `graphs.rs` / `speculative.rs` pass `None`). New
  public entries: `forward_chunk_with_vision` (single chunk; DFlash2
  tap capture disabled — the drafter's taps are a text-path mechanism)
  and `forward_tokens_logits_with_vision` (validates the whole stream
  up front, then chunks like the text path and hands each chunk
  exactly its own vision rows). The splice runs inside
  `run_embed_and_ple` after token embedding fills `scratch.x_emb` and
  before `barbatos_qwen4_hc_expand_f32`, so everything downstream —
  HC expansion, per-layer PLE injection, attention, KV writes —
  treats spliced rows exactly like text rows.
- KV treatment: spliced rows occupy ordinary sequence positions and
  ordinary KV rows (count = merged token count), like any other
  token. No KV-structure change.

### Contract decisions (recorded, not silent)

- **Count mismatch is a hard error** — more or fewer vision rows than
  `image_pad` positions aborts the forward in validation, before any
  embedding work; there is no partial splice.
- **Stray `image_pad` is a hard error.** A token stream carrying
  `image_pad` positions with no vision embeddings supplied aborts on
  the fresh-embed path. The alternative — embedding `<|image_pad|>`
  as an ordinary text token — would feed the model a meaningless
  learned row and produce confident garbage; erroring is the honest
  behavior. Scope note: the check lives in `run_embed_and_ple`'s
  fresh-embed path; the CUDA-graph capture/replay paths stage
  embeddings ahead of time, never re-embed, and are unchanged (vision
  embeddings supplied on that path are themselves a hard error, since
  they could not be spliced).
- **Vision rows supplied to a pack with no `image_token_id`** are a
  hard error (nowhere to splice).
- **No-vision turns are byte-for-byte the old path**: with no image
  tokens and no embeddings, validation returns 0 and neither splice
  function runs.

### Position scheme (implementation note)

Flat positions, as designed in §5/§6: the image row at sequence index
`i` of a chunk starting at `pos_start` gets position `pos_start + i`,
identical to a text row. The forward kernels derive every row's
position as `pos_start + row_index`, so the scheme the kernels
implement for image rows is stated canonically in
`vision_splice::vision_row_position` — the single function a Phase 5
verdict in favor of 3-D M-RoPE would change, together with the kernel
position plumbing it names. `run_embed_and_ple` asserts (debug) that
every assigned image position lands inside the chunk's position
range.

### Tests

- Host unit tests (`vision_splice`): known constant vision rows
  spliced at known positions — image rows equal the vision rows in
  order, text rows byte-identical to their token embeddings, flat
  position assignment as designed; count mismatch errors in both
  directions, plus width mismatch and no-`image_token_id` errors;
  stray `image_pad` errors; no-vision/no-pad is a no-op.
- GPU test: the device splice on a real `DeviceBuf` produces exactly
  the host splice's output.
- Regression: the full existing `barbatos-core` suite passes unchanged
  (83/83, including all pre-existing Qwen4 forward-path tests);
  `cargo build --workspace` green; clippy warning count for
  `barbatos-core` identical to the pre-Phase-4 baseline (112 = 112)
  and rustfmt clean in all Phase 4 hunks (the crate carries
  pre-existing fmt debt in unrelated regions; left alone).
- Env-gated live test (`BARBATOS_TEST_VISION_SPLICE=1` +
  `BARBATOS_TEST_VISION_PACK` + `BARBATOS_TEST_VISION_IMAGE`):
  preprocesses the reference `test-1.jpeg`, runs the real tower, and
  prefills `[text, <|vision_start|>, <|image_pad|>×300,
  <|vision_end|>, text]` through `forward_tokens_logits_with_vision`,
  asserting finite, non-degenerate logits. **Status: written and
  gated, but not yet run to completion** — both attempts on
  2026-12-08 failed at `Qwen4Weights::load` with CUDA OOM:
  production :8012 holds ~78 GB of the 98 GB card, and the full LM
  weight set (18.38 GiB experts + dense weights + tower + scratch)
  does not fit in the remaining ~19.7 GB. The capped-expert-budget
  path cannot shrink it usefully (the residency planner fills layers
  in order and errors once a later layer cannot hold one expert).
  The test is expected to run in the Phase 6 staging window, when
  the card has room; generation quality remains a Phase 5/6 claim
  regardless.

## 12. Phase 5 — tower parity gate (BUILT AND RUN 2026-12-08)

Tower-level gate only, as scoped: Barbatos tower embeddings vs the
estate llama.cpp fork's mtmd embeddings for identical images. The
end-to-end full-model gate and the Phase 4 live splice test remain
parked for the Phase 6 staging window (production :8012 holds the
card; nothing in this phase touched production).

### Comparison route (sound, direct)

The reference exposes its post-merger tower embeddings through the
public mtmd C API, so the gate compares exactly the quantity the
design intended — no proxy. Harness: `tools/vision-parity/mtmd_dump.cpp`
(tiny C++ program against the fork's `libmtmd`): GGUF text model
loaded mmap with `n_gpu_layers = 0` (tokenizer / `n_embd` source
only), mmproj via `mtmd_init_from_file` with **mtmd default context
params** (image token limits from metadata → the QWEN3VL fallback
`set_limit_image_tokens(8, 4096)` of §10) on the **CUDA** backend,
mirroring the serving stack; `mtmd_tokenize` →
`mtmd_encode_chunk` → `mtmd_get_output_embd`. Two input routes: an
image file (stb_image decode — the serving path) and `--rgb`
(byte-identical pixels via `mtmd_bitmap_init`, bypassing decode).
Barbatos side: env-gated test `dump_live_tower_embeddings_for_parity`
(Phase 3 preprocessing + Phase 2 forward), same VDMP dump format.
Both sides write rows × 2048 f32.

One deliberate deviation from the estate's *launched* configuration:
`launch-qwen4-35b.sh` passes `--image-min-tokens 1024`, which would
upscale small inputs far beyond the §10 pinned defaults. The gate
compares both implementations at the reference defaults Barbatos
implements; the launch override is a serving-config question for
Phase 6, recorded here so it is not lost.

Route wrinkle worth keeping: this fork's `mtmd_input_text` carries a
`text_len` field; leaving it uninitialized makes `mtmd_tokenize`
fail with `std::bad_alloc`.

### Test images and headline numbers

Reference = llama.cpp CUDA unless noted. "Self" = reference CUDA vs
reference CPU on identical pixels (the backend-noise yardstick).

| Case | Input route | Tokens (grid) | cos mean | cos min | mean abs diff | rel L2 mean |
|---|---|---|---|---|---|---|
| checker 256x192 | identical RGB | 48 (8x6) | 0.99879 | 0.97738 | 0.001140 | 0.0367 |
| checker 256x192 | PNG file | 48 (8x6) | 0.99879 | 0.97738 | 0.001140 | 0.0367 |
| gradient 320x256 | identical RGB | 80 (10x8) | 0.99942 | 0.99068 | 0.001043 | 0.0330 |
| gradient 320x256 | PNG file | 80 (10x8) | 0.99942 | 0.99068 | 0.001043 | 0.0330 |
| test-1.jpeg 640x488 | JPEG file, both decode | 300 (20x15) | 0.99417 | 0.42288 | 0.002608 | 0.0443 |
| test-1 | identical RGB (PIL-decoded) | 300 (20x15) | 0.99442 | 0.62603 | 0.002825 | 0.0488 |
| photo crop 256x192 | identical RGB | 48 (8x6) | 0.99964 | 0.99306 | 0.000683 | 0.0200 |
| gradient 512x384 | identical RGB | 192 (16x12) | 0.99843 | 0.97748 | 0.001670 | 0.0563 |
| gradient 640x480 | identical RGB | 300 (20x15) | 0.99701 | 0.84198 | 0.001930 | 0.0674 |
| gradient 768x768 | identical RGB | 576 (24x24) | 0.99922 | 0.98637 | 0.001043 | 0.0380 |
| gradient wide 640x192 | identical RGB | 120 (20x6) | 0.99889 | 0.99103 | 0.001269 | 0.0460 |
| gradient tall 256x480 | identical RGB | 120 (8x15) | 0.99435 | 0.67428 | 0.002449 | 0.0735 |
| gray 256x192 / 256x480 / 640x480 | identical RGB | 48 / 120 / 300 | 0.99995 / 0.99994 / 0.99979 | ≥0.98929 | 0.000267 / 0.000261 / 0.000330 | ≤0.0152 |

Yardstick (reference vs itself, identical pixels): checker cos mean
0.99934, mean abs diff 0.000901; gradient 0.99967 / 0.000842;
test-1 0.99868 / 0.001175; grad-640x480 0.99956 / 0.000851;
crop 0.99948 / 0.000566. Barbatos-vs-reference-CPU is the same
family: checker 0.99966, gradient 0.99960, crop 0.99971 — on those
cases Barbatos sits *inside* the reference's own backend spread.

**Token-count gate: exact on every case** — counts and grids agree
everywhere (48 / 80 / 120 / 192 / 300 / 576), PNG routes are
bit-identical to raw-RGB routes on both implementations (PNG decode
is exact on both sides), and token counts confirm the §10 sizing
rule end to end.

### Isolation experiments (what the deltas are made of)

- **JPEG decode is a real, bounded delta (the §10 parity-pending
  mark, now measured).** Reference stb vs reference PIL-decoded
  pixels, same tower: cos mean 0.99827, min 0.76878. Barbatos zune
  vs Barbatos PIL: 0.99437 / min 0.58687. Decode deltas alone swing
  individual photo tokens hard on *both* implementations; the
  end-to-end JPEG comparison (0.99417) is the sum of this and tower
  compute noise, same order each.
- **Resize is exonerated for the measured downscale.** Barbatos's
  patch dump for test-1 from 640x488 is bit-identical to its patch
  dump from PIL's own 640x480 resize, and the reference's embeddings
  are bit-identical across the same two routes — all three resizers
  (Barbatos's Pillow port, PIL, the reference's `img_tool`) produce
  byte-identical 640x480 pixels for this case.
- **The position pathway is exonerated.** Solid-gray images (patch
  embeddings constant; position the only varying signal) agree at
  cos mean ≥0.99979 at every grid size including 40x30 and 16x30.
  A 48x48-patch gradient — pos-embed sampling exactly identity,
  longest sequence (2304 patches) — agrees at 0.99922, which also
  clears the attention/sequence-length family.
- **Trig precision is exonerated by A/B:** switching the tower RoPE
  kernel from `__sincosf` to precise `sincosf` changed no output bit
  (reverted; kept out of the branch).
- **The residual is unstructured.** On the hardest cases Barbatos
  sits ~2.2-2.4x the reference self-spread in mean abs diff
  (test-1: 0.00283 vs 0.00118; grad-640x480: 0.00193 vs 0.00085),
  with a tail of sensitive tokens. But per-token error carries no
  systematic signature: max per-dim signed bias 0.026 of a std
  (self-check: 0.009), scale-error projection mean ≈ -0.005, top
  error channels differ per image and match the self-check's
  qualitative pattern, worst-token sets do not align with position,
  axis (after the gray/identity controls), or channel. Every
  pinned-choice error would leave structure of one of those kinds;
  accumulated cross-implementation floating-point divergence
  (independent GEMM tiling, fused QKV, custom online-softmax SDPA
  vs ggml's graph) amplified by sharp attention on high-frequency
  content leaves exactly this pattern.

### Verdict

Thresholds used: token count/grid exact (hard gate); noise-level =
per-case cos mean ≥ 0.99, Barbatos-vs-reference mean abs diff within
~3x the reference's own CUDA-vs-CPU spread on identical inputs, and
no structural signature in the residual. **All cases pass.** The
pinned numerics of §9 stand confirmed at tower level: tanh GELU,
align-corners bilinear pos-embed sampling, the merge permutation,
in-tower vision M-RoPE (sections/pairing/theta), bidirectional
attention at scale 1/sqrt(72), and the §10 preprocessing rules
(sizing, Pillow bicubic, 0.5/0.5 normalize, temporal duplication) —
with the JPEG-decode caveat of §10 confirmed as a real but bounded
±few-token effect, inherent to any decoder pairing (the reference
exhibits it against PIL on its own).

**Explicitly NOT arbitrated by this gate:** the language-side
splice position scheme (flat positions vs 3-D M-RoPE, §5/§11). This
gate compares tower outputs only; positions enter it solely through
the tower's own (now confirmed) internal M-RoPE. The flat-vs-M-RoPE
question, end-to-end logits/greedy parity, and the Phase 4 live
splice test all remain for the Phase 6 staging window, when the
card has room beside (or instead of) production.
## 13. Phase 6 — server and template wiring (code half, BUILT 2026-12-08)

Implemented in this branch on top of Phase 5. Production (:8012)
untouched; build and unit tests only — nothing in this section has
loaded the full model beside production. The live half of Phase 6
(staging-window end-to-end tests) remains open; see the end of this
section.

### Serving-config decision (the §12 open question)

`launch-qwen4-35b.sh` passes `--image-min-tokens 1024` to the
reference server; §10 pinned the reference *defaults* (min 8,192 px /
max 4,194,304 px, i.e. `set_limit_image_tokens(8, 4096)`) as the only
implemented behavior, and the §12 parity gate validated the tower at
those defaults. **Decision: Phase 6 implements the reference
defaults and adds no budget knob.** Basis: the gate's numbers are
only known-good at the defaults; shipping the launch override would
change every image's token count away from the validated
configuration for a serving preference, not a correctness reason. If
staging shows small-image quality wants the override, it lands as an
explicit serving option with its own gate run, not as a silent
default change.

### What was wired

- **Message channel (barbatos-loader).** `ChatMessage` grows
  `images: Vec<ChatImage>` (serde-defaulted, so old payloads and
  text-only messages are untouched). `ChatImage` carries the raw
  encoded bytes, the exact legacy `[image: ...]` placeholder text for
  its segment, and a `token_count` the generation layer fills in.
  Image positions inside the flattened content string are marked with
  private-use sentinels (`vision_image_sentinel(k)`, U+E000/U+E001) —
  content-addressable, order-preserving, and never emitted by the
  flattening of text parts.
- **Server normalizer (barbatos-server `multimodal.rs`).** Image
  parts stop flattening unconditionally: when the part's bytes can be
  extracted inline (base64 `data:` URI or bare base64 payload,
  PNG/JPEG by magic bytes, 20 MiB decoded cap) the image is carried
  on the message and its segment is the sentinel. Remote `http(s)`
  URLs are never fetched, and unextractable parts (remote URLs,
  unsupported formats, oversize) keep the exact legacy placeholder.
  `downgrade_vision_messages` substitutes the stored placeholders
  back and drops the bytes, reproducing the pre-vision content
  byte-for-byte.
- **Server gating (`chat_completions`).** The vision path is taken
  only when the selected model routes to the Qwen4 runtime AND the
  loaded pack has a tower (`Qwen4PeerRuntime::has_vision_tower`).
  Every other backend (Inkling, tower-less packs, non-Qwen4 models)
  receives the downgrade before the turn is built.
- **Renderer (barbatos-loader `qwen4_tokenizer.rs`).**
  `render_chat_tokens` emits, at each sentinel, the vision span by
  token ID (`<|vision_start|>`, `<|image_pad|>` x token_count,
  `<|vision_end|>`); surrounding text goes through the same
  injection-safe ordinary encoding as text-only turns. Hard errors:
  a carried image whose sentinel is missing, whose token count was
  never computed, or a tokenizer lacking the vision specials. The
  string renderer substitutes the literal bracket text (or the
  stored placeholder when no count exists yet). Messages without
  images take the exact pre-existing code path; sentinel-looking
  text in an image-less message encodes as ordinary bytes (pinned
  by a regression test).
- **Weights (barbatos-core).** `Qwen4Weights::vision`:
  `Qwen4VisionTower` uploaded at load when the pack enumerates a
  tower spec (Phase 1), its bytes added to `total_vram_bytes`. A
  pack with a spec whose tensors fail to upload fails the whole load
  loudly — a tower is never silently dropped. Tower-less packs load
  exactly as before.
- **Generation (barbatos-core `generate.rs`).** A turn carrying
  images: preprocesses every image (CPU) in message order, fills
  token counts, renders, runs the tower on the executor stream, and
  validates the full splice contract against the rendered stream
  before prefill. Prefill threads a `VisionChunkCursor`
  (vision_splice.rs) through the segment chunker and the tail,
  dispatching chunks to `forward_chunk_with_vision`; the tail's
  first token comes from the new
  `forward_tokens_sampled_with_vision_and_topk` (executor: chunks
  via the vision forward, greedy top-k or the exact penalty +
  top-k/p sampler — the vision forward has no DFlash2 taps or RSI
  overlay, so the overlay sampled entry could not be reused).
  Tier-0 context text sees the legacy placeholders, never sentinels.

### Contract decisions (recorded, not silent)

- **Vision turns skip the prefix-snapshot machinery entirely** (no
  restore, no saves, no `prefix_tokens` assignment). Snapshots are
  keyed by token ids, and two different images produce the identical
  token stream (vision_start + image_pad x N + vision_end): a
  restored snapshot could silently serve another image's KV. Vision
  turns always reset and prefill in full.
- **Vision + RSI overlay is rejected** at turn preparation ("vision
  turns do not support RSI overlays in Phase 6"). Combining them is
  future work, not a silent degradation.
- **The Phase 4 hard-error rule is preserved end to end:** an
  image_pad token with no vision embeddings behind it aborts the
  forward (renderer, splice validation, and cursor `finish` all
  enforce their piece); nothing degrades silently to text.
- **Preprocessing runs twice per image turn** (once for token
  counts before rendering, once for patches before the tower
  forward), with a grid-equality check between the passes. The
  pipeline is deterministic, so the second pass is pure CPU waste
  (~ms) in exchange for not carrying patch buffers through the
  prepared-turn state; revisit only if profiling ever shows it.

### Tests

Workspace suite green (262 tests). New/updated coverage: renderer
span emission at the sentinel + both hard errors + the
sentinel-without-images regression guard (loader); cursor ordering,
finish, and mismatch errors (core); normalizer extraction variants
(data URI, bare base64, GIF/remote/non-image fallbacks), base64
decoder roundtrip, downgrade restoration and text-only no-op
(server); the updated Modesty multimodal parse test (server); and a
full-chain test — request JSON -> normalize -> preprocess at the
production tower geometry -> rendered-stream shape ->
`validate_vision_splice` accepts exactly the computed row count and
rejects count+1 (server). Text-only regression evidence: every
pre-existing suite passes unchanged, plus the two guards above.

### What still waits on the staging window (Jeff's call)

- Live end-to-end: branch build on a staging port against the
  production pack; real image prompts through the real server path
  (the Phase 4 live splice test included).
- The language-side position question (flat positions vs 3-D
  M-RoPE, §5/§11/§12) — arbitrated only by live logits.
- End-to-end logits/greedy parity vs the reference server.
- DFlash2 interaction with vision prefill (taps are off on the
  vision path by construction; live behavior unverified).
- The MTP staging items share the same window (production holds
  ~78 of 98 GB; the full weight set does not fit beside it).
