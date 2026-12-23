# Glimmer Ontology

Status: working ontology for Muse Glimmer 1.5 (30B, NVFP4) as implemented
in Barbatos. Not a universal theory of neural networks. Do not import
spinor or Boltzmann language into the hidden state unless a definition
below says so.

Sources of truth, in order: `crates/barbatos-core/src/glimmer/forward.rs`,
`weights.rs`, `mod.rs`, and the live `/v1/models` metadata. This doc
summarizes those. If it disagrees with the code, the code wins.

## 1. The one persistent state

There is exactly one vector that survives across layers:

- **Residual stream** `x` in R^6656. Every sublayer reads `x`, computes
  a delta, and adds it back through `post_ablate_rmsnorm_add`. Nothing
  overwrites `x` directly. A layer is therefore an operator on `x`, not
  a new representation.

Everything else is transient scratch, a weight, or memory (section 2).
Calling a hidden activation a "feature" is shorthand only. The
ontology term is: *state* (residual stream), *memory* (KV cache),
*operator* (sublayer), *gauge* (norm), *decision* (sampling).

## 2. Two stores, no third

The image's "two compartments" is made precise here:

| Store | What it holds | Who writes it | Who reads it |
|---|---|---|---|
| **State** (residual stream) | Current token's vector, layer by layer | Each sublayer, via residual add only | Next sublayer |
| **Memory** (KV cache) | Past tokens' keys and values, per layer | Attention, at KV-write time | Later tokens' attention |

There is no global workspace, no recurrent hidden state, and no
"collapse" step. Prefill and decode differ only in how many rows are
processed per step, not in the ontology.

## 3. Operators

### Attention: cross-token mixing only

- GQA: 32 query heads, 2 KV heads, head_dim 128.
- QK-norm (eps 1e-5), then NEOX RoPE with per-layer theta, then KV write.
- 39 sliding-window layers (window 2048, BF16 KV) and 13 global NoPE
  layers (theta = 0). SWA vs global is a memory policy, not a
  different kind of attention.
- Gated output: `sigmoid(gate) * o`, then `o_proj`, then residual add.
- Attention does not create information. It reweights memory by
  query-key similarity. "Database lookup" is wrong: there is no exact
  key match, and values are mixed, not retrieved.

### FFN: per-token mixing only

- Fused gate/up (39936 wide), SwiGLU, then down-projection, then
  residual add. It never sees another token. It transforms the
  current state in place, in the residual basis.

### Norm: gauge fixing, not a feature

- Pre-sublayer RMSNorm uses eps 1e-5 with pre-shifted weights `1 + w`.
- Post-sublayer RMSNorm uses eps 1e-8.
- A norm fixes scale so the next operator sees a comparable magnitude.
  It does not encode content. Do not describe norm outputs as
  "normalized features" in design docs; say "gauge-fixed state".

### Position: rotation, not a coordinate

- RoPE rotates query/key pairs by an angle depending on position and
  per-layer theta. Position is relative phase, not an absolute index
  stored in the vector.
- Global layers have theta = 0: they are position-blind by design.
  That is a degenerate limit of RoPE, not a missing feature.

### Output: the only Boltzmann place

- Final norm, LM head (NVFP4), logit softcap 20 (`tanh` squash).
- Softmax at temperature T is the Boltzmann distribution
  `p_i ∝ exp(logit_i / T)`. This is the one place thermodynamic language
  is literal: logits are negative energies, T sets sharpness.
- Hidden states are not Boltzmann. Sampling is.

### Abliteration: an edit to state, not a layer

- Rank-1/2 direction removed inside `post_ablate_rmsnorm_add`. It acts
  on the residual stream at every sublayer. It is a property of the
  state, not a separate module.

## 4. Representation vs mathematics

Quantization changes storage, not the ontology:

- Weights: NVFP4. Activations: Q8_1 quantized once per row.
- KV: BF16 for SWA rings, NVFP4/BF16 for global layers.
- These discard precision to buy memory and speed. They do not change
  what state, memory, or operators mean. Never argue about the model
  from its dtype.

## 5. Degenerate limits (the image's claim, corrected)

| Image claim | Actual Glimmer fact | Limit |
|---|---|---|
| Vectors in high-dim space | Residual stream in R^6656 | Base case |
| Q/K/V as database lookup | GQA attention over KV memory | Soft, mixed retrieval |
| Residuals as patches | Residual add is the only state update | Not a patch; the mechanism |
| RoPE as heuristic | Per-layer NEOX rotation; theta=0 on global layers | Position-blind limit |
| Softmax as separate trick | Boltzmann distribution over logits at sampling | T -> 0 is argmax |
| Optimizers as scalar updates | Training-time only; not in inference ontology | Inference has no optimizer |
| Spinor physics | No spinor in the forward pass. Head_dim 128 pairs rotate under RoPE; that is 2D rotation, not spinor physics | Do not use "spinor" for hidden states |
| Two compartments | State (residual) + Memory (KV) | Exact, see section 2 |

## 6. Rules for using this ontology

1. Name the store first: state, memory, weight, or scratch. If a
   design cannot say which, it is underspecified.
2. Every new sublayer must state: input store, output store, gauge
   (which eps), and what it discards.
3. "Attention" means cross-token only. "FFN" means per-token only.
   Anything else needs a new operator name.
4. Boltzmann only at sampling. Spinor only if a definition is given.
5. When in doubt, check `forward.rs` before writing prose about it.

## What this does not claim

- No master equation unifies these operators yet. The table above is
  bookkeeping, not a derivation.
- No claim that SWA/global split, GQA ratio, or softcap are optimal.
  They are measured choices in this pack.
- Training dynamics (Muon, GO-MUON, WSD schedules) belong to a separate
  training ontology. They do not appear in inference.
