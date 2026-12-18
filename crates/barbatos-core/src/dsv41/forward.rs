//! Full 40-layer multi-session DeepSeek-V4.1-Flash-1214 forward engine.
//!
//! One call executes ONE flat batch of `B = 1..=64` concurrent sessions
//! (mixed chunked prefill + batched decode) with `rows = 1..=256` tokens.
//!
//! ## Exact `super::weights` contract (Lane 1 `dsv41/weights.rs`)
//!
//! This module references the following fields/methods. Every `DeviceBuf`
//! format is listed explicitly so the weights loader can match it 1:1.
//!
//! ```text
//! Dsv41Weights {
//!   geometry: DeepSeek41ModelGeometry,          // barbatos_loader
//!   engram_prefetcher: EngramPrefetcher,        // super::engram
//!   tier_manager: TierManager,                  // super::tier_manager
//!   kv_pool: Dsv41KvPoolGpu,
//!   layers: Vec<Dsv41LayerWeights>,             // len == geometry.n_layers
//!   token_embd: DeviceBuf,                      // BF16 [n_vocab, n_embd]
//!   output_norm: DeviceBuf,                     // F32  [n_embd]
//!   output_head: DeviceBuf,                     // Q8_0 SoA [n_vocab, n_embd]
//! }
//!
//! Dsv41KvPoolGpu {
//!   max_slots: usize,                           // 1..=64
//!   max_ctx: usize,
//!   fp8: bool,                                  // true: FP8/FP4 packed rows
//!   fn slot_swa_ptrs(&self, layer: usize) -> &DeviceBuf;          // u64[max_slots]
//!   fn slot_kv_ptrs(&self, kv_src_idx: usize) -> &DeviceBuf;      // u64[max_slots]
//!   fn slot_ik_ptrs(&self, idx_src_idx: usize) -> &DeviceBuf;     // u64[max_slots]
//!   fn slot_state_kv_ptrs(&self, kv_src_idx: usize) -> &DeviceBuf;    // u64[max_slots]
//!   fn slot_state_score_ptrs(&self, kv_src_idx: usize) -> &DeviceBuf; // u64[max_slots]
//! }
//! // kv_src_idx / idx_src_idx are indices into geometry.kv_source_layer_ids
//! // (0..=3 for layers 2, 8, 14, 20; index keys live beside the compressed
//! // latent in the same cache-owning layer).
//!
//! Dsv41LayerWeights {
//!   descs_dev: DeviceBuf,                       // Dsv41ExpertDesc[n_expert]
//!   staging_ctx: *mut ffi::Dsv41StagingCtx,
//!   hc_attn_fn: DeviceBuf,                      // F32 [24, 4*n_embd]
//!   hc_attn_scale: DeviceBuf,                   // F32 [3]
//!   hc_attn_base: DeviceBuf,                    // F32 [24]
//!   hc_ffn_fn: DeviceBuf,                       // F32 [24, 4*n_embd]
//!   hc_ffn_scale: DeviceBuf,                    // F32 [3]
//!   hc_ffn_base: DeviceBuf,                     // F32 [24]
//!   attn_norm: DeviceBuf,                       // F32 [n_embd]
//!   ffn_norm: DeviceBuf,                        // F32 [n_embd]
//!   attn_q_a: DeviceBuf,                        // Q8_0 SoA [q_lora_rank, n_embd]
//!   attn_q_a_norm: DeviceBuf,                   // F32 [q_lora_rank]
//!   attn_q_b: DeviceBuf,                        // Q8_0 SoA [n_head*head_dim, q_lora_rank]
//!   attn_kv: DeviceBuf,                         // Q8_0 SoA [head_dim, n_embd]
//!   kv_norm: DeviceBuf,                         // F32 [head_dim]
//!   attn_sinks: DeviceBuf,                      // F32 [n_head]
//!   attn_output_a: DeviceBuf,                   // BF16 [o_groups, o_lora_rank, o_group_in]
//!   attn_output_b: DeviceBuf,                   // BF16 [n_embd, o_groups*o_lora_rank]
//!   // Optional, present on the layers noted:
//!   attn_compressor_kv: Option<DeviceBuf>,      // Q8_0 SoA [head_dim, n_embd]  (2,8,14,20)
//!   attn_compressor_gate: Option<DeviceBuf>,    // Q8_0 SoA [head_dim, n_embd]  (ratio 2 only: 2,8,14)
//!   attn_compressor_norm: Option<DeviceBuf>,    // F32 [head_dim]              (2,8,14,20)
//!   indexer_attn_k: Option<DeviceBuf>,          // BF16 [index_head_dim, head_dim] (2,8,14,20)
//!   indexer_k_norm: Option<DeviceBuf>,          // F32 [index_head_dim]        (2,8,14,20)
//!   indexer_attn_q_b: Option<DeviceBuf>,        // Q8_0 SoA [index_n_heads*index_head_dim, q_lora_rank] (2,8,14,20,24,28,32,36)
//!   indexer_proj: Option<DeviceBuf>,            // Q8_0 SoA [index_n_heads, n_embd]                    (2,8,14,20,24,28,32,36)
//!   engram_kv: Option<DeviceBuf>,               // BF16 [5*n_embd, engram_cols*engram_head_dim] (1,14)
//!   engram_gate: Option<DeviceBuf>,             // F32 [4*n_embd]              (1,14)
//!   ffn_gate_inp: DeviceBuf,                    // Q8_0 SoA [n_expert, n_embd]
//!   exp_probs_b: DeviceBuf,                     // F32 [n_expert]
//!   ffn_gate_shexp: DeviceBuf,                  // Q8_0 SoA [n_ff_exp, n_embd]
//!   ffn_up_shexp: DeviceBuf,                    // Q8_0 SoA [n_ff_exp, n_embd]
//!   ffn_down_shexp: DeviceBuf,                  // Q8_0 SoA [n_embd, n_ff_exp]
//! }
//! ```
//!
//! Q8_0 SoA layout (Barbatos `dense_gemv.cu`): `[out_dim * in_dim]` int8
//! quantized values followed by `[out_dim * (in_dim / 32)]` fp16 block scales.
//! BF16 buffers are row-major little-endian `u16` bits.

use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};

use anyhow::{bail, Result};
use barbatos_cuda_sys::{
    ffi, CudaEvent, CudaGraphExec, CudaStream, DeviceBuf, StreamCaptureGuard,
};
use barbatos_loader::{DeepSeek41ModelGeometry, IndexMode};

use super::dspark::dspark_v2_enabled;
use super::engram::SessionStep;
use super::graphs::{
    cuda_graphs_enabled_by_env, graph_key_for_batch_opts, graphs_allowed, Dsv41GraphCache,
    Dsv41GraphEntry, Dsv41GraphKey, Dsv41StagedGraphSet,
};
use super::scratch::{
    check_rc, q8_1_bytes, Dsv41Scratch, DSV41_CAND_BLOCKS, DSV41_ENGRAM_COLS, DSV41_HC_COEF,
    DSV41_HC_EPS, DSV41_HC_MULT, DSV41_IDX_DIM, DSV41_IDX_HEADS, DSV41_ROPE_DIMS, DSV41_ROPE_STEPS,
};
use super::weights::Dsv41Weights;

/// Which RoPE table a layer uses (spec 03 section 2.1): ratio-0 window layers
/// use base 10000 with no YaRN; compressed layers use base 160000 with YaRN
/// factor 16 / original context 65536.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dsv41RopeKind {
    Window,
    Compressed,
}

/// Pure per-layer execution descriptor derived from geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dsv41LayerSchedule {
    pub layer: usize,
    pub compress_ratio: u8,
    pub kv_source: Option<usize>,
    pub index_source: Option<usize>,
    pub index_mode: IndexMode,
    pub owns_cache: bool,
    pub engram_slot: Option<usize>,
    pub rope: Dsv41RopeKind,
    /// Layers 2..39 read a compressed cache in `dsv41_sparse_mqa_f32`.
    pub uses_compressed_kv: bool,
}

/// Build the 40-entry layer schedule. No loops, no passes.
pub fn layer_schedule(geom: &DeepSeek41ModelGeometry) -> Vec<Dsv41LayerSchedule> {
    (0..geom.n_layers)
        .map(|layer| {
            let ratio = geom.compress_ratio(layer);
            Dsv41LayerSchedule {
                layer,
                compress_ratio: ratio,
                kv_source: geom.kv_source(layer),
                index_source: geom.index_source(layer),
                index_mode: geom.index_mode(layer),
                owns_cache: geom.owns_cache(layer),
                engram_slot: geom.engram_slot(layer),
                rope: if ratio == 0 {
                    Dsv41RopeKind::Window
                } else {
                    Dsv41RopeKind::Compressed
                },
                uses_compressed_kv: ratio != 0,
            }
        })
        .collect()
}

/// `(model_layer, engram_slot)` pairs in prefetch-ticket order.
///
/// The prefetch is issued once before layer 0; layer 1 waits slot 0 and layer
/// 14 waits slot 1, so layer 14's NVMe reads overlap layers 0..13.
pub fn engram_wait_schedule(geom: &DeepSeek41ModelGeometry) -> Vec<(usize, usize)> {
    geom.engram_layer_ids
        .iter()
        .enumerate()
        .map(|(slot, &layer)| (layer, slot))
        .collect()
}

/// Index of a cache-owning layer in `geometry.kv_source_layer_ids`.
pub fn kv_source_index(geom: &DeepSeek41ModelGeometry, layer: usize) -> Option<usize> {
    let src = geom.kv_source(layer)?;
    geom.kv_source_layer_ids.iter().position(|&l| l == src)
}

/// Basalt 0.7.2 Layer-20 prefill prompt-skip threshold.
///
/// Only layers `[2, 8, 14, 20]` own long-range compressed KV; layers 21..39
/// read only a 128-token sliding window. A pure-prefill chunk whose rightmost
/// token is strictly more than this many tokens before the end of its prompt
/// cannot affect layers 21..39, so it can stop after layer 20.
pub const PROMPT_SKIP_TAIL_TOKENS: usize = 2668;
/// Number of layers executed when prompt-skip fires (layers `0..=20`).
pub const PROMPT_SKIP_MAX_LAYER: usize = 21;
/// Escape hatch: set to `1` to disable prompt-skip unconditionally.
pub const PROMPT_SKIP_DISABLE_ENV: &str = "BARBATOS_DSV41_NO_PROMPT_SKIP";

/// True when `BARBATOS_DSV41_NO_PROMPT_SKIP=1` (or `true`).
pub fn prompt_skip_disabled_by_env() -> bool {
    match std::env::var(PROMPT_SKIP_DISABLE_ENV) {
        Ok(v) => {
            let v = v.trim();
            v == "1" || v.eq_ignore_ascii_case("true")
        }
        Err(_) => false,
    }
}

/// Opt-in env var enabling the per-stage GPU timing breakdown. Any value
/// other than `1`/`true` (or unset) leaves the profiler compiled out of the
/// hot path: zero extra events, syncs or allocations.
pub const PROFILE_TIMING_ENV: &str = "BARBATOS_DSV41_PROFILE_TIMING";
/// Number of stages reported by the timing profiler.
pub const PROFILE_STAGE_COUNT: usize = 8;
const STAGE_ENGRAM: usize = 0;
const STAGE_MHC: usize = 1;
const STAGE_QKV: usize = 2;
const STAGE_MQA: usize = 3;
const STAGE_OUT: usize = 4;
const STAGE_RSHEXP: usize = 5;
const STAGE_MOE: usize = 6;
const STAGE_LM_HEAD: usize = 7;

fn env_flag_enabled(name: &str) -> bool {
    match std::env::var(name) {
        Ok(v) => {
            let v = v.trim();
            v == "1" || v.eq_ignore_ascii_case("true")
        }
        Err(_) => false,
    }
}

/// True when `BARBATOS_DSV41_PROFILE_TIMING=1` (or `true`).
pub fn profile_timing_enabled_by_env() -> bool {
    env_flag_enabled(PROFILE_TIMING_ENV)
}

/// Checked once per process on the first forward; thereafter one cached bool.
#[inline]
fn timing_enabled() -> bool {
    static ONCE: OnceLock<bool> = OnceLock::new();
    *ONCE.get_or_init(profile_timing_enabled_by_env)
}

/// Phase class for a single forward call. Prefill, decode and mixed batches
/// are accumulated in separate buckets so a timing line never mixes them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BatchPhase {
    Decode,
    Prefill,
    Mixed,
}

impl BatchPhase {
    fn from_batch(batch: &ForwardBatch<'_>) -> Self {
        if batch.engram_steps.is_empty() {
            return if batch.tokens.len() <= 1 {
                Self::Decode
            } else {
                Self::Prefill
            };
        }
        let all_decode = batch.engram_steps.iter().all(|s| s.tokens.len() == 1);
        let all_prefill = batch.engram_steps.iter().all(|s| s.tokens.len() > 1);
        if all_decode {
            Self::Decode
        } else if all_prefill {
            Self::Prefill
        } else {
            Self::Mixed
        }
    }

    fn index(self) -> usize {
        match self {
            Self::Decode => 0,
            Self::Prefill => 1,
            Self::Mixed => 2,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Decode => "decode",
            Self::Prefill => "prefill",
            Self::Mixed => "mixed",
        }
    }
}

/// Number of MoE miss classes tracked per phase: zero-miss (all-hot tier-0)
/// versus cold-miss (tier-1 staging path executed).
const PROFILE_MISS_CLASSES: usize = 2;
const PROFILE_BUCKET_COUNT: usize = 3 * PROFILE_MISS_CLASSES;

#[derive(Clone, Copy)]
struct TimingBucket {
    steps: u64,
    rows_sum: u64,
    rows_min: u64,
    rows_max: u64,
    totals: [f64; PROFILE_STAGE_COUNT],
}

impl TimingBucket {
    const fn new() -> Self {
        Self {
            steps: 0,
            rows_sum: 0,
            rows_min: 0,
            rows_max: 0,
            totals: [0.0; PROFILE_STAGE_COUNT],
        }
    }
}

static TIMING_BUCKETS: Mutex<[TimingBucket; PROFILE_BUCKET_COUNT]> =
    Mutex::new([TimingBucket::new(); PROFILE_BUCKET_COUNT]);

/// Zero-sync GPU stage profiler built from chained CUDA events on `stream`.
/// Only created and touched when [`timing_enabled`] is true.
struct StageProfiler<'a> {
    enabled: bool,
    stream: &'a CudaStream,
    events: Vec<CudaEvent>,
    labels: Vec<usize>,
}

impl<'a> StageProfiler<'a> {
    fn new(enabled: bool, stream: &'a CudaStream) -> Self {
        let mut p = Self {
            enabled,
            stream,
            events: Vec::new(),
            labels: Vec::new(),
        };
        if enabled {
            match CudaEvent::new() {
                Ok(ev) if ev.record(stream).is_ok() => p.events.push(ev),
                _ => p.enabled = false,
            }
        }
        p
    }

    /// Record a stage-end event. `stage` is the stage that just finished.
    #[inline]
    fn mark(&mut self, stage: usize) {
        if !self.enabled {
            return;
        }
        match CudaEvent::new() {
            Ok(ev) => {
                if ev.record(self.stream).is_ok() {
                    self.labels.push(stage);
                    self.events.push(ev);
                }
            }
            Err(_) => self.enabled = false,
        }
    }

    /// Sync once, diff each consecutive event pair into its stage bucket and
    /// print an averaged breakdown line every 32 forward calls in the same
    /// (phase, cold-miss) bucket. Prefill, decode, mixed and cold/zero-miss
    /// calls never share a line or row average.
    fn finish(self, rows: usize, phase: BatchPhase, cold_miss: bool) {
        if !self.enabled || self.events.len() < 2 {
            return;
        }
        if self.stream.sync().is_err() {
            return;
        }
        let mut totals = [0.0f64; PROFILE_STAGE_COUNT];
        for i in 1..self.events.len() {
            if let Ok(ms) = self.events[i - 1].elapsed_ms(&self.events[i]) {
                let stage = self.labels[i - 1].min(PROFILE_STAGE_COUNT - 1);
                totals[stage] += ms as f64;
            }
        }
        let miss_class = if cold_miss { 1 } else { 0 };
        let bucket_idx = phase.index() * PROFILE_MISS_CLASSES + miss_class;
        let mut buckets = match TIMING_BUCKETS.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let b = &mut buckets[bucket_idx];
        if b.steps == 0 {
            b.rows_min = rows as u64;
            b.rows_max = rows as u64;
        } else {
            b.rows_min = b.rows_min.min(rows as u64);
            b.rows_max = b.rows_max.max(rows as u64);
        }
        b.steps += 1;
        b.rows_sum += rows as u64;
        for (w, t) in b.totals.iter_mut().zip(totals.iter()) {
            *w += *t;
        }
        if b.steps % 32 == 0 {
            let steps = b.steps;
            let avg = |v: f64| v / steps as f64;
            let total: f64 = b.totals.iter().sum();
            let avg_rows = b.rows_sum as f64 / steps as f64;
            eprintln!(
                "[DSV41-TIMING] phase={} miss={} rows={}..{} avg_rows={:.1} steps={} total={:.2}ms | engram={:.2} mhc={:.2} qkv={:.2} mqa={:.2} out={:.2} rshexp={:.2} moe={:.2} head={:.2}",
                phase.label(),
                if cold_miss { "cold" } else { "zero" },
                b.rows_min,
                b.rows_max,
                avg_rows,
                steps,
                avg(total),
                avg(b.totals[STAGE_ENGRAM]),
                avg(b.totals[STAGE_MHC]),
                avg(b.totals[STAGE_QKV]),
                avg(b.totals[STAGE_MQA]),
                avg(b.totals[STAGE_OUT]),
                avg(b.totals[STAGE_RSHEXP]),
                avg(b.totals[STAGE_MOE]),
                avg(b.totals[STAGE_LM_HEAD]),
            );
            *b = TimingBucket::new();
        }
    }
}

/// Policy for the Layer-20 prefill prompt-skip optimization.
///
/// `prompt_ends[i]` is the exclusive prompt length for
/// `batch.engram_steps[i]`. Missing/negative entries or a length mismatch
/// disable skipping (safe default: run all layers).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefillPromptSkipPolicy {
    /// Master switch; `false` never skips.
    pub enabled: bool,
    /// Emergency escape hatch (mirrors `BARBATOS_DSV41_NO_PROMPT_SKIP=1`).
    pub no_prompt_skip: bool,
    /// Skip only when the rightmost token is strictly more than this many
    /// tokens before the end of its prompt.
    pub tail_tokens: usize,
    /// Exclusive prompt end per session, aligned with
    /// [`ForwardBatch::engram_steps`].
    pub prompt_ends: Vec<i64>,
}

impl Default for PrefillPromptSkipPolicy {
    fn default() -> Self {
        Self {
            enabled: true,
            no_prompt_skip: prompt_skip_disabled_by_env(),
            tail_tokens: PROMPT_SKIP_TAIL_TOKENS,
            prompt_ends: Vec::new(),
        }
    }
}

impl PrefillPromptSkipPolicy {
    /// Enabled policy with the Basalt 0.7.2 default threshold (honouring the
    /// `BARBATOS_DSV41_NO_PROMPT_SKIP` escape hatch).
    pub fn new(prompt_ends: Vec<i64>) -> Self {
        Self {
            prompt_ends,
            ..Self::default()
        }
    }

    /// Enabled policy with an explicit tail threshold.
    pub fn with_tail_tokens(prompt_ends: Vec<i64>, tail_tokens: usize) -> Self {
        Self {
            tail_tokens,
            prompt_ends,
            ..Self::default()
        }
    }

    /// Disabled policy: always runs every layer.
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            no_prompt_skip: true,
            tail_tokens: PROMPT_SKIP_TAIL_TOKENS,
            prompt_ends: Vec::new(),
        }
    }
}

/// Stats reported by [`forward_batch_with_prompt_skip`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptSkipStats {
    /// Total model layers in the geometry (40 for DeepSeek-V4.1-1214).
    pub total_layers: usize,
    /// Number of layers actually executed (exclusive upper bound).
    pub max_layer: usize,
    /// Number of trailing layers skipped (`total_layers - max_layer`).
    pub layers_skipped: usize,
    /// True when at least one layer was skipped.
    pub skipped: bool,
    /// Tail threshold that was evaluated.
    pub tail_tokens: usize,
    /// Whether prompt-skip was active for this batch.
    pub prompt_skip_enabled: bool,
}

/// One flat multi-session batch handed to [`forward_batch`].
#[derive(Clone, Copy, Debug)]
pub struct ForwardBatch<'a> {
    /// `[rows]` slot id per row.
    pub slot_ids: &'a [i32],
    /// `[rows]` absolute position per row.
    pub positions: &'a [i32],
    /// `[rows]` token id per row.
    pub tokens: &'a [i32],
    /// One entry per session, in row order. The concatenation of
    /// `step.tokens` must equal `tokens`, and `step.pos0` must equal the
    /// first row position of that session.
    pub engram_steps: &'a [SessionStep],
    /// Optional `[rows]` Engram keep flags (1 text, 0 image). `None` = all 1.
    pub engram_keep: Option<&'a [f32]>,
    /// Optional strictly-increasing list of flat row indices whose logits are
    /// needed. `None` keeps the legacy behavior (all rows, logits `[row, n_vocab]`).
    /// `Some(rows)` runs the final collapse / `output_norm` / LM-head GEMM only
    /// for these rows, writing compact logits `[k, n_vocab]` for `k in
    /// 0..rows.len()`; `Some(&[])` skips step 4 (final collapse, norm and
    /// `output_head`) entirely. Intermediate prefill chunks therefore pay zero
    /// LM-head cost.
    pub sample_rows: Option<&'a [usize]>,
}

impl<'a> ForwardBatch<'a> {
    /// Validate the flat-batch invariants, including the session-contiguous
    /// row layout the batched Engram prefetcher assumes.
    pub fn validate(&self) -> Result<()> {
        let rows = self.tokens.len();
        if rows == 0 {
            bail!("ForwardBatch: empty token batch");
        }
        if self.slot_ids.len() != rows {
            bail!(
                "ForwardBatch: slot_ids len {} != tokens len {}",
                self.slot_ids.len(),
                rows
            );
        }
        if self.positions.len() != rows {
            bail!(
                "ForwardBatch: positions len {} != tokens len {}",
                self.positions.len(),
                rows
            );
        }
        if let Some(k) = self.engram_keep {
            if k.len() != rows {
                bail!("ForwardBatch: engram_keep len {} != rows {}", k.len(), rows);
            }
        }
        if let Some(sr) = self.sample_rows {
            let mut prev: Option<usize> = None;
            for (k, &r) in sr.iter().enumerate() {
                if r >= rows {
                    bail!(
                        "ForwardBatch: sample_rows[{k}] = {r} out of range for {rows} rows"
                    );
                }
                if let Some(p) = prev {
                    if r <= p {
                        bail!(
                            "ForwardBatch: sample_rows must be strictly increasing (index {k}: {r} <= {p})"
                        );
                    }
                }
                prev = Some(r);
            }
        }
        if self.engram_steps.is_empty() {
            bail!("ForwardBatch: at least one Engram session step is required");
        }
        let mut cursor = 0usize;
        for (si, step) in self.engram_steps.iter().enumerate() {
            if step.tokens.is_empty() {
                bail!("ForwardBatch: session step {si} has no tokens");
            }
            if step.pos0 < 0 {
                bail!("ForwardBatch: session step {si} has negative pos0 {}", step.pos0);
            }
            let n = step.tokens.len();
            if cursor + n > rows {
                bail!(
                    "ForwardBatch: session step {si} overruns rows ({} + {} > {})",
                    cursor,
                    n,
                    rows
                );
            }
            if self.tokens[cursor..cursor + n] != step.tokens[..] {
                bail!("ForwardBatch: session step {si} tokens do not match flat rows");
            }
            if self.positions[cursor] as i64 != step.pos0 {
                bail!(
                    "ForwardBatch: session step {si} pos0 {} != row position {}",
                    step.pos0,
                    self.positions[cursor]
                );
            }
            for j in 0..n {
                let expect_pos = step.pos0 + j as i64;
                if self.positions[cursor + j] as i64 != expect_pos {
                    bail!(
                        "ForwardBatch: row {} position {} != expected {}",
                        cursor + j,
                        self.positions[cursor + j],
                        expect_pos
                    );
                }
                if self.slot_ids[cursor + j] != step.session_id as i32 {
                    bail!(
                        "ForwardBatch: row {} slot {} != session {}",
                        cursor + j,
                        self.slot_ids[cursor + j],
                        step.session_id
                    );
                }
            }
            cursor += n;
        }
        if cursor != rows {
            bail!(
                "ForwardBatch: Engram session steps cover {} rows, batch has {}",
                cursor,
                rows
            );
        }
        Ok(())
    }
}

/// Pure Layer-20 prompt-skip decision for one flat batch.
///
/// Returns [`PROMPT_SKIP_MAX_LAYER`] (21, i.e. layers `0..=20`) only when:
/// - prompt-skip is enabled and not disabled by policy or environment,
/// - the policy supplies one prompt end per session step,
/// - every session step is pure prefill (more than one token; any decode row
///   disables skipping), and
/// - every row's position is strictly more than `tail_tokens` before its
///   session's prompt end.
///
/// Otherwise returns `n_layers`, so mixed decode/prefill batches and prompt
/// tails within the threshold always execute all layers.
pub fn max_layer_for_batch(
    n_layers: usize,
    batch: &ForwardBatch<'_>,
    policy: &PrefillPromptSkipPolicy,
) -> usize {
    if !policy.enabled || policy.no_prompt_skip || prompt_skip_disabled_by_env() {
        return n_layers;
    }
    if batch.engram_steps.is_empty()
        || policy.prompt_ends.len() != batch.engram_steps.len()
    {
        return n_layers;
    }
    let tail = policy.tail_tokens as i64;
    let mut cursor = 0usize;
    for (si, step) in batch.engram_steps.iter().enumerate() {
        // Any decode row (single-token step) makes this a mixed batch.
        if step.tokens.len() <= 1 {
            return n_layers;
        }
        let prompt_end = policy.prompt_ends[si];
        if prompt_end <= 0 {
            return n_layers;
        }
        let n = step.tokens.len();
        if cursor + n > batch.positions.len() {
            return n_layers;
        }
        for j in 0..n {
            let pos = batch.positions[cursor + j] as i64;
            if pos < 0 || pos >= prompt_end {
                return n_layers;
            }
            let tokens_after = prompt_end - 1 - pos;
            if tokens_after <= tail {
                return n_layers;
            }
        }
        cursor += n;
    }
    if cursor != batch.positions.len() {
        return n_layers;
    }
    PROMPT_SKIP_MAX_LAYER.min(n_layers)
}

#[inline]
fn f32p(buf: &DeviceBuf) -> *const f32 {
    buf.as_ptr() as *const f32
}

#[inline]
fn f32m(buf: &mut DeviceBuf) -> *mut f32 {
    buf.as_mut_ptr() as *mut f32
}

#[inline]
fn cvoid(buf: &DeviceBuf) -> *const c_void {
    buf.as_ptr()
}

#[inline]
fn gemm_preq(
    w: &DeviceBuf,
    q8: &DeviceBuf,
    out: *mut f32,
    rows: usize,
    out_dim: usize,
    in_dim: usize,
    stream: &CudaStream,
) -> Result<()> {
    check_rc(
        "barbatos_q8_0_soa_gemm_preq_f32",
        unsafe {
            ffi::barbatos_q8_0_soa_gemm_preq_f32(
                cvoid(w),
                cvoid(q8),
                out,
                rows as i32,
                out_dim as i32,
                in_dim as i32,
                stream.raw(),
            )
        },
    )
}

/// Rung-6 native Blackwell NVFP4 dense GEMM against a 36-byte Q8_1 activation.
#[inline]
fn gemm_nvfp4_preq(
    w: &DeviceBuf,
    gscale: f32,
    q8_36b: &DeviceBuf,
    out: *mut f32,
    rows: usize,
    out_dim: usize,
    in_dim: usize,
    stream: &CudaStream,
) -> Result<()> {
    check_rc(
        "dsv41_nvfp4_gemm_f32",
        unsafe {
            ffi::dsv41_nvfp4_gemm_f32(
                cvoid(w),
                gscale,
                cvoid(q8_36b),
                out,
                rows as i32,
                out_dim as i32,
                in_dim as i32,
                stream.raw(),
            )
        },
    )
}

/// Quantize f32 activations into 36-byte GGML `block_q8_1` rows for the NVFP4 path.
#[inline]
fn quantize_q8_1_36b(
    x: *const f32,
    dst: &mut DeviceBuf,
    rows: usize,
    dim: usize,
    stream: &CudaStream,
) -> Result<()> {
    check_rc(
        "dsv41_quantize_q8_1_36b_f32",
        unsafe {
            ffi::dsv41_quantize_q8_1_36b_f32(
                x,
                dst.as_mut_ptr(),
                rows as i32,
                dim as i32,
                stream.raw(),
            )
        },
    )
}

/// Rotate the last 64 dims of every head of `q` (`[rows, n_head, head_dim]`,
/// adjacent interleaved pairs) by the position-dependent RoPE steps.
pub fn rotate_q_inplace(
    q: &mut [f32],
    rows: usize,
    n_head: usize,
    head_dim: usize,
    steps: &[f32],
    positions: &[i32],
) {
    let rope_dim = DSV41_ROPE_DIMS;
    let nope = head_dim - rope_dim;
    let half = rope_dim / 2;
    debug_assert!(steps.len() >= half);
    debug_assert!(q.len() >= rows * n_head * head_dim);
    for r in 0..rows {
        let pos = positions[r] as f32;
        for h in 0..n_head {
            let base = (r * n_head + h) * head_dim + nope;
            for i in 0..half {
                let theta = pos * steps[i];
                let (s, c) = theta.sin_cos();
                let x0 = q[base + 2 * i];
                let x1 = q[base + 2 * i + 1];
                q[base + 2 * i] = x0 * c - x1 * s;
                q[base + 2 * i + 1] = x0 * s + x1 * c;
            }
        }
    }
}

/// Apply Q-RoPE in-place on device over the last 64 dims of every head of `q_full`.
fn apply_q_rope_gpu(
    scratch: &mut Dsv41Scratch,
    rows: usize,
    n_head: usize,
    head_dim: usize,
    rope_freq_dev: *const f32,
    stream: &CudaStream,
) -> Result<()> {
    check_rc(
        "dsv41_q_rope_inplace_f32",
        unsafe {
            ffi::dsv41_q_rope_inplace_f32(
                f32m(&mut scratch.q_full),
                scratch.positions_dev.as_ptr() as *const i32,
                rope_freq_dev,
                rows as i32,
                n_head as i32,
                head_dim as i32,
                DSV41_ROPE_DIMS as i32,
                stream.raw(),
            )
        },
    )
}

#[inline]
fn mark_stage(prof: &mut Option<&mut StageProfiler<'_>>, stage: usize) {
    if let Some(p) = prof.as_deref_mut() {
        p.mark(stage);
    }
}

/// Kernel-sequence body of one forward call, split into graph-friendly pieces.
///
/// `layer_pre` assumes the current mHC hidden state lives in `streams_a` on
/// entry (true at the start of every layer: both sublayer posts flip the
/// ping-pong twice) and leaves the post-attention state in `streams_b`,
/// `x_norm` / `exp_ids` ready for the routed MoE, and the shared-expert output
/// in `shexp_out`. `layer_post` consumes the routed MoE output (`moe_out`) and
/// flips the state back into `streams_a`. Every piece is a pure sequence of
/// stream-ordered kernel launches with stable device pointers, so each piece
/// can be captured into a CUDA Graph.
struct ForwardCore<'a> {
    tc_iq: bool,
    weights: &'a Dsv41Weights,
    scratch: &'a mut Dsv41Scratch,
    stream_a: &'a CudaStream,
    stream_b: &'a CudaStream,
    rows: usize,
    fp8: bool,
}

impl<'a> ForwardCore<'a> {
    fn embed(&mut self) -> Result<()> {
        let stream_a = self.stream_a;
        let rows = self.rows;
        let geom = &self.weights.geometry;
        let h = geom.n_embd;
        let scratch = &mut *self.scratch;
        check_rc(
            "barbatos_embed_bf16_f32",
            unsafe {
                ffi::barbatos_embed_bf16_f32(
                    self.weights.token_embd.as_ptr() as *const u16,
                    scratch.tokens_dev.as_ptr() as *const i32,
                    f32m(&mut scratch.emb),
                    rows as i32,
                    h as i32,
                    stream_a.raw(),
                )
            },
        )?;
        check_rc(
            "dsv41_hc_expand_f32",
            unsafe {
                ffi::dsv41_hc_expand_f32(
                    f32p(&scratch.emb),
                    f32m(&mut scratch.streams_a),
                    rows as i32,
                    h as i32,
                    stream_a.raw(),
                )
            },
        )
    }

    /// Layer `l` from its Engram gate-add through attention, compressor /
    /// indexer and the shared expert (everything before the routed MoE).
    fn layer_pre(
        &mut self,
        layer: usize,
        entry: &Dsv41LayerSchedule,
        mut prof: Option<&mut StageProfiler<'_>>,
    ) -> Result<()> {
        let stream_a = self.stream_a;
        let rows = self.rows;
        let fp8 = self.fp8;
        let fp8_flag = if fp8 { 1 } else { 0 };
        let geom = &self.weights.geometry;
        let lw = &self.weights.layers[layer];
        let h = geom.n_embd;
        let n_ff = geom.n_ff_exp;
        let n_expert = geom.n_expert;
        let top_k = geom.n_expert_used;
        let q_lora = geom.q_lora_rank;
        let n_head = geom.n_head;
        let head_dim = geom.head_dim;
        let idx_heads = geom.index_n_heads;
        let idx_dim = geom.index_head_dim;
        let idx_topk = geom.index_topk;
        let cand_blocks = geom.candidate_topk_blocks;
        let cand_block_size = geom.candidate_block_size;
        let nvfp4_dense = self.weights.nvfp4_dense;
        let scratch = &mut *self.scratch;

        // 3a. Engram residual gate-add (layers 1 and 14) before attention mix.
        // The raw IQ4_NL rows were pre-uploaded into dedicated per-layer slabs
        // before layer 0, so this is pure device work (graph-capturable).
        if let Some(slot) = entry.engram_slot {
            let expected_rows = rows * DSV41_ENGRAM_COLS;
            let raw_ptr = match slot {
                0 => scratch.engram_rows_raw_l1.as_ptr(),
                1 => scratch.engram_rows_raw_l14.as_ptr(),
                other => bail!("layer {layer}: unsupported engram slot {other}"),
            };
            let rows_f32_ptr = f32m(&mut scratch.engram_rows_f32);
            check_rc(
                "dsv41_engram_rows_to_f32",
                unsafe {
                    ffi::dsv41_engram_rows_to_f32(
                        raw_ptr,
                        super::scratch::DSV41_ENGRAM_ROW_BYTES as i32,
                        20, // DSV41_ENGRAM_TYPE_IQ4_NL
                        expected_rows as i32,
                        rows_f32_ptr,
                        stream_a.raw(),
                    )
                },
            )?;
            let engram_kv_w = lw
                .engram_kv
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("layer {layer}: missing engram_kv weight"))?;
            let engram_gate = lw
                .engram_gate
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("layer {layer}: missing engram_gate weight"))?;
            let kv_out_ptr = f32m(&mut scratch.engram_kv);
            let engram_in_dim = DSV41_ENGRAM_COLS * super::scratch::DSV41_ENGRAM_ROW_VALUES;
            if nvfp4_dense {
                quantize_q8_1_36b(
                    rows_f32_ptr as *const f32,
                    &mut scratch.q8_engram_36b,
                    rows,
                    engram_in_dim,
                    stream_a,
                )?;
                gemm_nvfp4_preq(
                    engram_kv_w,
                    lw.engram_kv_gscale,
                    &scratch.q8_engram_36b,
                    kv_out_ptr,
                    rows,
                    (geom.hc_mult + 1) * h,
                    engram_in_dim,
                    stream_a,
                )?;
            } else {
                check_rc(
                    "barbatos_quantize_q8_1_f32(engram)",
                    unsafe {
                        ffi::barbatos_quantize_q8_1_f32(
                            rows_f32_ptr,
                            scratch.q8_engram.as_mut_ptr(),
                            rows as i32,
                            engram_in_dim as i32,
                            stream_a.raw(),
                        )
                    },
                )?;
                gemm_preq(
                    engram_kv_w,
                    &scratch.q8_engram,
                    kv_out_ptr,
                    rows,
                    (geom.hc_mult + 1) * h,
                    engram_in_dim,
                    stream_a,
                )?;
            }
            let cur_ptr = f32m(&mut scratch.streams_a);
            check_rc(
                "dsv41_engram_gate_add_f32",
                unsafe {
                    ffi::dsv41_engram_gate_add_f32(
                        kv_out_ptr,
                        f32p(engram_gate),
                        f32p(&scratch.engram_keep),
                        cur_ptr,
                        rows as i32,
                        h as i32,
                        geom.rms_eps,
                        stream_a.raw(),
                    )
                },
            )?;
            mark_stage(&mut prof, STAGE_ENGRAM);
        }

        let rope_is_win = entry.rope == Dsv41RopeKind::Window;
        let rope_dev_ptr = if rope_is_win {
            f32p(&scratch.rope_freq_win)
        } else {
            f32p(&scratch.rope_freq_comp)
        };

        // 3a-bis. DSpark target-layer hidden-state tap (layers 37/38/39).
        // The drafter consumes the mean over the four mHC residual streams at
        // the input of each target layer, matching Basalt `dspark_hc_mean`.
        if scratch.dspark_tap_active {
            if let Some(dslot) = geom.dspark_target_slot(layer) {
                if dslot < 3 {
                    if dspark_v2_enabled() {
                        // Rung-9 V2: one fused kernel writes directly into
                        // `tap_buf[row*3*h + slot*h]` (single graph-capturable
                        // launch per target layer).
                        let out_stride = (3 * h) as i32;
                        check_rc(
                            "barbatos_dspark_tap_hc_mean_f32",
                            unsafe {
                                ffi::barbatos_dspark_tap_hc_mean_f32(
                                    f32p(&scratch.streams_a),
                                    rows as i32,
                                    h as i32,
                                    f32m(&mut scratch.dspark_tap_buf),
                                    out_stride,
                                    dslot as i32,
                                    stream_a.raw(),
                                )
                            },
                        )?;
                    } else {
                    check_rc(
                        "dsv41_hc_pre_f32(dspark_tap)",
                        unsafe {
                            ffi::dsv41_hc_pre_f32(
                                f32m(&mut scratch.streams_a),
                                f32p(&scratch.dspark_tap_coef),
                                DSV41_HC_COEF as i32,
                                f32m(&mut scratch.x_vec),
                                rows as i32,
                                h as i32,
                                stream_a.raw(),
                            )
                        },
                    )?;
                    let row_bytes = h * 4;
                    let tap_base = scratch.dspark_tap_buf.as_mut_ptr() as *mut u8;
                    let src_base = scratch.x_vec.as_ptr() as *const u8;
                    for r in 0..rows {
                        let dst_off = (r * 3 + dslot) * row_bytes;
                        let src_off = r * row_bytes;
                        check_rc(
                            "barbatos_cuda_memcpy_d2d_async(dspark_tap)",
                            unsafe {
                                ffi::barbatos_cuda_memcpy_d2d_async(
                                    tap_base.add(dst_off) as *mut c_void,
                                    src_base.add(src_off) as *const c_void,
                                    row_bytes,
                                    stream_a.raw(),
                                )
                            },
                        )?;
                    }
                    }
                }
            }
        }

        // 3b. Attention sublayer: Sinkhorn-20 mHC mixes + collapse.
        let cur_ptr = f32m(&mut scratch.streams_a);
        let other_ptr = f32m(&mut scratch.streams_b);
        check_rc(
            "dsv41_hc_mixes_f32(attn)",
            unsafe {
                ffi::dsv41_hc_mixes_f32(
                    cur_ptr,
                    f32p(&lw.hc_attn_fn),
                    f32p(&lw.hc_attn_scale),
                    f32p(&lw.hc_attn_base),
                    f32m(&mut scratch.hc_ws),
                    f32m(&mut scratch.hc_coef_attn),
                    rows as i32,
                    h as i32,
                    geom.rms_eps,
                    DSV41_HC_EPS,
                    geom.hc_sinkhorn_iters as i32,
                    stream_a.raw(),
                )
            },
        )?;
        // DeepSeek-V4.1 single-pass mHC collapse rule (Basalt session.cpp:1371-1377,
        // hc_parity.cpp:251-263):
        // - Layer 0 attention collapses stream 0 directly (`scratch.emb`, since
        //   `hc_expand` copied `emb` into all 4 streams and layer 0 has no Engram).
        // - Layer `l > 0` attention collapses with the PREVIOUS layer's FFN `pre`
        //   (`scratch.hc_coef_ffn`, still intact until the FFN mix below).
        let attn_x_ptr = if layer == 0 {
            f32p(&scratch.emb)
        } else {
            check_rc(
                "dsv41_hc_pre_f32(attn)",
                unsafe {
                    ffi::dsv41_hc_pre_f32(
                        cur_ptr,
                        f32p(&scratch.hc_coef_ffn),
                        DSV41_HC_COEF as i32,
                        f32m(&mut scratch.x_vec),
                        rows as i32,
                        h as i32,
                        stream_a.raw(),
                    )
                },
            )?;
            f32p(&scratch.x_vec)
        };
        mark_stage(&mut prof, STAGE_MHC);
        check_rc(
            "barbatos_rmsnorm_f32(attn)",
            unsafe {
                ffi::barbatos_rmsnorm_f32(
                    attn_x_ptr,
                    f32p(&lw.attn_norm),
                    f32m(&mut scratch.x_norm),
                    rows as i32,
                    h as i32,
                    geom.rms_eps,
                    stream_a.raw(),
                )
            },
        )?;
        check_rc(
            "barbatos_quantize_q8_1_f32(attn)",
            unsafe {
                ffi::barbatos_quantize_q8_1_f32(
                    f32p(&scratch.x_norm),
                    scratch.q8_h.as_mut_ptr(),
                    rows as i32,
                    h as i32,
                    stream_a.raw(),
                )
            },
        )?;
        check_rc(
            "barbatos_q8_0_soa_gemm_preq_f32(q_a)",
            unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    cvoid(&lw.attn_q_a),
                    cvoid(&scratch.q8_h),
                    f32m(&mut scratch.q_latent),
                    rows as i32,
                    q_lora as i32,
                    h as i32,
                    stream_a.raw(),
                )
            },
        )?;
        check_rc(
            "barbatos_rmsnorm_f32(q_a_norm)",
            unsafe {
                ffi::barbatos_rmsnorm_f32(
                    f32p(&scratch.q_latent),
                    f32p(&lw.attn_q_a_norm),
                    f32m(&mut scratch.q_a_normed),
                    rows as i32,
                    q_lora as i32,
                    geom.rms_eps,
                    stream_a.raw(),
                )
            },
        )?;
        check_rc(
            "barbatos_quantize_q8_1_f32(q_a_norm)",
            unsafe {
                ffi::barbatos_quantize_q8_1_f32(
                    f32p(&scratch.q_a_normed),
                    scratch.q8_qlora.as_mut_ptr(),
                    rows as i32,
                    q_lora as i32,
                    stream_a.raw(),
                )
            },
        )?;
        if nvfp4_dense {
            quantize_q8_1_36b(
                f32p(&scratch.q_a_normed),
                &mut scratch.q8_qlora_36b,
                rows,
                q_lora,
                stream_a,
            )?;
            gemm_nvfp4_preq(
                &lw.attn_q_b,
                lw.attn_q_b_gscale,
                &scratch.q8_qlora_36b,
                f32m(&mut scratch.q_full),
                rows,
                n_head * head_dim,
                q_lora,
                stream_a,
            )?;
        } else {
            gemm_preq(
                &lw.attn_q_b,
                &scratch.q8_qlora,
                f32m(&mut scratch.q_full),
                rows,
                n_head * head_dim,
                q_lora,
                stream_a,
            )?;
        }
        // Q-RoPE over the last 64 dims of each of the 64 heads (in-place on GPU).
        apply_q_rope_gpu(scratch, rows, n_head, head_dim, rope_dev_ptr, stream_a)?;

        // KV latent + SWA-128 ring write.
        check_rc(
            "barbatos_q8_0_soa_gemm_preq_f32(attn_kv)",
            unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    cvoid(&lw.attn_kv),
                    cvoid(&scratch.q8_h),
                    f32m(&mut scratch.kv_raw),
                    rows as i32,
                    head_dim as i32,
                    h as i32,
                    stream_a.raw(),
                )
            },
        )?;
        check_rc(
            "dsv41_kv_window_write_f32",
            unsafe {
                ffi::dsv41_kv_window_write_f32(
                    f32p(&scratch.kv_raw),
                    f32p(&lw.kv_norm),
                    scratch.slot_ids_dev.as_ptr() as *const i32,
                    scratch.positions_dev.as_ptr() as *const i32,
                    self.weights.kv_pool.slot_swa_ptrs(layer),
                    rows as i32,
                    geom.rms_eps,
                    rope_dev_ptr,
                    std::ptr::null_mut(),
                    fp8_flag,
                    stream_a.raw(),
                )
            },
        )?;

        // 3c. Compressor + index key write on the 4 cache-owning layers.
        if entry.owns_cache {
            let ratio = entry.compress_ratio as i32;
            let kv_idx = kv_source_index(geom, layer)
                .ok_or_else(|| anyhow::anyhow!("layer {layer}: no kv source index"))?;
            let comp_kv = lw
                .attn_compressor_kv
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("layer {layer}: missing attn_compressor_kv"))?;
            let comp_norm = lw
                .attn_compressor_norm
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("layer {layer}: missing attn_compressor_norm"))?;
            check_rc(
                "barbatos_q8_0_soa_gemm_preq_f32(compressor_kv)",
                unsafe {
                    ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        cvoid(comp_kv),
                        cvoid(&scratch.q8_h),
                        f32m(&mut scratch.ckv),
                        rows as i32,
                        head_dim as i32,
                        h as i32,
                        stream_a.raw(),
                    )
                },
            )?;
            let csc_ptr: *const f32 = if ratio == 2 {
                let comp_gate = lw
                    .attn_compressor_gate
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("layer {layer}: missing attn_compressor_gate"))?;
                check_rc(
                    "barbatos_q8_0_soa_gemm_preq_f32(compressor_gate)",
                    unsafe {
                        ffi::barbatos_q8_0_soa_gemm_preq_f32(
                            cvoid(comp_gate),
                            cvoid(&scratch.q8_h),
                            f32m(&mut scratch.csc),
                            rows as i32,
                            head_dim as i32,
                            h as i32,
                            stream_a.raw(),
                        )
                    },
                )?;
                f32p(&scratch.csc)
            } else {
                std::ptr::null()
            };
            let comp_base = scratch.comp_ws.as_mut_ptr() as *mut u8;
            let comp_pre = comp_base as *mut f32;
            let row_of = unsafe { comp_base.add(scratch.comp_row_of_offset()) as *mut i32 };
            check_rc(
                "dsv41_compress_kv_write_f32",
                unsafe {
                    ffi::dsv41_compress_kv_write_f32(
                        f32p(&scratch.ckv),
                        csc_ptr,
                        f32p(comp_norm),
                        scratch.slot_ids_dev.as_ptr() as *const i32,
                        scratch.positions_dev.as_ptr() as *const i32,
                        self.weights.kv_pool.slot_kv_ptrs(kv_idx),
                        self.weights.kv_pool.slot_state_kv_ptrs(kv_idx),
                        self.weights.kv_pool.slot_state_score_ptrs(kv_idx),
                        comp_pre,
                        row_of,
                        rows as i32,
                        self.weights.kv_pool.max_slots as i32,
                        ratio,
                        geom.rms_eps,
                        rope_dev_ptr,
                        fp8_flag,
                        stream_a.raw(),
                    )
                },
            )?;
            let idx_k = lw
                .indexer_attn_k
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("layer {layer}: missing indexer_attn_k"))?;
            let idx_k_norm = lw
                .indexer_k_norm
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("layer {layer}: missing indexer_k_norm"))?;
            check_rc(
                "dsv41_index_key_write_f32",
                unsafe {
                    ffi::dsv41_index_key_write_f32(
                        comp_pre,
                        row_of,
                        scratch.slot_ids_dev.as_ptr() as *const i32,
                        scratch.positions_dev.as_ptr() as *const i32,
                        self.weights.kv_pool.slot_ik_ptrs(kv_idx),
                        idx_k.as_ptr(),
                        1, // BF16 [128, 512]
                        f32p(idx_k_norm),
                        rows as i32,
                        ratio,
                        geom.rms_eps,
                        rope_dev_ptr,
                        fp8_flag,
                        stream_a.raw(),
                    )
                },
            )?;
        }

        // 3d. Lightning indexer (8 passes: layers 2, 8, 14, 20, 24, 28, 32, 36).
        mark_stage(&mut prof, STAGE_QKV);
        if entry.index_mode != IndexMode::None {
            let idx_q_b = lw
                .indexer_attn_q_b
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("layer {layer}: missing indexer_attn_q_b"))?;
            let idx_proj = lw
                .indexer_proj
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("layer {layer}: missing indexer_proj"))?;
            let kv_idx = kv_source_index(geom, layer)
                .ok_or_else(|| anyhow::anyhow!("layer {layer}: no indexer kv source"))?;
            check_rc(
                "barbatos_q8_0_soa_gemm_preq_f32(indexer_q_b)",
                unsafe {
                    ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        cvoid(idx_q_b),
                        cvoid(&scratch.q8_qlora),
                        f32m(&mut scratch.idx_q),
                        rows as i32,
                        (idx_heads * idx_dim) as i32,
                        q_lora as i32,
                        stream_a.raw(),
                    )
                },
            )?;
            check_rc(
                "barbatos_q8_0_soa_gemm_preq_f32(indexer_proj)",
                unsafe {
                    ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        cvoid(idx_proj),
                        cvoid(&scratch.q8_h),
                        f32m(&mut scratch.idx_iw),
                        rows as i32,
                        idx_heads as i32,
                        h as i32,
                        stream_a.raw(),
                    )
                },
            )?;
            check_rc(
                "dsv41_idx_rope_round_f32",
                unsafe {
                    ffi::dsv41_idx_rope_round_f32(
                        f32m(&mut scratch.idx_q),
                        scratch.positions_dev.as_ptr() as *const i32,
                        rows as i32,
                        f32p(&scratch.rope_freq_comp),
                        fp8_flag,
                        stream_a.raw(),
                    )
                },
            )?;
            let ratio = entry.compress_ratio as i32;
            let score_cap = scratch.score_cap as i32;
            let n_blk = scratch.n_blk as i32;
            let block_size = cand_block_size as i32;
            let w_scale = 1.0f32 / ((idx_heads * idx_dim) as f32).sqrt();

            let blk_ok_ptr: *const u8 = if entry.index_mode == IndexMode::Level2 {
                check_rc(
                    "dsv41_idx_mark_blocks_f32",
                    unsafe {
                        ffi::dsv41_idx_mark_blocks_f32(
                            scratch.idx_cand.as_ptr() as *const i32,
                            scratch.idx_cand_n.as_ptr() as *const i32,
                            rows as i32,
                            n_blk,
                            scratch.positions_dev.as_ptr() as *const i32,
                            score_cap,
                            ratio,
                            block_size,
                            scratch.idx_blk_ok.as_mut_ptr() as *mut u8,
                            stream_a.raw(),
                        )
                    },
                )?;
                scratch.idx_blk_ok.as_ptr() as *const u8
            } else {
                std::ptr::null()
            };
            check_rc(
                "dsv41_idx_score_f32",
                unsafe {
                    ffi::dsv41_idx_score_f32(
                        f32p(&scratch.idx_q),
                        f32p(&scratch.idx_iw),
                        scratch.positions_dev.as_ptr() as *const i32,
                        scratch.slot_ids_dev.as_ptr() as *const i32,
                        self.weights.kv_pool.slot_ik_ptrs(kv_idx),
                        rows as i32,
                        score_cap,
                        ratio,
                        block_size,
                        blk_ok_ptr,
                        if blk_ok_ptr.is_null() { 0 } else { n_blk },
                        w_scale,
                        f32m(&mut scratch.idx_scores),
                        fp8_flag,
                        stream_a.raw(),
                    )
                },
            )?;
            // Top-512 compressed rows for every indexer mode.
            check_rc(
                "dsv41_idx_topk_f32(rows)",
                unsafe {
                    ffi::dsv41_idx_topk_f32(
                        f32p(&scratch.idx_scores),
                        score_cap,
                        idx_topk as i32,
                        scratch.idx_sel.as_mut_ptr() as *mut i32,
                        idx_topk as i32,
                        scratch.idx_sel_n.as_mut_ptr() as *mut i32,
                        scratch.positions_dev.as_ptr() as *const i32,
                        rows as i32,
                        ratio,
                        0,
                        stream_a.raw(),
                    )
                },
            )?;
            if entry.index_mode == IndexMode::Level1 {
                // Candidate blocks of 8 rows, newest block pinned by the kernel.
                check_rc(
                    "dsv41_idx_block_max_f32",
                    unsafe {
                        ffi::dsv41_idx_block_max_f32(
                            f32p(&scratch.idx_scores),
                            scratch.positions_dev.as_ptr() as *const i32,
                            rows as i32,
                            score_cap,
                            ratio,
                            block_size,
                            f32m(&mut scratch.idx_bscore),
                            stream_a.raw(),
                        )
                    },
                )?;
                let k_blocks = cand_blocks.min(DSV41_CAND_BLOCKS);
                check_rc(
                    "dsv41_idx_topk_f32(blocks)",
                    unsafe {
                        ffi::dsv41_idx_topk_f32(
                            f32p(&scratch.idx_bscore),
                            n_blk,
                            k_blocks as i32,
                            scratch.idx_cand.as_mut_ptr() as *mut i32,
                            DSV41_CAND_BLOCKS as i32,
                            scratch.idx_cand_n.as_mut_ptr() as *mut i32,
                            scratch.positions_dev.as_ptr() as *const i32,
                            rows as i32,
                            ratio,
                            block_size,
                            stream_a.raw(),
                        )
                    },
                )?;
            }
        }

        // 3e. Sparse MQA over the SWA-128 ring + selected compressed rows.
        let (n_sel, sel_ptr) = if entry.uses_compressed_kv {
            (
                idx_topk as i32,
                scratch.idx_sel.as_ptr() as *const i32,
            )
        } else {
            (0, std::ptr::null())
        };
        let mqa_ratio = if entry.uses_compressed_kv {
            entry.compress_ratio as i32
        } else {
            1
        };
        let kv_idx = kv_source_index(geom, layer).unwrap_or(0);
        let kv_ptrs = self.weights.kv_pool.slot_kv_ptrs(kv_idx);
        let attn_scale = 1.0f32 / (head_dim as f32).sqrt();
        check_rc(
            "dsv41_sparse_mqa_f32",
            unsafe {
                ffi::dsv41_sparse_mqa_f32(
                    f32p(&scratch.q_full),
                    self.weights.kv_pool.slot_swa_ptrs(layer),
                    kv_ptrs,
                    scratch.slot_ids_dev.as_ptr() as *const i32,
                    scratch.positions_dev.as_ptr() as *const i32,
                    sel_ptr,
                    std::ptr::null(),
                    rows as i32,
                    n_sel,
                    mqa_ratio,
                    f32p(&lw.attn_sinks),
                    attn_scale,
                    rope_dev_ptr,
                    1.0, // rope_mscale
                    f32m(&mut scratch.attn_out),
                    f32m(&mut scratch.sparse_mqa_ws),
                    if fp8 { 0 } else { 1 },
                    stream_a.raw(),
                )
            },
        )?;

        // 3f. Grouped (o_groups = 8) low-rank output projection (Rung-2B Q8_0 SoA / Rung-6 NVFP4).
        mark_stage(&mut prof, STAGE_MQA);
        if nvfp4_dense {
            check_rc(
                "dsv41_nvfp4_attn_out_grouped_a_f32",
                unsafe {
                    ffi::dsv41_nvfp4_attn_out_grouped_a_f32(
                        f32p(&scratch.attn_out),
                        cvoid(&lw.attn_output_a),
                        lw.attn_output_a_gscale,
                        f32m(&mut scratch.attn_oa),
                        rows as i32,
                        stream_a.raw(),
                    )
                },
            )?;
        } else {
            check_rc(
                "dsv41_attn_out_grouped_a_q8_0_soa_f32",
                unsafe {
                    ffi::dsv41_attn_out_grouped_a_q8_0_soa_f32(
                        f32p(&scratch.attn_out),
                        cvoid(&lw.attn_output_a),
                        f32m(&mut scratch.attn_oa),
                        rows as i32,
                        stream_a.raw(),
                    )
                },
            )?;
        }
        if nvfp4_dense {
            quantize_q8_1_36b(
                f32p(&scratch.attn_oa),
                &mut scratch.q8_oa_36b,
                rows,
                scratch.o_width,
                stream_a,
            )?;
            gemm_nvfp4_preq(
                &lw.attn_output_b,
                lw.attn_output_b_gscale,
                &scratch.q8_oa_36b,
                f32m(&mut scratch.attn_proj),
                rows,
                h,
                scratch.o_width,
                stream_a,
            )?;
        } else {
            check_rc(
                "barbatos_quantize_q8_1_f32(attn_oa)",
                unsafe {
                    ffi::barbatos_quantize_q8_1_f32(
                        f32p(&scratch.attn_oa),
                        scratch.q8_oa.as_mut_ptr(),
                        rows as i32,
                        scratch.o_width as i32,
                        stream_a.raw(),
                    )
                },
            )?;
            gemm_preq(
                &lw.attn_output_b,
                &scratch.q8_oa,
                f32m(&mut scratch.attn_proj),
                rows,
                h,
                scratch.o_width,
                stream_a,
            )?;
        }

        // 3g. mHC post for attention, ping-pong to the other stream buffer.
        check_rc(
            "dsv41_hc_post_f32(attn)",
            unsafe {
                ffi::dsv41_hc_post_f32(
                    f32p(&scratch.attn_proj),
                    cur_ptr,
                    f32p(&scratch.hc_coef_attn),
                    DSV41_HC_COEF as i32,
                    other_ptr,
                    rows as i32,
                    h as i32,
                    stream_a.raw(),
                )
            },
        )?;
        mark_stage(&mut prof, STAGE_OUT);

        // 3h. FFN sublayer: Sinkhorn-20 mHC mixes + collapse + RMSNorm.
        let cur_ptr = f32m(&mut scratch.streams_b);
        check_rc(
            "dsv41_hc_mixes_f32(ffn)",
            unsafe {
                ffi::dsv41_hc_mixes_f32(
                    cur_ptr,
                    f32p(&lw.hc_ffn_fn),
                    f32p(&lw.hc_ffn_scale),
                    f32p(&lw.hc_ffn_base),
                    f32m(&mut scratch.hc_ws),
                    f32m(&mut scratch.hc_coef_ffn),
                    rows as i32,
                    h as i32,
                    geom.rms_eps,
                    DSV41_HC_EPS,
                    geom.hc_sinkhorn_iters as i32,
                    stream_a.raw(),
                )
            },
        )?;
        // DeepSeek-V4.1 FFN collapses with THIS layer's attention `pre`
        // (`scratch.hc_coef_attn`, Basalt session.cpp:1398 / prefill.cpp:626).
        check_rc(
            "dsv41_hc_pre_f32(ffn)",
            unsafe {
                ffi::dsv41_hc_pre_f32(
                    cur_ptr,
                    f32p(&scratch.hc_coef_attn),
                    DSV41_HC_COEF as i32,
                    f32m(&mut scratch.x_vec),
                    rows as i32,
                    h as i32,
                    stream_a.raw(),
                )
            },
        )?;
        mark_stage(&mut prof, STAGE_MHC);
        check_rc(
            "barbatos_rmsnorm_f32(ffn)",
            unsafe {
                ffi::barbatos_rmsnorm_f32(
                    f32p(&scratch.x_vec),
                    f32p(&lw.ffn_norm),
                    f32m(&mut scratch.x_norm),
                    rows as i32,
                    h as i32,
                    geom.rms_eps,
                    stream_a.raw(),
                )
            },
        )?;
        if nvfp4_dense {
            quantize_q8_1_36b(
                f32p(&scratch.x_norm),
                &mut scratch.q8_h_36b,
                rows,
                h,
                stream_a,
            )?;
        } else {
            check_rc(
                "barbatos_quantize_q8_1_f32(ffn)",
                unsafe {
                    ffi::barbatos_quantize_q8_1_f32(
                        f32p(&scratch.x_norm),
                        scratch.q8_h.as_mut_ptr(),
                        rows as i32,
                        h as i32,
                        stream_a.raw(),
                    )
                },
            )?;
        }

        // 3i. Router: exact F32 gate GEMM + sqrt-softplus top-6 with noaux_tc bias.
        check_rc(
            "dsv41_gemm_f32_f32(router)",
            unsafe {
                ffi::dsv41_gemm_f32_f32(
                    f32p(&lw.ffn_gate_inp),
                    f32p(&scratch.x_norm),
                    f32m(&mut scratch.router_logits),
                    rows as i32,
                    n_expert as i32,
                    h as i32,
                    stream_a.raw(),
                )
            },
        )?;
        check_rc(
            "dsv41_moe_route_sqrtsoftplus",
            unsafe {
                ffi::dsv41_moe_route_sqrtsoftplus(
                    f32p(&scratch.router_logits),
                    f32p(&lw.exp_probs_b),
                    scratch.exp_ids.as_mut_ptr() as *mut i32,
                    f32m(&mut scratch.exp_weights),
                    rows as i32,
                    n_expert as i32,
                    top_k as i32,
                    geom.routed_scaling_factor,
                    stream_a.raw(),
                )
            },
        )?;
        // Log route ids for online TierManager hit tracking (one D2D per layer).
        // Stride is compact (`rows * top_k`) so the written prefix is contiguous
        // for the `layers_run * rows * top_k` readback. Fixed for a captured
        // `rows` width; D2D copies are graph-capturable.
        let log_off = layer * rows * top_k * 4;
        let log_dst = unsafe { (scratch.route_ids_log.as_mut_ptr() as *mut u8).add(log_off) };
        check_rc(
            "barbatos_cuda_memcpy_d2d_async(route_ids)",
            unsafe {
                ffi::barbatos_cuda_memcpy_d2d_async(
                    log_dst as *mut c_void,
                    scratch.exp_ids.as_ptr(),
                    rows * top_k * 4,
                    stream_a.raw(),
                )
            },
        )?;

        // 3j. Shared expert (fused Gate+Up+ClampedSwiGLU + down; Q8_0 SoA or NVFP4).
        if nvfp4_dense {
            check_rc(
                "dsv41_nvfp4_swiglu_f32(shexp)",
                unsafe {
                    ffi::dsv41_nvfp4_swiglu_f32(
                        cvoid(&lw.ffn_gate_shexp),
                        lw.ffn_gate_shexp_gscale,
                        cvoid(&lw.ffn_up_shexp),
                        lw.ffn_up_shexp_gscale,
                        cvoid(&scratch.q8_h_36b),
                        f32m(&mut scratch.shexp_h),
                        rows as i32,
                        n_ff as i32,
                        h as i32,
                        geom.swiglu_limit,
                        stream_a.raw(),
                    )
                },
            )?;
        } else {
            check_rc(
                "barbatos_q8_0_soa_swiglu_preq_f32(shexp)",
                unsafe {
                    ffi::barbatos_q8_0_soa_swiglu_preq_f32(
                        cvoid(&lw.ffn_gate_shexp),
                        cvoid(&lw.ffn_up_shexp),
                        cvoid(&scratch.q8_h),
                        f32m(&mut scratch.shexp_h),
                        rows as i32,
                        n_ff as i32,
                        h as i32,
                        stream_a.raw(),
                    )
                },
            )?;
        }
        if nvfp4_dense {
            quantize_q8_1_36b(
                f32p(&scratch.shexp_h),
                &mut scratch.q8_ffn_36b,
                rows,
                n_ff,
                stream_a,
            )?;
            gemm_nvfp4_preq(
                &lw.ffn_down_shexp,
                lw.ffn_down_shexp_gscale,
                &scratch.q8_ffn_36b,
                f32m(&mut scratch.shexp_out),
                rows,
                h,
                n_ff,
                stream_a,
            )?;
        } else {
            check_rc(
                "barbatos_quantize_q8_1_f32(shexp_h)",
                unsafe {
                    ffi::barbatos_quantize_q8_1_f32(
                        f32p(&scratch.shexp_h),
                        scratch.q8_ffn.as_mut_ptr(),
                        rows as i32,
                        n_ff as i32,
                        stream_a.raw(),
                    )
                },
            )?;
            gemm_preq(
                &lw.ffn_down_shexp,
                &scratch.q8_ffn,
                f32m(&mut scratch.shexp_out),
                rows,
                h,
                n_ff,
                stream_a,
            )?;
        }
        mark_stage(&mut prof, STAGE_RSHEXP);
        Ok(())
    }

    /// Routed MoE for layer `layer`: zero-sync grouped UVA (default,
    /// graph-capturable) or the Copy-Engine tiered path (`staged` mode, run
    /// eagerly between per-layer graphs).
    fn layer_moe(&mut self, layer: usize) -> Result<()> {
        let stream_a = self.stream_a;
        let stream_b = self.stream_b;
        let rows = self.rows;
        let geom = &self.weights.geometry;
        let lw = &self.weights.layers[layer];
        let h = geom.n_embd;
        let n_ff = geom.n_ff_exp;
        let top_k = geom.n_expert_used;
        let scratch = &mut *self.scratch;
        if self.weights.config.zero_copy_grouped {
            check_rc(
                "dsv41_moe_forward_grouped",
                unsafe {
                    ffi::dsv41_moe_forward_grouped(
                        scratch.grouped_ws.raw(),
                        f32p(&scratch.x_norm),
                        lw.descs_dev.as_ptr() as *const ffi::Dsv41ExpertDesc,
                        scratch.exp_ids.as_ptr() as *const i32,
                        f32p(&scratch.exp_weights),
                        f32m(&mut scratch.moe_h),
                        scratch.moe_xq.as_mut_ptr(),
                        scratch.moe_hq.as_mut_ptr(),
                        f32m(&mut scratch.moe_out),
                        rows as i32,
                        top_k as i32,
                        h as i32,
                        n_ff as i32,
                        geom.swiglu_limit,
                        stream_a.raw(),
                        i32::from(self.tc_iq),
                    )
                },
            )?;
        } else {
            check_rc(
                "dsv41_moe_forward_tiered",
                unsafe {
                    ffi::dsv41_moe_forward_tiered(
                        lw.staging_ctx,
                        f32p(&scratch.x_norm),
                        lw.descs_dev.as_ptr() as *const ffi::Dsv41ExpertDesc,
                        scratch.exp_ids.as_ptr() as *const i32,
                        f32p(&scratch.exp_weights),
                        f32m(&mut scratch.moe_h),
                        scratch.moe_xq.as_mut_ptr(),
                        scratch.moe_hq.as_mut_ptr(),
                        f32m(&mut scratch.moe_out),
                        rows as i32,
                        top_k as i32,
                        h as i32,
                        n_ff as i32,
                        geom.swiglu_limit,
                        stream_a.raw(),
                        stream_b.raw(),
                    )
                },
            )?;
        }
        Ok(())
    }

    /// `vec_add(moe_out, shexp_out)` + mHC post for FFN (ping-pong back into
    /// `streams_a`).
    fn layer_post(&mut self, mut prof: Option<&mut StageProfiler<'_>>) -> Result<()> {
        let stream_a = self.stream_a;
        let rows = self.rows;
        let geom = &self.weights.geometry;
        let h = geom.n_embd;
        let scratch = &mut *self.scratch;
        check_rc(
            "barbatos_cuda_vec_add_f32(moe+shexp)",
            unsafe {
                ffi::barbatos_cuda_vec_add_f32(
                    f32p(&scratch.moe_out),
                    f32p(&scratch.shexp_out),
                    f32m(&mut scratch.branch_out),
                    (rows * h) as i32,
                    stream_a.raw(),
                )
            },
        )?;
        let cur_ptr = f32m(&mut scratch.streams_b);
        let other_ptr = f32m(&mut scratch.streams_a);
        check_rc(
            "dsv41_hc_post_f32(ffn)",
            unsafe {
                ffi::dsv41_hc_post_f32(
                    f32p(&scratch.branch_out),
                    cur_ptr,
                    f32p(&scratch.hc_coef_ffn),
                    DSV41_HC_COEF as i32,
                    other_ptr,
                    rows as i32,
                    h as i32,
                    stream_a.raw(),
                )
            },
        )?;
        mark_stage(&mut prof, STAGE_MOE);
        Ok(())
    }

    /// Final collapse (last FFN pre) + output norm + LM head.
    fn head(
        &mut self,
        sample_rows: Option<&[usize]>,
        mut prof: Option<&mut StageProfiler<'_>>,
    ) -> Result<()> {
        let stream_a = self.stream_a;
        let rows = self.rows;
        let geom = &self.weights.geometry;
        let h = geom.n_embd;
        let n_vocab = geom.n_vocab;
        let scratch = &mut *self.scratch;
        let n_sample = sample_rows.map_or(rows, |s| s.len());
        if n_sample > 0 {
            let cur_ptr = f32m(&mut scratch.streams_a);
            check_rc(
                "dsv41_hc_pre_f32(final)",
                unsafe {
                    ffi::dsv41_hc_pre_f32(
                        cur_ptr,
                        f32p(&scratch.hc_coef_ffn),
                        DSV41_HC_COEF as i32,
                        f32m(&mut scratch.x_vec),
                        rows as i32,
                        h as i32,
                        stream_a.raw(),
                    )
                },
            )?;
            check_rc(
                "barbatos_rmsnorm_f32(output)",
                unsafe {
                    ffi::barbatos_rmsnorm_f32(
                        f32p(&scratch.x_vec),
                        f32p(&self.weights.output_norm),
                        f32m(&mut scratch.x_norm),
                        rows as i32,
                        h as i32,
                        geom.rms_eps,
                        stream_a.raw(),
                    )
                },
            )?;
            let gather_needed = match sample_rows {
                None => false,
                Some(list) => {
                    !(list.len() == rows && list.iter().enumerate().all(|(k, &r)| k == r))
                }
            };
            if gather_needed {
                let list = sample_rows.unwrap_or(&[]);
                let row_bytes = h * 4;
                let xnorm_mut = scratch.x_norm.as_mut_ptr();
                let xnorm_src = xnorm_mut as *const u8;
                for (k, &r) in list.iter().enumerate() {
                    if r == k {
                        continue;
                    }
                    check_rc(
                        "barbatos_cuda_memcpy_d2d_async(sample_gather)",
                        unsafe {
                            ffi::barbatos_cuda_memcpy_d2d_async(
                                (xnorm_mut as *mut u8).add(k * row_bytes) as *mut c_void,
                                xnorm_src.add(r * row_bytes) as *const c_void,
                                row_bytes,
                                stream_a.raw(),
                            )
                        },
                    )?;
                }
            }
            if self.weights.output_head_nvfp4 {
                quantize_q8_1_36b(
                    f32p(&scratch.x_norm),
                    &mut scratch.q8_h_36b,
                    n_sample,
                    h,
                    stream_a,
                )?;
                gemm_nvfp4_preq(
                    &self.weights.output_head,
                    self.weights.output_head_gscale,
                    &scratch.q8_h_36b,
                    f32m(&mut scratch.logits),
                    n_sample,
                    n_vocab,
                    h,
                    stream_a,
                )?;
            } else {
                check_rc(
                    "barbatos_quantize_q8_1_f32(output)",
                    unsafe {
                        ffi::barbatos_quantize_q8_1_f32(
                            f32p(&scratch.x_norm),
                            scratch.q8_h.as_mut_ptr(),
                            n_sample as i32,
                            h as i32,
                            stream_a.raw(),
                        )
                    },
                )?;
                gemm_preq(
                    &self.weights.output_head,
                    &scratch.q8_h,
                    f32m(&mut scratch.logits),
                    n_sample,
                    n_vocab,
                    h,
                    stream_a,
                )?;
            }
        }
        mark_stage(&mut prof, STAGE_LM_HEAD);
        Ok(())
    }
}

/// Capture `body` into a `CudaGraphExec` on `stream`. The caller must have
/// drained `stream` first. If `body` fails, the guard ends capture and destroys
/// the partial graph, leaving the stream clean.
fn capture_graph_once<F>(stream: &CudaStream, body: F) -> Result<CudaGraphExec>
where
    F: FnOnce() -> Result<()>,
{
    let guard = StreamCaptureGuard::begin(stream)?;
    body()?;
    guard.finish().map_err(Into::into)
}

fn report_graph_fallback(cache: &mut Dsv41GraphCache<Dsv41GraphEntry>, err: &anyhow::Error) {
    let first = cache.disable_after_failure();
    if first {
        tracing::warn!(
            error = %err,
            "DSV41 CUDA graph capture failed; falling back to eager launch"
        );
    }
}

/// Monolithic grouped-MoE decode graph: embedding + all 40 layers + LM head in
/// one `CudaGraphExec` (~720 kernel launches -> one `cudaGraphLaunch`).
fn run_monolithic_graph(
    core: &mut ForwardCore<'_>,
    cache: &mut Dsv41GraphCache<Dsv41GraphEntry>,
    key: Dsv41GraphKey,
    schedule: &[Dsv41LayerSchedule],
) -> Result<bool> {
    let hit = match cache.get(key) {
        Some(Dsv41GraphEntry::Monolithic(graph)) => {
            graph.launch(core.stream_a)?;
            true
        }
        Some(_) => false,
        None => false,
    };
    if hit {
        cache.record_replays(1);
        return Ok(true);
    }
    cache.remove(key);

    // Capture only; nothing executes until the graph is launched below.
    core.stream_a.sync()?;
    let body = capture_graph_once(core.stream_a, || {
        core.embed()?;
        for entry in schedule {
            let layer = entry.layer;
            core.layer_pre(layer, entry, None)?;
            core.layer_moe(layer)?;
            core.layer_post(None)?;
        }
        core.head(None, None)?;
        Ok(())
    });
    let graph = match body {
        Ok(g) => g,
        Err(e) => {
            report_graph_fallback(cache, &e);
            return Ok(false);
        }
    };
    cache.insert(key, Dsv41GraphEntry::Monolithic(graph));
    cache.record_captures(1);
    if let Some(Dsv41GraphEntry::Monolithic(g)) = cache.get(key) {
        g.launch(core.stream_a)?;
    }
    cache.record_replays(1);
    Ok(true)
}

/// Staged decode graphs (Copy-Engine tiered MoE): per-layer `G_pre[l]` and
/// `G_post[l]` around the eager `dsv41_moe_forward_tiered` call, plus `G_head`.
/// ~720 host launches collapse to ~121 (1 + 3 per layer + 1).
fn run_staged_graph(
    core: &mut ForwardCore<'_>,
    cache: &mut Dsv41GraphCache<Dsv41GraphEntry>,
    key: Dsv41GraphKey,
    schedule: &[Dsv41LayerSchedule],
) -> Result<bool> {
    let n_layers = schedule.len();
    // Cache hit: replay G_pre[l] -> eager tiered MoE -> G_post[l], then G_head.
    let mut ran = false;
    if let Some(Dsv41GraphEntry::Staged(set)) = cache.get(key) {
        if set.pre.len() == n_layers && set.post.len() == n_layers {
            core.embed()?;
            for entry in schedule {
                let layer = entry.layer;
                set.pre[layer].launch(core.stream_a)?;
                core.layer_moe(layer)?;
                set.post[layer].launch(core.stream_a)?;
            }
            set.head.launch(core.stream_a)?;
            ran = true;
        }
    }
    if ran {
        cache.record_replays((n_layers * 2 + 1) as u64);
        return Ok(true);
    }
    cache.remove(key);

    // Capture all graphs first (capture records ops without executing them),
    // so a partial capture failure leaves no device state mutated and eager
    // fallback is exact.
    let mut pre: Vec<CudaGraphExec> = Vec::with_capacity(n_layers);
    let mut post: Vec<CudaGraphExec> = Vec::with_capacity(n_layers);
    let mut capture_err: Option<anyhow::Error> = None;
    for entry in schedule {
        let layer = entry.layer;
        let stream = core.stream_a;
        if let Err(e) = stream.sync() {
            capture_err = Some(e.into());
            break;
        }
        match capture_graph_once(stream, || core.layer_pre(layer, entry, None)) {
            Ok(g) => pre.push(g),
            Err(e) => {
                capture_err = Some(e);
                break;
            }
        }
        if let Err(e) = stream.sync() {
            capture_err = Some(e.into());
            break;
        }
        match capture_graph_once(stream, || core.layer_post(None)) {
            Ok(g) => post.push(g),
            Err(e) => {
                capture_err = Some(e);
                break;
            }
        }
    }
    let head = if capture_err.is_none() {
        let stream = core.stream_a;
        if let Err(e) = stream.sync() {
            capture_err = Some(e.into());
            None
        } else {
            match capture_graph_once(stream, || core.head(None, None)) {
                Ok(g) => Some(g),
                Err(e) => {
                    capture_err = Some(e);
                    None
                }
            }
        }
    } else {
        None
    };
    let Some(head) = head else {
        let e = capture_err
            .unwrap_or_else(|| anyhow::anyhow!("staged CUDA graph capture aborted"));
        report_graph_fallback(cache, &e);
        return Ok(false);
    };
    let set = Dsv41StagedGraphSet { pre, post, head };
    let count = (n_layers * 2 + 1) as u64;
    cache.insert(key, Dsv41GraphEntry::Staged(set));
    cache.record_captures(count);

    // Execute this step through the freshly captured graphs.
    if let Some(Dsv41GraphEntry::Staged(set)) = cache.get(key) {
        core.embed()?;
        for entry in schedule {
            let layer = entry.layer;
            set.pre[layer].launch(core.stream_a)?;
            core.layer_moe(layer)?;
            set.post[layer].launch(core.stream_a)?;
        }
        set.head.launch(core.stream_a)?;
    }
    cache.record_replays(count);
    Ok(true)
}

/// Run the complete 40-layer forward pass for one flat batch.
///
/// Ordered:
/// 1. Issue async `EngramPrefetcher` for Engram layers (1 and 14) before
///    embedding / layer 0, then wait for BOTH slots and stage their raw rows
///    into dedicated per-layer device slabs (`engram_rows_raw_l1` / `_l14`)
///    before layer 0. No H2D copy happens inside the layer loop.
/// 2. Embedding + `hc_expand` into four residual streams.
/// 3. Per layer: Engram gate-add (layers 1, 14) -> Sinkhorn-20 mHC mixes/pre
///    -> attention RMSNorm -> Q-LoRA -> Q-RoPE -> KV window write -> 4-source
///    compressor + index-key write (2, 8, 14, 20) -> 8-layer lightning indexer
///    (Full / Level-1 / Level-2) -> `dsv41_sparse_mqa_f32` -> grouped output
///    -> mHC post -> FFN mHC mixes/pre -> RMSNorm -> router + shared expert +
///    routed MoE -> mHC post.
/// 4. Final mHC pre with the last FFN `pre`, `output_norm`, LM head logits.
///
/// Results land in `scratch.logits` (`[rows, n_vocab]` f32). The caller syncs
/// `stream_a` before sampling.
pub fn forward_batch(
    weights: &Dsv41Weights,
    scratch: &mut Dsv41Scratch,
    stream_a: &CudaStream,
    stream_b: &CudaStream,
    batch: &ForwardBatch<'_>,
) -> Result<()> {
    forward_inner(
        weights,
        scratch,
        stream_a,
        stream_b,
        batch,
        &PrefillPromptSkipPolicy::disabled(),
        None,
    )
    .map(|_| ())
}

/// Run the forward pass with the Basalt 0.7.2 Layer-20 prefill prompt-skip
/// policy, returning [`PromptSkipStats`] describing how many layers ran.
/// Always eager (no graph cache); the executor uses
/// [`forward_batch_with_graph_cache`].
pub fn forward_batch_with_prompt_skip(
    weights: &Dsv41Weights,
    scratch: &mut Dsv41Scratch,
    stream_a: &CudaStream,
    stream_b: &CudaStream,
    batch: &ForwardBatch<'_>,
    policy: &PrefillPromptSkipPolicy,
) -> Result<PromptSkipStats> {
    forward_inner(weights, scratch, stream_a, stream_b, batch, policy, None)
}

/// Run the forward pass with prompt-skip plus Rung-5A CUDA Graph decode replay
/// through `graphs`. Eligible pure decode batches (`rows <= 16`) use a single
/// monolithic graph in grouped-MoE mode or per-layer `G_pre`/`G_post` graphs
/// around the eager tiered MoE in staged mode. Every other shape runs eager.
pub fn forward_batch_with_graph_cache(
    weights: &Dsv41Weights,
    scratch: &mut Dsv41Scratch,
    stream_a: &CudaStream,
    stream_b: &CudaStream,
    batch: &ForwardBatch<'_>,
    policy: &PrefillPromptSkipPolicy,
    graphs: &mut Dsv41GraphCache<Dsv41GraphEntry>,
) -> Result<PromptSkipStats> {
    forward_inner(
        weights,
        scratch,
        stream_a,
        stream_b,
        batch,
        policy,
        Some(graphs),
    )
}

fn forward_inner(
    weights: &Dsv41Weights,
    scratch: &mut Dsv41Scratch,
    stream_a: &CudaStream,
    stream_b: &CudaStream,
    batch: &ForwardBatch<'_>,
    policy: &PrefillPromptSkipPolicy,
    graph_cache: Option<&mut Dsv41GraphCache<Dsv41GraphEntry>>,
) -> Result<PromptSkipStats> {
    batch.validate()?;
    let geom = &weights.geometry;
    let n_layers = geom.n_layers;
    let max_layer = max_layer_for_batch(n_layers, batch, policy);
    let skip_stats = PromptSkipStats {
        total_layers: n_layers,
        max_layer,
        layers_skipped: n_layers.saturating_sub(max_layer),
        skipped: max_layer < n_layers,
        tail_tokens: policy.tail_tokens,
        prompt_skip_enabled: policy.enabled
            && !policy.no_prompt_skip
            && !prompt_skip_disabled_by_env(),
    };
    let rows = batch.tokens.len();
    let sessions = batch.engram_steps.len();
    scratch.validate_batch(rows, sessions)?;
    if weights.layers.len() < geom.n_layers {
        bail!(
            "forward_batch: weights.layers len {} < geometry.n_layers {}",
            weights.layers.len(),
            geom.n_layers
        );
    }
    if geom.kv_source_layer_ids.is_empty() {
        bail!("forward_batch: geometry has no compressed KV source layers");
    }

    let fp8 = weights.kv_pool.fp8;

    // ---- 1. Async Engram prefetch BEFORE layer 0 ----
    let mut ticket = weights
        .engram_prefetcher
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("forward_batch: Engram prefetcher is not open"))?
        .issue_batch(batch.engram_steps)
        .map_err(|e| anyhow::anyhow!("engram issue_batch: {e}"))?;

    // ---- 2. Upload batch metadata and embedding ----
    super::scratch::upload_i32_async(
        &mut scratch.slot_ids_dev,
        &mut scratch.slot_ids_pinned,
        batch.slot_ids,
        stream_a,
    )?;
    super::scratch::upload_i32_async(
        &mut scratch.positions_dev,
        &mut scratch.positions_pinned,
        batch.positions,
        stream_a,
    )?;
    super::scratch::upload_i32_async(
        &mut scratch.tokens_dev,
        &mut scratch.tokens_pinned,
        batch.tokens,
        stream_a,
    )?;
    if let Some(keep) = batch.engram_keep {
        super::scratch::upload_f32_async(
            &mut scratch.engram_keep,
            &mut scratch.engram_keep_pinned,
            keep,
            stream_a,
        )?;
    } else {
        let ones = vec![1.0f32; rows];
        super::scratch::upload_f32_async(
            &mut scratch.engram_keep,
            &mut scratch.engram_keep_pinned,
            &ones,
            stream_a,
        )?;
    }

    // ---- 2b. Stage BOTH Engram layers into dedicated slabs BEFORE layer 0 ----
    // Layers 1 and 14 read `engram_rows_raw_l1` / `_l14` directly, so the
    // 40-layer loop contains zero host waits and zero H2D copies (capturable).
    for (_layer, slot) in engram_wait_schedule(geom) {
        let lo = ticket
            .wait_layer(slot)
            .map_err(|e| anyhow::anyhow!("engram wait layer slot {slot}: {e}"))?;
        let expected_rows = rows * DSV41_ENGRAM_COLS;
        if lo.row_count() != expected_rows {
            bail!(
                "forward_batch: engram slot {slot} returned {} rows, expected {}",
                lo.row_count(),
                expected_rows
            );
        }
        if lo.row_bytes != super::scratch::DSV41_ENGRAM_ROW_BYTES {
            bail!(
                "forward_batch: unsupported engram row_bytes {}",
                lo.row_bytes
            );
        }
        let buf = match slot {
            0 => &mut scratch.engram_rows_raw_l1,
            1 => &mut scratch.engram_rows_raw_l14,
            other => bail!("forward_batch: unsupported engram slot {other}"),
        };
        buf.copy_from_host_async(&lo.packed, stream_a)?;
    }

    let schedule = layer_schedule(geom);
    static TC_IQ: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let enabled = *TC_IQ.get_or_init(|| {
        std::env::var("BARBATOS_DSV41_TC_IQ_MOE").as_deref() == Ok("1")
    });
    let mut core = ForwardCore {
        tc_iq: enabled
            && matches!(option_env!("BARBATOS_CUDA_ARCH"), Some("sm_120a"))
            && matches!(rows, 128 | 256)
            && !batch.engram_steps.is_empty()
            && batch.engram_steps.iter().all(|step| step.tokens.len() > 1),
        weights,
        scratch,
        stream_a,
        stream_b,
        rows,
        fp8,
    };

    // ---- 2c. Rung-5A CUDA Graph decode path (pure decode, rows <= 16) ----
    // Base skips graph capture when DSpark hidden-state tapping is active.
    // Rung-9 V2 namespaces the cache by tap mode (and verify shape), so
    // tap-on DSpark verify batches capture and replay too.
    let v2_graphs = dspark_v2_enabled();
    let tap_graph_ok = v2_graphs || !core.scratch.dspark_tap_active;
    if let Some(cache) = graph_cache {
        if tap_graph_ok
            && graphs_allowed(cuda_graphs_enabled_by_env(), timing_enabled())
            && !cache.capture_disabled()
        {
            if let Some(key) = graph_key_for_batch_opts(
                batch,
                n_layers,
                max_layer,
                core.scratch.dspark_tap_active,
                v2_graphs,
            ) {
                let ran = if weights.config.zero_copy_grouped {
                    run_monolithic_graph(&mut core, cache, key, &schedule)?
                } else {
                    run_staged_graph(&mut core, cache, key, &schedule)?
                };
                if ran {
                    return Ok(skip_stats);
                }
            }
        }
    }

    // ---- Eager path (prefill, mixed, wide batches, profiling, fallback) ----
    let timing_on = timing_enabled();
    core.embed()?;
    let mut profiler = StageProfiler::new(timing_on, stream_a);
    let phase = BatchPhase::from_batch(batch);
    let mut moe_cold_miss = false;
    for entry in &schedule {
        if entry.layer >= max_layer {
            break;
        }
        let layer = entry.layer;
        core.layer_pre(layer, entry, Some(&mut profiler))?;
        if timing_on {
            // Snapshot staging stats around the MoE call to tag this forward as
            // cold-miss (tier-1 staging path ran) or zero-miss (all-hot path).
            let staging = weights.layers[layer].staging_ctx;
            if !staging.is_null() {
                let mut before = ffi::Dsv41StagingStats::default();
                let ok_before =
                    unsafe { ffi::dsv41_staging_stats_ex(staging, &mut before) } == 0;
                core.layer_moe(layer)?;
                let mut after = ffi::Dsv41StagingStats::default();
                let ok_after = unsafe { ffi::dsv41_staging_stats_ex(staging, &mut after) } == 0;
                if ok_before
                    && ok_after
                    && (after.hits != before.hits
                        || after.copies != before.copies
                        || after.evictions != before.evictions
                        || after.waves != before.waves)
                {
                    moe_cold_miss = true;
                }
            } else {
                core.layer_moe(layer)?;
            }
        } else {
            core.layer_moe(layer)?;
        }
        core.layer_post(Some(&mut profiler))?;
    }
    core.head(batch.sample_rows, Some(&mut profiler))?;
    profiler.finish(rows, phase, moe_cold_miss);
    Ok(skip_stats)
}

/// Copy per-segment sampled logits pointer helper used by the executor:
/// returns the byte offset of row `row` in `scratch.logits`.
#[inline]
pub fn logits_row_offset(n_vocab: usize, row: usize) -> usize {
    row * n_vocab * 4
}

/// Keep the unused-import checker quiet when compiling without the full model
/// (some constants are referenced only by tests / future kernels).
#[allow(dead_code)]
fn _consts_used() -> usize {
    DSV41_HC_MULT + DSV41_ENGRAM_COLS + DSV41_IDX_HEADS + DSV41_IDX_DIM + DSV41_ROPE_STEPS + q8_1_bytes(1, 32)
}

#[cfg(test)]
pub(crate) fn test_geometry_1214() -> DeepSeek41ModelGeometry {
    let mut ratios = Vec::with_capacity(40);
    ratios.extend_from_slice(&[0u8, 0]);
    ratios.extend(std::iter::repeat(2u8).take(18));
    ratios.extend(std::iter::repeat(1u8).take(20));
    DeepSeek41ModelGeometry {
        model_name: "DeepSeek-V4.1-Flash-1214".to_string(),
        n_layers: 40,
        n_embd: 5120,
        n_vocab: 129_280,
        context_length: 1_048_576,
        n_head: 64,
        n_head_kv: 1,
        head_dim: 512,
        qk_rope_head_dim: 64,
        q_lora_rank: 1280,
        o_lora_rank: 1024,
        o_groups: 8,
        kv_source_layer_ids: vec![2, 8, 14, 20],
        index_source_layer_ids: vec![2, 8, 14, 20, 24, 28, 32, 36],
        index_n_heads: 32,
        index_head_dim: 128,
        index_topk: 512,
        candidate_source_layer_id: 20,
        candidate_topk_blocks: 2048,
        candidate_block_size: 8,
        compress_ratios: ratios,
        sliding_window: 128,
        hc_mult: 4,
        hc_sinkhorn_iters: 20,
        engram_layer_ids: vec![1, 14],
        engram_num_embeddings: vec![384_006_168, 384_016_682],
        engram_max_ngram_size: 4,
        engram_n_heads: 8,
        engram_head_dim: 256,
        dspark_block_size: 5,
        dspark_target_layer_ids: vec![37, 38, 39],
        n_expert: 384,
        n_expert_used: 6,
        n_ff_exp: 2304,
        n_expert_shared: 1,
        routed_scaling_factor: 1.5,
        swiglu_limit: 10.0,
        rms_eps: 1e-20,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geom_1214() -> DeepSeek41ModelGeometry {
        test_geometry_1214()
    }

    #[test]
    fn layer_schedule_matches_1214_blueprint() {
        let g = geom_1214();
        g.validate().unwrap();
        let s = layer_schedule(&g);
        assert_eq!(s.len(), 40);
        // Engram layers: 1 -> slot 0, 14 -> slot 1, nothing else.
        assert_eq!(s[1].engram_slot, Some(0));
        assert_eq!(s[14].engram_slot, Some(1));
        assert_eq!(s.iter().filter(|e| e.engram_slot.is_some()).count(), 2);
        // Engram prefetch issued before layer 0; waits at layers 1 and 14.
        assert_eq!(engram_wait_schedule(&g), vec![(1, 0), (14, 1)]);
        // Cache owners and indexer modes.
        let owners: Vec<usize> = s.iter().filter(|e| e.owns_cache).map(|e| e.layer).collect();
        assert_eq!(owners, vec![2, 8, 14, 20]);
        assert_eq!(s[2].index_mode, IndexMode::Full);
        assert_eq!(s[8].index_mode, IndexMode::Full);
        assert_eq!(s[14].index_mode, IndexMode::Full);
        assert_eq!(s[20].index_mode, IndexMode::Level1);
        for l in [24usize, 28, 32, 36] {
            assert_eq!(s[l].index_mode, IndexMode::Level2);
        }
        // Reuse layers run no selection but still read compressed KV.
        assert_eq!(s[3].index_mode, IndexMode::None);
        assert!(s[3].uses_compressed_kv);
        assert_eq!(s[3].index_source, Some(2));
        assert_eq!(s[39].index_source, Some(36));
        // Window-only layers 0,1 read no compressed rows and use plain RoPE.
        assert!(!s[0].uses_compressed_kv && !s[1].uses_compressed_kv);
        assert_eq!(s[0].rope, Dsv41RopeKind::Window);
        assert_eq!(s[1].rope, Dsv41RopeKind::Window);
        assert_eq!(s[2].rope, Dsv41RopeKind::Compressed);
        // kv source index mapping for the 4 caches.
        assert_eq!(kv_source_index(&g, 2), Some(0));
        assert_eq!(kv_source_index(&g, 8), Some(1));
        assert_eq!(kv_source_index(&g, 14), Some(2));
        assert_eq!(kv_source_index(&g, 20), Some(3));
        assert_eq!(kv_source_index(&g, 39), Some(3));
        assert_eq!(kv_source_index(&g, 0), None);
    }

    #[test]
    fn forward_batch_rejects_mismatched_session_rows() {
        let step = SessionStep {
            session_id: 3,
            tokens: vec![10, 11],
            pos0: 5,
            prev: Some([1, 2, 3]),
        };
        let batch = ForwardBatch {
            slot_ids: &[3, 3],
            positions: &[5, 6],
            tokens: &[10, 11],
            engram_steps: std::slice::from_ref(&step),
            engram_keep: None,
            sample_rows: None,
        };
        batch.validate().unwrap();

        let bad_tokens = ForwardBatch {
            tokens: &[10, 12],
            ..batch
        };
        assert!(bad_tokens.validate().is_err());

        let bad_pos = ForwardBatch {
            positions: &[5, 7],
            ..batch
        };
        assert!(bad_pos.validate().is_err());

        let bad_slot = ForwardBatch {
            slot_ids: &[3, 4],
            ..batch
        };
        assert!(bad_slot.validate().is_err());

        let bad_keep = ForwardBatch {
            engram_keep: Some(&[1.0]),
            sample_rows: None,
            ..batch
        };
        assert!(bad_keep.validate().is_err());
    }

    #[test]
    fn q_rope_rotates_only_last_64_dims() {
        let head_dim = 512usize;
        let nope = head_dim - DSV41_ROPE_DIMS;
        let steps = super::super::scratch::rope_steps_plain(10_000.0, DSV41_ROPE_DIMS);
        let mut q = vec![0.0f32; 2 * head_dim];
        // Unrotated part untouched.
        q[7] = 1.5;
        // First rotated pair of row 0, head 0 at position 1.
        q[nope] = 1.0;
        q[nope + 1] = 0.0;
        let theta = 1.0f32 * steps[0];
        rotate_q_inplace(&mut q, 1, 2, head_dim, &steps, &[1]);
        assert_eq!(q[7], 1.5);
        assert!((q[nope] - theta.cos()).abs() < 1e-6);
        assert!((q[nope + 1] - theta.sin()).abs() < 1e-6);
        // Row 1 at position 0 is unchanged.
        assert_eq!(q[head_dim + nope], 0.0);
        assert_eq!(q[head_dim + nope + 1], 0.0);
    }

    #[test]
    fn rope_tables_have_32_finite_steps_and_yarn_interpolates() {
        let plain = super::super::scratch::rope_steps_plain(10_000.0, 64);
        let yarn = super::super::scratch::rope_steps_yarn(160_000.0, 64, 16.0, 65_536.0, 32.0, 1.0);
        assert_eq!(plain.len(), 32);
        assert_eq!(yarn.len(), 32);
        assert!(plain.iter().all(|v| v.is_finite() && *v > 0.0));
        assert!(yarn.iter().all(|v| v.is_finite() && *v > 0.0));
        // Low-frequency dims (end of table) are scaled down by ~1/16,
        // high-frequency dims (start) stay close to plain.
        let plain_hi = super::super::scratch::rope_steps_plain(160_000.0, 64);
        assert!((yarn[0] / plain_hi[0] - 1.0).abs() < 0.1);
        assert!(yarn[31] < plain_hi[31]);
    }

    /// Build a single-session pure-prefill batch of `len` tokens starting at
    /// `pos0` with prompt end `prompt_end`.
    fn prefill_batch_one(
        pos0: i32,
        len: usize,
        prompt_end: i64,
    ) -> (
        Vec<i32>,
        Vec<i32>,
        Vec<i32>,
        Vec<SessionStep>,
        Vec<i64>,
    ) {
        let tokens: Vec<i32> = (0..len).map(|i| (i as i32) + 1).collect();
        let positions: Vec<i32> = (0..len).map(|i| pos0 + i as i32).collect();
        let slot_ids: Vec<i32> = vec![0; len];
        let steps = vec![SessionStep {
            session_id: 0,
            tokens: tokens.clone(),
            pos0: pos0 as i64,
            prev: Some([0, 0, 0]),
        }];
        let _ = prompt_end;
        (slot_ids, positions, tokens, steps, vec![prompt_end])
    }

    #[test]
    fn prompt_skip_boundary_at_2668_vs_2669() {
        if prompt_skip_disabled_by_env() {
            return;
        }
        // prompt_end=10000, len=4: tokens_after = prompt_end - pos0 - len.
        // pos0=7328 -> tokens_after=2668 (NOT strictly greater) -> run all 40.
        let (slot_ids, positions, tokens, steps, ends) =
            prefill_batch_one(7328, 4, 10_000);
        let batch = ForwardBatch {
            slot_ids: &slot_ids,
            positions: &positions,
            tokens: &tokens,
            engram_steps: &steps,
            engram_keep: None,
            sample_rows: None,
        };
        batch.validate().unwrap();
        let policy = PrefillPromptSkipPolicy::new(ends.clone());
        assert_eq!(max_layer_for_batch(40, &batch, &policy), 40);

        // pos0=7327 -> rightmost token is 2669 tokens before prompt end -> 21.
        let (slot_ids, positions, tokens, steps, ends) =
            prefill_batch_one(7327, 4, 10_000);
        let batch = ForwardBatch {
            slot_ids: &slot_ids,
            positions: &positions,
            tokens: &tokens,
            engram_steps: &steps,
            engram_keep: None,
            sample_rows: None,
        };
        batch.validate().unwrap();
        let policy = PrefillPromptSkipPolicy::new(ends);
        assert_eq!(max_layer_for_batch(40, &batch, &policy), 21);
        // Never exceeds the model's layer count.
        assert_eq!(max_layer_for_batch(16, &batch, &policy), 16);
        assert_eq!(max_layer_for_batch(21, &batch, &policy), 21);

        // Custom threshold boundary: tokens_after 10 vs 11.
        let (slot_ids, positions, tokens, steps, ends) =
            prefill_batch_one(10_000 - 4 - 10, 4, 10_000);
        let batch = ForwardBatch {
            slot_ids: &slot_ids,
            positions: &positions,
            tokens: &tokens,
            engram_steps: &steps,
            engram_keep: None,
            sample_rows: None,
        };
        let p10 = PrefillPromptSkipPolicy::with_tail_tokens(ends.clone(), 10);
        assert_eq!(max_layer_for_batch(40, &batch, &p10), 40);
        let (slot_ids, positions, tokens, steps, ends) =
            prefill_batch_one(10_000 - 4 - 11, 4, 10_000);
        let batch = ForwardBatch {
            slot_ids: &slot_ids,
            positions: &positions,
            tokens: &tokens,
            engram_steps: &steps,
            engram_keep: None,
            sample_rows: None,
        };
        let p10 = PrefillPromptSkipPolicy::with_tail_tokens(ends, 10);
        assert_eq!(max_layer_for_batch(40, &batch, &p10), 21);
    }

    #[test]
    fn prompt_skip_mixed_decode_and_prefill_never_skips() {
        if prompt_skip_disabled_by_env() {
            return;
        }
        // Session 0: 4-token prefill far before prompt end. Session 1: decode
        // row (1 token), also far before its prompt end. A decode row in the
        // batch must force all 40 layers.
        let tokens = vec![1, 2, 3, 4, 9];
        let positions = vec![1000, 1001, 1002, 1003, 1000];
        let slot_ids = vec![0, 0, 0, 0, 1];
        let steps = vec![
            SessionStep {
                session_id: 0,
                tokens: vec![1, 2, 3, 4],
                pos0: 1000,
                prev: Some([0, 0, 0]),
            },
            SessionStep {
                session_id: 1,
                tokens: vec![9],
                pos0: 1000,
                prev: Some([0, 0, 0]),
            },
        ];
        let batch = ForwardBatch {
            slot_ids: &slot_ids,
            positions: &positions,
            tokens: &tokens,
            engram_steps: &steps,
            engram_keep: None,
            sample_rows: None,
        };
        batch.validate().unwrap();
        let policy = PrefillPromptSkipPolicy::new(vec![10_000, 10_000]);
        assert_eq!(max_layer_for_batch(40, &batch, &policy), 40);

        // Same session ordering with the prefill row last still never skips.
        let tokens = vec![9, 1, 2, 3, 4];
        let positions = vec![1000, 1000, 1001, 1002, 1003];
        let slot_ids = vec![1, 0, 0, 0, 0];
        let steps = vec![
            SessionStep {
                session_id: 1,
                tokens: vec![9],
                pos0: 1000,
                prev: Some([0, 0, 0]),
            },
            SessionStep {
                session_id: 0,
                tokens: vec![1, 2, 3, 4],
                pos0: 1000,
                prev: Some([0, 0, 0]),
            },
        ];
        let batch = ForwardBatch {
            slot_ids: &slot_ids,
            positions: &positions,
            tokens: &tokens,
            engram_steps: &steps,
            engram_keep: None,
            sample_rows: None,
        };
        batch.validate().unwrap();
        assert_eq!(max_layer_for_batch(40, &batch, &policy), 40);
    }

    #[test]
    fn prompt_skip_no_prompt_skip_and_disabled_never_skip() {
        if prompt_skip_disabled_by_env() {
            return;
        }
        let (slot_ids, positions, tokens, steps, ends) =
            prefill_batch_one(7327, 4, 10_000);
        let batch = ForwardBatch {
            slot_ids: &slot_ids,
            positions: &positions,
            tokens: &tokens,
            engram_steps: &steps,
            engram_keep: None,
            sample_rows: None,
        };
        batch.validate().unwrap();
        let enabled = PrefillPromptSkipPolicy::new(ends);
        assert_eq!(max_layer_for_batch(40, &batch, &enabled), 21);

        let mut no_skip = enabled.clone();
        no_skip.no_prompt_skip = true;
        assert_eq!(max_layer_for_batch(40, &batch, &no_skip), 40);

        let mut off = enabled.clone();
        off.enabled = false;
        assert_eq!(max_layer_for_batch(40, &batch, &off), 40);

        assert_eq!(
            max_layer_for_batch(40, &batch, &PrefillPromptSkipPolicy::disabled()),
            40
        );

        // Missing/mismatched prompt ends and unknown prompt end are safe.
        let empty = PrefillPromptSkipPolicy::new(Vec::new());
        assert_eq!(max_layer_for_batch(40, &batch, &empty), 40);
        let bad_end = PrefillPromptSkipPolicy::new(vec![0]);
        assert_eq!(max_layer_for_batch(40, &batch, &bad_end), 40);
        // A token at or beyond the prompt end cannot skip.
        let beyond = PrefillPromptSkipPolicy::new(vec![7328]);
        assert_eq!(max_layer_for_batch(40, &batch, &beyond), 40);
    }

    #[test]
    fn prompt_skip_multisession_requires_all_rows_far_from_end() {
        if prompt_skip_disabled_by_env() {
            return;
        }
        let tokens = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let positions = vec![1000, 1001, 1002, 1003, 5000, 5001, 5002, 5003];
        let slot_ids = vec![0, 0, 0, 0, 1, 1, 1, 1];
        let steps = vec![
            SessionStep {
                session_id: 0,
                tokens: vec![1, 2, 3, 4],
                pos0: 1000,
                prev: Some([0, 0, 0]),
            },
            SessionStep {
                session_id: 1,
                tokens: vec![5, 6, 7, 8],
                pos0: 5000,
                prev: Some([0, 0, 0]),
            },
        ];
        let batch = ForwardBatch {
            slot_ids: &slot_ids,
            positions: &positions,
            tokens: &tokens,
            engram_steps: &steps,
            engram_keep: None,
            sample_rows: None,
        };
        batch.validate().unwrap();

        // Both sessions far from their prompt ends -> skip.
        let both_far = PrefillPromptSkipPolicy::new(vec![10_000, 10_000]);
        assert_eq!(max_layer_for_batch(40, &batch, &both_far), 21);

        // Second session's rightmost token is exactly 2668 from prompt end
        // (prompt_end=5003+1+2668=7672) -> must run all layers.
        let second_at_boundary = PrefillPromptSkipPolicy::new(vec![10_000, 7672]);
        assert_eq!(max_layer_for_batch(40, &batch, &second_at_boundary), 40);

        // Second session one token further from end (2669) -> skip again.
        let second_just_far = PrefillPromptSkipPolicy::new(vec![10_000, 7673]);
        assert_eq!(max_layer_for_batch(40, &batch, &second_just_far), 21);
    }

    #[test]
    fn sample_rows_validation_rejects_unsorted_duplicate_or_out_of_range() {
        let step = SessionStep {
            session_id: 0,
            tokens: vec![1, 2, 3],
            pos0: 0,
            prev: Some([0, 0, 0]),
        };
        let ok_rows = [0usize, 2];
        let batch = ForwardBatch {
            slot_ids: &[0, 0, 0],
            positions: &[0, 1, 2],
            tokens: &[1, 2, 3],
            engram_steps: std::slice::from_ref(&step),
            engram_keep: None,
            sample_rows: Some(&ok_rows),
        };
        batch.validate().unwrap();

        // Empty sample list is valid: pure intermediate prefill chunk.
        let empty: [usize; 0] = [];
        ForwardBatch {
            sample_rows: Some(&empty),
            ..batch
        }
        .validate()
        .unwrap();

        let dup = [1usize, 1];
        assert!(ForwardBatch {
            sample_rows: Some(&dup),
            ..batch
        }
        .validate()
        .is_err());
        let unsorted = [2usize, 0];
        assert!(ForwardBatch {
            sample_rows: Some(&unsorted),
            ..batch
        }
        .validate()
        .is_err());
        let oob = [3usize];
        assert!(ForwardBatch {
            sample_rows: Some(&oob),
            ..batch
        }
        .validate()
        .is_err());
    }

    #[test]
    fn batch_phase_separates_decode_prefill_and_mixed() {
        let decode_steps = vec![SessionStep {
            session_id: 0,
            tokens: vec![1],
            pos0: 5,
            prev: Some([0, 0, 0]),
        }];
        let decode = ForwardBatch {
            slot_ids: &[0],
            positions: &[5],
            tokens: &[1],
            engram_steps: &decode_steps,
            engram_keep: None,
            sample_rows: None,
        };
        assert_eq!(BatchPhase::from_batch(&decode), BatchPhase::Decode);

        let prefill_steps = vec![SessionStep {
            session_id: 0,
            tokens: vec![1, 2, 3],
            pos0: 5,
            prev: Some([0, 0, 0]),
        }];
        let prefill = ForwardBatch {
            slot_ids: &[0, 0, 0],
            positions: &[5, 6, 7],
            tokens: &[1, 2, 3],
            engram_steps: &prefill_steps,
            engram_keep: None,
            sample_rows: None,
        };
        assert_eq!(BatchPhase::from_batch(&prefill), BatchPhase::Prefill);

        let mixed_steps = vec![
            SessionStep {
                session_id: 0,
                tokens: vec![1, 2],
                pos0: 5,
                prev: Some([0, 0, 0]),
            },
            SessionStep {
                session_id: 1,
                tokens: vec![3],
                pos0: 9,
                prev: Some([0, 0, 0]),
            },
        ];
        let mixed = ForwardBatch {
            slot_ids: &[0, 0, 1],
            positions: &[5, 6, 9],
            tokens: &[1, 2, 3],
            engram_steps: &mixed_steps,
            engram_keep: None,
            sample_rows: None,
        };
        assert_eq!(BatchPhase::from_batch(&mixed), BatchPhase::Mixed);

        // Every (phase, miss) pair maps to a distinct timing bucket.
        let mut seen = std::collections::HashSet::new();
        for phase in [BatchPhase::Decode, BatchPhase::Prefill, BatchPhase::Mixed] {
            for cold in [false, true] {
                let idx = phase.index() * PROFILE_MISS_CLASSES + usize::from(cold);
                assert!(idx < PROFILE_BUCKET_COUNT);
                assert!(seen.insert(idx));
            }
        }
    }
}
