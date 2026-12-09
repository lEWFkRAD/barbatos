//! Looped Qwen4-35B-A3B (`arch = "qwen4_moe"`) native GPU executor and serving runtime.
//!
//! Organized into clean domain submodules:
//! - Executor: `sampling`, `slot`, `scratch`, `graphs`, `forward`, `speculative`
//! - Runtime: `loop_guard`, `runtime`, `scheduler`, `tir_runner`, `generate`

pub mod forward;
pub mod generate;
pub mod graphs;
pub mod loop_guard;
pub mod runtime;
pub mod sampling;
pub mod scheduler;
pub mod scratch;
pub mod slot;
pub mod spec_trait;
pub mod speculative;
pub mod tir_runner;
pub mod vision;
pub mod vision_preprocess;
pub mod vision_splice;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use anyhow::{bail, Result};
use barbatos_cuda_sys::{CudaGraphExec, CudaStream};

use crate::qwen4_dflash2::{Qwen4Dflash2Runtime, Qwen4Dflash2Weights};
use crate::qwen4_loop_v4::Qwen4LoopAdapterV4;
use crate::qwen4_weights::Qwen4Weights;

pub use generate::{Qwen4TokenLogprob, Qwen4TopLogprob};
pub use graphs::Qwen4GraphConfigKey;
pub use sampling::Qwen4SamplingParams;
pub use scratch::compute_ple_row_ids;
pub use slot::{
    Qwen4LoopConfig, Qwen4LoopFingerprint, Qwen4RecurrentSnap, Qwen4SlotStateGpu,
    Qwen4SpecSlotState, TopKLogitSummary,
};
pub use spec_trait::{Qwen4DraftBackend, Qwen4Drafter, SpecMethod, SpecTapRequest};
pub use speculative::Qwen4SpecStepResult;

use scratch::{Qwen4BatchSpecBuf, Qwen4Scratch, Qwen4SpecSnapBuf};
use slot::ACTIVE_QWEN4_LOOP_FP;

pub const QWEN4_MAX_EXEC_ROWS: usize = 2048;
/// Max QSA compressed indexer blocks supported by `qwen4_qsa.cu` (`QSA_MAX_IDX_BLOCKS = 131072` -> 524,288 tokens).
pub const QWEN4_QSA_MAX_IDX_BLOCKS: usize = 131_072;
/// Max concurrent lanes supported by Qwen4 continuous batching (`1 <= B <= 16`).
pub const QWEN4_MAX_BATCH_DECODE: usize = 16;
/// Max concurrent lanes supported by Qwen4 Batched DFlash2 speculative verify (`B <= 6`).
pub const QWEN4_BATCH_SPEC_MAX_B: usize = 6;
/// Max tokens per lane in Qwen4 Batched DFlash2 (`1 anchor + 3 drafts = 4` -> `B * K <= 24` rows!).
pub const QWEN4_BATCH_SPEC_MAX_K: usize = 4;
pub const QWEN4_BATCH_SPEC_MAX_ROWS: usize = QWEN4_BATCH_SPEC_MAX_B * QWEN4_BATCH_SPEC_MAX_K;

static NEXT_QWEN4_EXEC_UID: AtomicU64 = AtomicU64::new(1);

pub struct Qwen4Executor {
    executor_uid: u64,
    pub weights: Arc<Qwen4Weights>,
    pub stream: CudaStream,
    scratch: Qwen4Scratch,
    max_exec_rows: usize,
    pub loop_cfg: Qwen4LoopConfig,
    /// Maximum loop passes (`1..=3`) supported by this executor & its allocated slots/spec buffers.
    pub max_passes: usize,
    /// Optional Open-Channel v4 pure-recurrence loop adapter (`Looped-Qwen4-35B-A3B`, `T=3`, `L12..27`).
    pub loop_v4: Option<Arc<Qwen4LoopAdapterV4>>,
    /// Optional native Blackwell GPU Qwen4 DFlash2 Block-8 speculative drafter.
    pub dflash2: Option<Qwen4Dflash2Runtime>,
    /// Lazily allocated per-step GDN/PLE snapshot + batched verify logits scratch.
    spec_snap: Option<Qwen4SpecSnapBuf>,
    /// Multi-lane Batched DFlash2 verify/commit scratch (~95.5 MiB).
    batch_spec: Option<Qwen4BatchSpecBuf>,
    /// Ownership & bounds tracking for `rollback_to_verify_step` safety.
    last_spec_slot_uid: Option<u64>,
    last_spec_verify_rows: usize,
    last_spec_was_batch: bool,
    /// Reusable host buffer for block-verify PLE gather (zero heap alloc per verify step).
    ple_verify_host: Vec<f32>,
    /// Cached Blackwell CUDA Graphs for continuous-batching `B=2..=6` 1-tok decode steps keyed by `(cfg_key, slot_uids)`!
    batch_graphs: std::collections::HashMap<(Qwen4GraphConfigKey, Vec<u64>), CudaGraphExec>,
    /// Cached Blackwell CUDA Graphs for Batched DFlash2 verify (`B=2..=6, K=2..=4`) keyed by `(cfg_key, k_steps, slot_uids)`!
    batch_spec_graphs:
        std::collections::HashMap<(Qwen4GraphConfigKey, usize, Vec<u64>), CudaGraphExec>,
    /// Runtime-tunable DFlash2 max batch size (`BARBATOS_DF2_MAX_BATCH`, default 3, clamped `1..=12`).
    pub df2_max_batch: usize,
    /// Runtime-tunable DFlash2 single-lane draft confidence threshold (`BARBATOS_DF2_DRAFT_CONF`, default 0.55).
    pub df2_draft_conf: f32,
    /// Runtime-tunable DFlash2 batched confidence threshold (`BARBATOS_DF2_BATCH_CONF`, default 0.70).
    pub df2_batch_conf: f32,
    /// Optional active `BARBRSI2` live surgical MoE expert overlay handle (zero-copy per-layer pointers).
    pub active_overlay: Option<Arc<barbatos_rsi::DynamicOverlayHandle>>,
}

impl Qwen4Executor {
    pub fn new(weights: Arc<Qwen4Weights>) -> Result<Self> {
        Self::new_with_max_passes(weights, 3)
    }

    pub fn max_exec_rows(&self) -> usize {
        self.max_exec_rows
    }

    #[inline]
    pub(super) fn effective_passes(&self) -> usize {
        self.loop_cfg.passes.clamp(1, self.max_passes.max(1))
    }

    pub fn loop_fingerprint(&self) -> Qwen4LoopFingerprint {
        let v4_uid = self.loop_v4.as_ref().map(|a| a.adapter_uid).unwrap_or(0);
        Qwen4LoopFingerprint::from_cfg(&self.loop_cfg, self.effective_passes(), v4_uid)
    }

    pub fn set_active_overlay(&mut self, overlay: Option<Arc<barbatos_rsi::DynamicOverlayHandle>>) {
        self.active_overlay = overlay.filter(|ov| ov.uid() != 0);
    }

    pub(super) fn validate_tokens(&self, tokens: &[u32], allow_empty: bool) -> Result<()> {
        if !allow_empty && tokens.is_empty() {
            bail!("Qwen4Executor: empty token slice");
        }
        let n_vocab = self.weights.geometry.n_vocab;
        for (i, &t) in tokens.iter().enumerate() {
            if (t as usize) >= n_vocab {
                bail!("Qwen4Executor: token[{i}]={t} out of bounds (n_vocab={n_vocab})");
            }
        }
        Ok(())
    }

    pub(super) fn ple_layer_idx(&self) -> Result<Option<usize>> {
        match self.weights.geometry.ple {
            Some(ref ple_spec) => {
                if ple_spec.layer_idx >= self.weights.layers.len() {
                    bail!(
                        "Qwen4 PLE layer_idx={} >= layers.len()={}",
                        ple_spec.layer_idx,
                        self.weights.layers.len()
                    );
                }
                Ok(Some(ple_spec.layer_idx))
            }
            None => Ok(None),
        }
    }

    pub fn new_with_max_passes(weights: Arc<Qwen4Weights>, max_passes: usize) -> Result<Self> {
        let max_passes = max_passes.clamp(1, 3);
        let stream = CudaStream::new()?;
        let caps = barbatos_cuda_sys::backend_caps();
        let default_rows = caps.default_max_exec_rows.min(QWEN4_MAX_EXEC_ROWS);
        let max_exec_rows = std::env::var("BARBATOS_QWEN4_PREFILL_CHUNK")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|v| v.clamp(QWEN4_BATCH_SPEC_MAX_ROWS, QWEN4_MAX_EXEC_ROWS))
            .unwrap_or(default_rows);
        let init_batch_lanes = std::env::var("BARBATOS_QWEN4_SLOTS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(caps.default_qwen4_slots)
            .clamp(1, QWEN4_MAX_BATCH_DECODE);
        let scratch = Qwen4Scratch::alloc(
            max_exec_rows,
            weights.geometry.n_vocab,
            max_passes,
            init_batch_lanes,
        )?;
        let mut loop_cfg = Qwen4LoopConfig::from_weights(&weights);
        let mut loop_v4 = None;
        if max_passes > 1 {
            if let Ok(path) = std::env::var("BARBATOS_QWEN4_LOOP_ADAPTER") {
                let trimmed = path.trim();
                if !trimmed.is_empty() {
                    let adp = Arc::new(Qwen4LoopAdapterV4::load(
                        std::path::Path::new(trimmed),
                        &stream,
                    )?);
                    if adp.entry_rank > 256 || adp.max_mixer_rank > 256 {
                        bail!(
                            "v4 loop adapter rank ({} / {}) exceeds hc_z scratch capacity 256",
                            adp.entry_rank,
                            adp.max_mixer_rank
                        );
                    }
                    if adp.hc_count != weights.geometry.hc_count
                        || adp.hidden_size != weights.geometry.n_embd
                    {
                        bail!(
                            "v4 loop adapter geometry ({}x{}) != model geometry ({}x{})",
                            adp.hc_count,
                            adp.hidden_size,
                            weights.geometry.hc_count,
                            weights.geometry.n_embd
                        );
                    }
                    if adp.core_end > weights.geometry.n_layers {
                        bail!(
                            "v4 loop adapter core_end={} > model n_layers={}",
                            adp.core_end,
                            weights.geometry.n_layers
                        );
                    }
                    loop_cfg.loop_start = adp.core_start;
                    loop_cfg.loop_end = adp.core_end;
                    loop_cfg.passes = adp.num_passes.clamp(1, max_passes);
                    loop_cfg.alpha = 1.0;
                    loop_v4 = Some(adp);
                }
            }
        }
        if let Some(env_p) = std::env::var("BARBATOS_QWEN4_DEFAULT_PASSES")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
        {
            loop_cfg.passes = env_p.clamp(1, max_passes);
        } else {
            loop_cfg.passes = loop_cfg.passes.clamp(1, max_passes);
        }
        let qsa_split_k = match std::env::var("BARBATOS_QSA_SPLIT_K") {
            Ok(raw) if !raw.trim().is_empty() => match raw.trim().parse::<i32>() {
                Ok(sk) if matches!(sk, 8 | 16 | 32) => {
                    barbatos_cuda_sys::set_qsa_split_k(sk);
                    Some(sk)
                }
                _ => {
                    tracing::warn!(
                        raw = %raw,
                        "Ignoring invalid BARBATOS_QSA_SPLIT_K (expected 8, 16, or 32)"
                    );
                    None
                }
            },
            _ => None,
        };
        let moe_m_tile = match std::env::var("BARBATOS_MOE_M_TILE") {
            Ok(raw) if !raw.trim().is_empty() => match raw.trim().parse::<i32>() {
                Ok(mt) if matches!(mt, 0 | 32 | 64 | 128) => {
                    barbatos_cuda_sys::set_moe_m_tile(mt);
                    Some(mt)
                }
                _ => {
                    tracing::warn!(
                        raw = %raw,
                        "Ignoring invalid BARBATOS_MOE_M_TILE (expected 0, 32, 64, or 128)"
                    );
                    None
                }
            },
            _ => None,
        };
        let (df2_max_batch, df2_max_batch_from_env) = match std::env::var("BARBATOS_DF2_MAX_BATCH")
        {
            Ok(raw) if !raw.trim().is_empty() => match raw.trim().parse::<usize>() {
                Ok(v) if (1..=12).contains(&v) => (v, true),
                Ok(v) => {
                    let clamped = v.clamp(1, 12);
                    tracing::warn!(
                        raw = %raw,
                        clamped,
                        "Clamped BARBATOS_DF2_MAX_BATCH to 1..=12"
                    );
                    (clamped, true)
                }
                Err(_) => {
                    tracing::warn!(
                        raw = %raw,
                        "Ignoring invalid BARBATOS_DF2_MAX_BATCH (using default 4)"
                    );
                    (4, false)
                }
            },
            _ => (4, false),
        };
        let (df2_draft_conf, df2_draft_conf_from_env) =
            match std::env::var("BARBATOS_DF2_DRAFT_CONF") {
                Ok(raw) if !raw.trim().is_empty() => match raw.trim().parse::<f32>() {
                    Ok(v) if v.is_finite() && (0.0..=1.0).contains(&v) => (v, true),
                    Ok(v) if v.is_finite() => {
                        let clamped = v.clamp(0.0, 1.0);
                        tracing::warn!(
                            raw = %raw,
                            clamped,
                            "Clamped BARBATOS_DF2_DRAFT_CONF to 0.0..=1.0"
                        );
                        (clamped, true)
                    }
                    _ => {
                        tracing::warn!(
                            raw = %raw,
                            "Ignoring invalid BARBATOS_DF2_DRAFT_CONF (using default 0.55)"
                        );
                        (0.55, false)
                    }
                },
                _ => (0.55, false),
            };
        let (df2_batch_conf, df2_batch_conf_from_env) =
            match std::env::var("BARBATOS_DF2_BATCH_CONF") {
                Ok(raw) if !raw.trim().is_empty() => match raw.trim().parse::<f32>() {
                    Ok(v) if v.is_finite() && (0.0..=1.0).contains(&v) => (v, true),
                    Ok(v) if v.is_finite() => {
                        let clamped = v.clamp(0.0, 1.0);
                        tracing::warn!(
                            raw = %raw,
                            clamped,
                            "Clamped BARBATOS_DF2_BATCH_CONF to 0.0..=1.0"
                        );
                        (clamped, true)
                    }
                    _ => {
                        tracing::warn!(
                            raw = %raw,
                            "Ignoring invalid BARBATOS_DF2_BATCH_CONF (using default 0.70)"
                        );
                        (0.70, false)
                    }
                },
                _ => (0.70, false),
            };
        tracing::info!(
            qsa_split_k = ?qsa_split_k,
            moe_m_tile = ?moe_m_tile,
            df2_max_batch,
            df2_max_batch_from_env,
            df2_draft_conf,
            df2_draft_conf_from_env,
            df2_batch_conf,
            df2_batch_conf_from_env,
            "Qwen4Executor runtime knobs initialized"
        );
        let mut exec = Self {
            executor_uid: NEXT_QWEN4_EXEC_UID.fetch_add(1, Ordering::Relaxed),
            weights,
            stream,
            scratch,
            max_exec_rows,
            loop_cfg,
            max_passes,
            loop_v4,
            dflash2: None,
            spec_snap: None,
            batch_spec: None,
            last_spec_slot_uid: None,
            last_spec_verify_rows: 0,
            last_spec_was_batch: false,
            ple_verify_host: Vec::new(),
            batch_graphs: std::collections::HashMap::new(),
            batch_spec_graphs: std::collections::HashMap::new(),
            df2_max_batch,
            df2_draft_conf,
            df2_batch_conf,
            active_overlay: None,
        };
        *ACTIVE_QWEN4_LOOP_FP.lock() = Some(exec.loop_fingerprint());
        if let Ok(df_path) = std::env::var("BARBATOS_QWEN4_DFLASH2") {
            let trimmed = df_path.trim();
            if !trimmed.is_empty() {
                let _ = exec.attach_dflash2(std::path::Path::new(trimmed))?;
            }
        }
        Ok(exec)
    }

    /// Load and attach `RadixArk/Qwen4-35B-A3B-Dflash2` onto GPU + allocate per-step verify snapshots.
    pub fn attach_dflash2(&mut self, dir: &std::path::Path) -> Result<u64> {
        let df_w = Qwen4Dflash2Weights::load(dir, &self.weights, &self.stream)?;
        let vram = df_w.total_vram_bytes;
        let rt = Qwen4Dflash2Runtime::new_with_max_rows(df_w, self.max_exec_rows)?;
        if self.spec_snap.is_none() {
            self.spec_snap = Some(Qwen4SpecSnapBuf::alloc(&self.weights, self.max_passes)?);
        }
        // `batch_spec` (~95-150 MiB) is lazily allocated in `speculative_batch_step_sampled`
        // only when multi-slot batched speculative decoding (`B >= 2`) actually executes.
        self.dflash2 = Some(rt);
        self.batch_graphs.clear();
        self.batch_spec_graphs.clear();
        Ok(vram)
    }

    /// Attach a loaded Open-Channel `v4` pure-recurrence loop adapter and update `loop_cfg` to match.
    pub fn set_loop_v4_adapter(&mut self, adapter: Arc<Qwen4LoopAdapterV4>) -> Result<()> {
        if self.max_passes < 1 {
            bail!("executor max_passes={} must be >= 1", self.max_passes);
        }
        if adapter.entry_rank > 256 || adapter.max_mixer_rank > 256 {
            bail!(
                "v4 loop adapter rank ({} / {}) exceeds hc_z scratch capacity 256",
                adapter.entry_rank,
                adapter.max_mixer_rank
            );
        }
        if adapter.hc_count != self.weights.geometry.hc_count
            || adapter.hidden_size != self.weights.geometry.n_embd
        {
            bail!(
                "v4 loop adapter geometry ({}x{}) != model geometry ({}x{})",
                adapter.hc_count,
                adapter.hidden_size,
                self.weights.geometry.hc_count,
                self.weights.geometry.n_embd
            );
        }
        if adapter.core_end > self.weights.geometry.n_layers {
            bail!(
                "v4 loop adapter core_end={} > model n_layers={}",
                adapter.core_end,
                self.weights.geometry.n_layers
            );
        }
        self.loop_cfg.loop_start = adapter.core_start;
        self.loop_cfg.loop_end = adapter.core_end;
        self.loop_cfg.passes = std::env::var("BARBATOS_QWEN4_DEFAULT_PASSES")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(adapter.num_passes)
            .clamp(1, self.max_passes);
        self.loop_cfg.alpha = 1.0;
        self.loop_v4 = Some(adapter);
        self.batch_graphs.clear();
        self.batch_spec_graphs.clear();
        *ACTIVE_QWEN4_LOOP_FP.lock() = Some(self.loop_fingerprint());
        Ok(())
    }
}
