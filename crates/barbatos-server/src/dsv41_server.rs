//! Multi-session DeepSeek-V4.1-Flash-1214 HTTP/CLI server layer for Barbatos.
//!
//! Wires `barbatos_loader::DeepSeek41Tokenizer` + `Dsv41StreamParser` and
//! `barbatos_core::dsv41::Dsv41Executor` into an OpenAI-compatible `axum`
//! server supporting up to 64 concurrent sessions with continuous batching,
//! streaming `<think>` reasoning deltas, and parallel `<｜DSML｜calls>` tool calls.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{anyhow, Context, Result};
use axum::extract::{ConnectInfo, DefaultBodyLimit, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use barbatos_core::dsv41::{
    default_max_slots_for_context, fp8_kv_bytes_per_session, parse_prefill_chunk, plan_expert_tier,
    Dsv41DsparkTelemetry, Dsv41Executor, Dsv41ExecutorConfig, Dsv41KvFormat, Dsv41SamplingParams,
    Dsv41StopReason, Dsv41Weights, Dsv41WeightsConfig, ExpertProfile, ExpertQuant, Priority,
    SlotPool, SlotPoolConfig, TierBudget, ZipfParams, DSV41_DEFAULT_PREFILL_CHUNK, DSV41_MAX_ROWS,
    DSV41_MAX_SLOTS,
};
use barbatos_cuda_sys::CudaStream;
use barbatos_loader::{
    BasaltContainer, DeepSeek41ModelGeometry, DeepSeek41Tokenizer, Dsv41ParseEvent,
    Dsv41StreamParser, Dsv41TemplateOptions, Dsv41ThinkingMode, ModelArch, ModelPack,
};
use barbatos_tir::TirSecurityGate;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::mpsc;

use crate::server::{
    configured_cors_layer, health_ok_json, openai_error, require_control_auth, shutdown_signal,
    sse_chunk_json, sse_stream_response, sse_usage_chunk_json, unix_now, MAX_CHAT_BODY_BYTES,
};

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
const DEFAULT_MAX_TOKENS: usize = 8192;

// ---------------------------------------------------------------------------
// Configuration & Pack Inspection
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct Dsv41ServeConfig {
    /// Concurrent session slots (`0` = auto: 16 @ <=128K, 8 @ <=256K).
    pub max_slots: usize,
    /// Per-session maximum context length (`0` = min(pack, 131_072)).
    pub max_ctx: usize,
    /// Prefill chunk / flat-batch row budget (`1..=256`, default 128,
    /// override with `BARBATOS_DSV41_PREFILL_CHUNK=128` or `256`).
    pub prefill_chunk_rows: usize,
    /// Optional path to `expert-profile.bin` for Zipfian hot-expert ranking & flush.
    pub hot_profile_path: Option<PathBuf>,
    /// Per-layer PCIe 5.0 VRAM staging ring size in MiB (default 64).
    pub ring_mib: usize,
    /// Enable optional DSpark speculative drafter when present in pack.
    pub enable_dspark: bool,
    /// Optional path to the Top-32 NVFP4 DSpark sidecar
    /// (`BARBATOS_DSV41_DSPARK`; unset = off).
    pub dspark_path: Option<PathBuf>,
    /// VRAM headroom reserved for desktop / CUDA context (MiB).
    pub vram_reserve_mib: usize,
    /// MoE execution mode (`"staged"` default, or `"grouped_zerocopy"`).
    pub moe_mode: String,
    /// Public model alias advertised on `/v1/models`.
    pub model_alias: String,
    /// Use unrounded FP16 KV instead of production FP8.
    pub kv_fp16: bool,
}

impl Default for Dsv41ServeConfig {
    fn default() -> Self {
        Self {
            max_slots: 0,
            max_ctx: 131_072,
            prefill_chunk_rows: DSV41_DEFAULT_PREFILL_CHUNK,
            hot_profile_path: None,
            ring_mib: 64,
            enable_dspark: false,
            dspark_path: None,
            vram_reserve_mib: 3072,
            moe_mode: "staged".to_string(),
            model_alias: "deepseek-v4.1-flash-1214".to_string(),
            kv_fp16: false,
        }
    }
}

/// Normalize `BARBATOS_DSV41_MOE_MODE` to a supported mode name.
fn normalize_moe_mode(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "grouped_zerocopy" => Some("grouped_zerocopy"),
        "staged" => Some("staged"),
        _ => None,
    }
}

impl Dsv41ServeConfig {
    pub fn from_env_and_cli(max_ctx: usize, model_name: Option<&str>) -> Self {
        let mut cfg = Self::default();
        if max_ctx > 0 {
            cfg.max_ctx = max_ctx;
        }
        if let Some(name) = model_name.filter(|s| !s.trim().is_empty()) {
            cfg.model_alias = name.to_string();
        }
        if let Ok(v) = std::env::var("BARBATOS_DSV41_MAX_SLOTS") {
            if let Ok(n) = v.trim().parse::<usize>() {
                cfg.max_slots = n;
            }
        }
        if let Ok(v) = std::env::var("BARBATOS_DSV41_PREFILL_CHUNK") {
            match parse_prefill_chunk(&v) {
                Some(n) => cfg.prefill_chunk_rows = n,
                None => {
                    tracing::warn!(
                        "invalid BARBATOS_DSV41_PREFILL_CHUNK={v:?} (allowed 1..={}); using {}",
                        DSV41_MAX_ROWS,
                        cfg.prefill_chunk_rows
                    );
                }
            }
        }
        if let Ok(v) = std::env::var("BARBATOS_DSV41_RING_MIB") {
            if let Ok(n) = v.trim().parse::<usize>() {
                if n >= 16 {
                    cfg.ring_mib = n;
                }
            }
        }
        if let Ok(v) = std::env::var("BARBATOS_DSV41_PROFILE") {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                cfg.hot_profile_path = Some(PathBuf::from(trimmed));
            }
        }
        if let Ok(v) = std::env::var("BARBATOS_DSV41_DSPARK") {
            let trimmed = v.trim();
            let lower = trimmed.to_ascii_lowercase();
            match lower.as_str() {
                "" | "0" | "false" | "off" | "no" | "none" => {
                    cfg.enable_dspark = false;
                    cfg.dspark_path = None;
                }
                "1" | "true" | "on" | "yes" | "auto" => {
                    cfg.enable_dspark = true;
                    cfg.dspark_path = Some(PathBuf::from("/data/packs/dspark32-nvfp4.basalt"));
                }
                _ => {
                    cfg.enable_dspark = true;
                    cfg.dspark_path = Some(PathBuf::from(trimmed));
                }
            }
        }
        if let Ok(v) = std::env::var("BARBATOS_DSV41_VRAM_RESERVE_MIB") {
            if let Ok(n) = v.trim().parse::<usize>() {
                cfg.vram_reserve_mib = n;
            }
        }
        if let Ok(v) = std::env::var("BARBATOS_DSV41_MOE_MODE") {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                match normalize_moe_mode(trimmed) {
                    Some(mode) => cfg.moe_mode = mode.to_string(),
                    None => {
                        tracing::warn!("unknown BARBATOS_DSV41_MOE_MODE={trimmed:?}; using staged");
                        cfg.moe_mode = "staged".to_string();
                    }
                }
            }
        }
        if let Ok(v) = std::env::var("BARBATOS_DSV41_KV_FP16") {
            cfg.kv_fp16 = matches!(v.trim(), "1" | "true" | "on" | "yes");
        }
        cfg
    }

    pub fn resolved_ctx(&self, geom: &DeepSeek41ModelGeometry) -> usize {
        let base = if self.max_ctx == 0 {
            131_072
        } else {
            self.max_ctx
        };
        base.min(geom.context_length.max(1024))
    }

    pub fn resolved_slots(&self, geom: &DeepSeek41ModelGeometry) -> usize {
        let ctx = self.resolved_ctx(geom);
        let raw = if self.max_slots == 0 {
            default_max_slots_for_context(ctx)
        } else {
            self.max_slots
        };
        raw.clamp(1, DSV41_MAX_SLOTS)
    }

    pub fn resolved_prefill_chunk_rows(&self) -> usize {
        self.prefill_chunk_rows.clamp(1, DSV41_MAX_ROWS)
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Dsv41FitRow {
    pub sessions: usize,
    pub context_len: usize,
    pub kv_gib: f64,
    pub hot_experts_per_layer: usize,
    pub cold_ram_gib: f64,
    pub ssd_spill_gib: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Dsv41PackReport {
    pub model_name: String,
    pub file_gib: f64,
    pub n_layers: usize,
    pub n_embd: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub context_length: usize,
    pub is_hybrid_v8: bool,
    pub expert_quant_histogram: HashMap<String, usize>,
    pub engram_gib: f64,
    pub engram_aligned_4k: bool,
    pub has_dspark: bool,
    pub dspark_nvfp4: bool,
    pub fit_table: Vec<Dsv41FitRow>,
}

fn quant_label(type_id: i32) -> &'static str {
    match type_id {
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        16 => "IQ2_XXS",
        17 => "IQ2_XS",
        19 => "IQ1_S",
        20 => "IQ4_NL",
        21 => "IQ3_S",
        22 => "IQ2_S",
        29 => "IQ1_M",
        39 => "MXFP4",
        40 => "NVFP4",
        _ => "OTHER",
    }
}

pub fn inspect_dsv41_pack(pack: &BasaltContainer) -> Result<Dsv41PackReport> {
    if pack.arch() != ModelArch::DeepSeek41 {
        anyhow::bail!("pack is arch {:?}, expected DeepSeek41", pack.arch());
    }
    let geom = pack
        .deepseek41_geometry()
        .ok_or_else(|| anyhow!("DeepSeek41 pack missing geometry metadata"))?;
    let mut hist: HashMap<String, usize> = HashMap::new();
    let mut is_hybrid_v8 = false;
    let mut total_exp_bytes: u64 = 0;
    for l in 0..geom.n_layers {
        if let Some(layer) = pack.expert_layer(l) {
            if layer.per_expert {
                is_hybrid_v8 = true;
            }
            for e in 0..geom.n_expert {
                if let Some(desc) = pack.expert_descriptor(l, e) {
                    *hist
                        .entry(quant_label(desc.gate_type).to_string())
                        .or_insert(0) += 1;
                    *hist
                        .entry(quant_label(desc.up_type).to_string())
                        .or_insert(0) += 1;
                    *hist
                        .entry(quant_label(desc.down_type).to_string())
                        .or_insert(0) += 1;
                    total_exp_bytes += desc.blob_bytes;
                }
            }
        }
    }
    let avg_blob = total_exp_bytes
        .checked_div((geom.n_layers * geom.n_expert).max(1) as u64)
        .unwrap_or(0);
    let est_quant = if avg_blob <= 7_600_000 {
        ExpertQuant::Iq1M
    } else if avg_blob <= 9_200_000 {
        ExpertQuant::Iq2Xxs
    } else {
        ExpertQuant::Q2K
    };

    let (engram_gib, engram_aligned_4k) = match pack.engram_table() {
        Some(e) => {
            let bytes = e.total_rows().saturating_mul(e.row_bytes as u64);
            (bytes as f64 / GIB, e.file_offset % 4096 == 0)
        }
        None => (0.0, false),
    };
    let (has_dspark, dspark_nvfp4) = match pack.dspark_section() {
        Some(d) => (true, d.nvfp4.is_some()),
        None => (false, false),
    };

    let mut fit_table = Vec::new();
    for &(sessions, ctx) in &[
        (1, 131_072),
        (8, 131_072),
        (16, 131_072),
        (32, 131_072),
        (64, 65_536),
        (8, 262_144),
        (16, 262_144),
    ] {
        let budget = TierBudget::rtx_pro_6000_multi_session(sessions, ctx);
        let plan = plan_expert_tier(&budget, est_quant, est_quant, ZipfParams::default_384())
            .map_err(|e| anyhow!("plan_expert_tier: {e}"))?;
        let kv_gib = (fp8_kv_bytes_per_session(ctx) as f64 * sessions as f64) / GIB;
        fit_table.push(Dsv41FitRow {
            sessions,
            context_len: ctx,
            kv_gib,
            hot_experts_per_layer: plan.hot_experts_per_layer.first().copied().unwrap_or(0),
            cold_ram_gib: plan.cold_ram_bytes as f64 / GIB,
            ssd_spill_gib: plan.cold_ssd_bytes as f64 / GIB,
        });
    }

    Ok(Dsv41PackReport {
        model_name: geom.model_name.clone(),
        file_gib: pack.file_bytes() as f64 / GIB,
        n_layers: geom.n_layers,
        n_embd: geom.n_embd,
        n_expert: geom.n_expert,
        n_expert_used: geom.n_expert_used,
        context_length: geom.context_length,
        is_hybrid_v8,
        expert_quant_histogram: hist,
        engram_gib,
        engram_aligned_4k,
        has_dspark,
        dspark_nvfp4,
        fit_table,
    })
}

pub fn print_dsv41_inspect(pack: &BasaltContainer) -> Result<()> {
    let r = inspect_dsv41_pack(pack)?;
    println!(
        "DeepSeek-V4.1-Flash: {} ({:.2} GiB, {}L, H={}, {} experts top-{}, ctx={}, hybrid_v8={})",
        r.model_name,
        r.file_gib,
        r.n_layers,
        r.n_embd,
        r.n_expert,
        r.n_expert_used,
        r.context_length,
        r.is_hybrid_v8,
    );
    println!(
        "Offloaded Engram: {:.2} GiB (4K O_DIRECT aligned={}) | DSpark: present={} nvfp4={}",
        r.engram_gib, r.engram_aligned_4k, r.has_dspark, r.dspark_nvfp4
    );
    println!("Expert tensor histogram: {:?}", r.expert_quant_histogram);
    println!("RTX PRO 6000 (95.6 GiB VRAM + 62 GiB RAM) Multi-Session Fit:");
    for row in &r.fit_table {
        println!(
            "  B={:2} @ {:6} ctx | KV={:.2} GiB | Hot={:3}/384 VRAM | Cold={:5.2} GiB RAM | Spill={:.2} GiB SSD",
            row.sessions,
            row.context_len,
            row.kv_gib,
            row.hot_experts_per_layer,
            row.cold_ram_gib,
            row.ssd_spill_gib,
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Engine Trait & Live Continuous-Batching GPU Worker
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct Dsv41EngineRequest {
    pub prompt_tokens: Vec<i32>,
    pub max_tokens: usize,
    pub sampling: Dsv41SamplingParams,
    pub priority: Priority,
    pub thinking: bool,
    pub stop: Vec<String>,
}

#[derive(Clone, Debug)]
pub enum Dsv41EngineEvent {
    Token(String),
    Done {
        finish_reason: String,
        prompt_tokens: usize,
        completion_tokens: usize,
        decode_tps: f64,
        session_id: usize,
    },
    Error(String),
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Dsv41TelemetrySnapshot {
    pub ok: bool,
    pub model: String,
    pub active_sessions: usize,
    pub max_slots: usize,
    pub max_ctx: usize,
    pub moe_mode: String,
    pub prompt_skip_steps: u64,
    pub hot_vram_experts: usize,
    pub cold_ram_experts: usize,
    pub pcie_deduped_misses: u64,
    pub engram_direct_rows: u64,
    pub engram_l1_cache_hits: u64,
    pub completed_turns: u64,
    pub total_decode_tokens: u64,
    pub agg_decode_tps: f64,
    pub dspark_loaded: bool,
    pub dspark_draft_rounds: u64,
    pub dspark_mean_accept: f64,
    pub dspark_auto_off_steps: u64,
    // ---- Rung-9 additive DSpark telemetry (old fields above unchanged) ----
    pub dspark_v2: bool,
    pub dspark_mode: String,
    pub dspark_gate_enabled: bool,
    pub dspark_auto_off: bool,
    pub dspark_accepted_prefix_tokens: u64,
    pub dspark_drafted_tokens: u64,
    pub dspark_mean_accepted_prefix: f64,
    pub dspark_mean_committed_tokens: f64,
    pub dspark_mean_accept_per_window: f64,
    pub dspark_pos_accept: [u64; 5],
    pub dspark_pos_attempt: [u64; 5],
    pub dspark_rounds_by_k: [u64; 5],
    pub dspark_rolling_accept0: f64,
    pub dspark_committed_per_round: f64,
    pub dspark_guard: bool,
    pub dspark_last_k: usize,
    pub dspark_last_batch: usize,
    pub dspark_window_reset_count: u64,
    pub dspark_prefill_inject_chunks: u64,
    pub dspark_recent_committed_64: Vec<f64>,
    pub dspark_recent_accept_64: Vec<f64>,
    pub dspark_recent_committed_256: Vec<f64>,
    pub dspark_recent_accept_256: Vec<f64>,
}

pub trait Dsv41SessionEngine: Send + Sync {
    fn model_id(&self) -> &str;
    fn max_ctx(&self) -> usize;
    fn tokenizer(&self) -> &DeepSeek41Tokenizer;
    fn telemetry(&self) -> Dsv41TelemetrySnapshot;
    /// Zero DSpark phase counters (returns false if unsupported).
    fn reset_dspark_phase(&self) -> bool {
        false
    }
    fn submit(&self, req: Dsv41EngineRequest) -> Result<mpsc::UnboundedReceiver<Dsv41EngineEvent>>;
}

struct LiveJob {
    req: Dsv41EngineRequest,
    tx: mpsc::UnboundedSender<Dsv41EngineEvent>,
}

struct ActiveLiveSession {
    slot_id: usize,
    prompt_tokens: usize,
    max_tokens: usize,
    completion_tokens: usize,
    stop: Vec<String>,
    /// Held trailing suffix that may be a partial prefix of a configured stop sequence.
    stop_pending: String,
    started_at: Instant,
    tx: mpsc::UnboundedSender<Dsv41EngineEvent>,
}

struct LiveSharedCounters {
    active_sessions: AtomicUsize,
    completed_turns: AtomicU64,
    total_decode_tokens: AtomicU64,
    engram_direct_rows: AtomicU64,
    engram_l1_cache_hits: AtomicU64,
    pcie_deduped_misses: AtomicU64,
    hot_vram_experts: AtomicUsize,
    cold_ram_experts: AtomicUsize,
    prompt_skip_steps: AtomicU64,
    dspark_loaded: AtomicBool,
    dspark_draft_rounds: AtomicU64,
    dspark_mean_accept_bits: AtomicU64,
    dspark_auto_off_steps: AtomicU64,
    dspark_full: std::sync::Mutex<Dsv41DsparkTelemetry>,
    dspark_reset_requested: AtomicBool,
    shutdown: AtomicBool,
}

fn refresh_dspark_counters(counters: &LiveSharedCounters, t: &Dsv41DsparkTelemetry) {
    counters.dspark_loaded.store(t.loaded, Ordering::Relaxed);
    counters
        .dspark_draft_rounds
        .store(t.draft_rounds, Ordering::Relaxed);
    counters
        .dspark_mean_accept_bits
        .store(t.mean_accept.to_bits(), Ordering::Relaxed);
    counters
        .dspark_auto_off_steps
        .store(t.auto_off_steps, Ordering::Relaxed);
    if let Ok(mut guard) = counters.dspark_full.lock() {
        *guard = t.clone();
    }
}

/// Live single-owner continuous-batching GPU worker wrapping `Dsv41Executor`.
pub struct LiveDsv41Engine {
    model_id: String,
    moe_mode: String,
    max_slots: usize,
    max_ctx: usize,
    tokenizer: Arc<DeepSeek41Tokenizer>,
    job_tx: std::sync::mpsc::Sender<LiveJob>,
    counters: Arc<LiveSharedCounters>,
    started_at: Instant,
}

impl LiveDsv41Engine {
    pub fn load(model_path: &Path, cfg: &Dsv41ServeConfig) -> Result<Self> {
        let _gpu = barbatos_cuda_sys::init_device(0).context("initializing CUDA device 0")?;
        let pack = Arc::new(BasaltContainer::open(model_path)?);
        let geom = pack
            .deepseek41_geometry()
            .ok_or_else(|| anyhow!("pack {} is not arch = deepseek41", model_path.display()))?
            .clone();
        let assets = pack.tokenizer_assets()?;
        let tokenizer = Arc::new(DeepSeek41Tokenizer::from_assets(&assets)?);

        let max_ctx = cfg.resolved_ctx(&geom);
        let max_slots = cfg.resolved_slots(&geom);

        let profile = match &cfg.hot_profile_path {
            Some(p) if p.exists() => match ExpertProfile::load_bin(p) {
                Ok(prof) => {
                    let total_picks = prof.total_hits();
                    println!(
                        "Loaded hot-expert profile from {} (total_picks={})",
                        p.display(),
                        total_picks
                    );
                    tracing::info!(
                        path = %p.display(),
                        total_picks,
                        "Loaded hot-expert profile"
                    );
                    Some(prof)
                }
                Err(e) => {
                    tracing::warn!(
                        "ignoring invalid DeepSeek-V4.1 profile {}: {e}",
                        p.display()
                    );
                    None
                }
            },
            Some(p) => {
                tracing::warn!(
                    "hot-expert profile {} does not exist; starting with cold ranking",
                    p.display()
                );
                None
            }
            None => None,
        };

        let mut wcfg = Dsv41WeightsConfig::for_context(max_ctx).with_max_slots(max_slots);
        wcfg.ring_bytes_per_layer = (cfg.ring_mib as u64) * 1024 * 1024;
        wcfg.vram_reserve_bytes = (cfg.vram_reserve_mib as u64) * 1024 * 1024;
        wcfg.kv_format = if cfg.kv_fp16 {
            Dsv41KvFormat::Fp16
        } else {
            Dsv41KvFormat::Fp8
        };
        wcfg.profile = profile;
        wcfg.zero_copy_grouped = cfg.moe_mode == "grouped_zerocopy";
        wcfg.dspark_sidecar_path = cfg.dspark_path.clone();

        let load_stream_cfg = (
            Arc::clone(&pack),
            wcfg,
            max_ctx,
            max_slots,
            cfg.resolved_prefill_chunk_rows(),
            tokenizer.eos_token_id as i32,
            cfg.hot_profile_path.clone(),
            geom.n_layers * geom.n_expert,
        );

        let counters = Arc::new(LiveSharedCounters {
            active_sessions: AtomicUsize::new(0),
            completed_turns: AtomicU64::new(0),
            total_decode_tokens: AtomicU64::new(0),
            engram_direct_rows: AtomicU64::new(0),
            engram_l1_cache_hits: AtomicU64::new(0),
            pcie_deduped_misses: AtomicU64::new(0),
            hot_vram_experts: AtomicUsize::new(0),
            cold_ram_experts: AtomicUsize::new(0),
            prompt_skip_steps: AtomicU64::new(0),
            dspark_loaded: AtomicBool::new(false),
            dspark_draft_rounds: AtomicU64::new(0),
            dspark_mean_accept_bits: AtomicU64::new(0),
            dspark_auto_off_steps: AtomicU64::new(0),
            dspark_full: std::sync::Mutex::new(Dsv41DsparkTelemetry::default()),
            dspark_reset_requested: AtomicBool::new(false),
            shutdown: AtomicBool::new(false),
        });

        let (job_tx, job_rx) = std::sync::mpsc::channel::<LiveJob>();
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<Result<(usize, usize)>>(1);
        let worker_tok = Arc::clone(&tokenizer);
        let worker_counters = Arc::clone(&counters);

        std::thread::Builder::new()
            .name("barbatos-dsv41-gpu".to_string())
            .spawn(move || {
                let (pack, wcfg, max_ctx, max_slots, chunk, eos_id, profile_path, total_experts) =
                    load_stream_cfg;
                let init_res: Result<(Dsv41Executor, usize, usize)> = (|| {
                    let _gpu =
                        barbatos_cuda_sys::init_device(0).context("initializing CUDA device 0")?;
                    let load_stream = CudaStream::new()?;
                    let weights = Dsv41Weights::load(pack, wcfg, &load_stream)?;
                    let hot_vram = weights.tier_manager.plan.hot_experts_total;
                    let cold_ram = total_experts.saturating_sub(hot_vram);
                    let pool = SlotPool::new(
                        SlotPoolConfig::for_context(max_ctx).with_max_slots(max_slots),
                    )
                    .map_err(|e| anyhow!("SlotPool::new: {e}"))?;
                    let ecfg = Dsv41ExecutorConfig {
                        max_batch_sessions: max_slots,
                        prefill_chunk_rows: chunk,
                        max_rows: chunk.max(max_slots),
                        eos_token_ids: vec![eos_id],
                        profile_path,
                        ..Default::default()
                    };
                    let executor = Dsv41Executor::new(weights, pool, ecfg)?;
                    Ok((executor, hot_vram, cold_ram))
                })();
                match init_res {
                    Ok((executor, hot_vram, cold_ram)) => {
                        worker_counters
                            .hot_vram_experts
                            .store(hot_vram, Ordering::Relaxed);
                        worker_counters
                            .cold_ram_experts
                            .store(cold_ram, Ordering::Relaxed);
                        let dspark_full = executor.dspark_telemetry_full();
                        refresh_dspark_counters(&worker_counters, &dspark_full);
                        let _ = ready_tx.send(Ok((hot_vram, cold_ram)));
                        run_live_dsv41_worker(executor, worker_tok, job_rx, worker_counters);
                    }
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                    }
                }
            })
            .context("spawning barbatos-dsv41-gpu worker")?;

        ready_rx
            .recv()
            .map_err(|_| anyhow!("barbatos-dsv41-gpu worker exited during startup"))??;

        let model_id = if cfg.model_alias.trim().is_empty() {
            geom.model_name
        } else {
            cfg.model_alias.clone()
        };

        Ok(Self {
            model_id,
            moe_mode: cfg.moe_mode.clone(),
            max_slots,
            max_ctx,
            tokenizer,
            job_tx,
            counters,
            started_at: Instant::now(),
        })
    }
}

impl Drop for LiveDsv41Engine {
    fn drop(&mut self) {
        self.counters.shutdown.store(true, Ordering::Relaxed);
    }
}

impl Dsv41SessionEngine for LiveDsv41Engine {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    fn tokenizer(&self) -> &DeepSeek41Tokenizer {
        &self.tokenizer
    }

    fn telemetry(&self) -> Dsv41TelemetrySnapshot {
        let total_tok = self.counters.total_decode_tokens.load(Ordering::Relaxed);
        let elapsed = self.started_at.elapsed().as_secs_f64().max(0.001);
        let full = self
            .counters
            .dspark_full
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        Dsv41TelemetrySnapshot {
            ok: !self.counters.shutdown.load(Ordering::Relaxed),
            model: self.model_id.clone(),
            active_sessions: self.counters.active_sessions.load(Ordering::Relaxed),
            max_slots: self.max_slots,
            max_ctx: self.max_ctx,
            moe_mode: self.moe_mode.clone(),
            prompt_skip_steps: self.counters.prompt_skip_steps.load(Ordering::Relaxed),
            hot_vram_experts: self.counters.hot_vram_experts.load(Ordering::Relaxed),
            cold_ram_experts: self.counters.cold_ram_experts.load(Ordering::Relaxed),
            pcie_deduped_misses: self.counters.pcie_deduped_misses.load(Ordering::Relaxed),
            engram_direct_rows: self.counters.engram_direct_rows.load(Ordering::Relaxed),
            engram_l1_cache_hits: self.counters.engram_l1_cache_hits.load(Ordering::Relaxed),
            completed_turns: self.counters.completed_turns.load(Ordering::Relaxed),
            total_decode_tokens: total_tok,
            agg_decode_tps: total_tok as f64 / elapsed,
            dspark_loaded: self.counters.dspark_loaded.load(Ordering::Relaxed),
            dspark_draft_rounds: self.counters.dspark_draft_rounds.load(Ordering::Relaxed),
            dspark_mean_accept: f64::from_bits(
                self.counters
                    .dspark_mean_accept_bits
                    .load(Ordering::Relaxed),
            ),
            dspark_auto_off_steps: self.counters.dspark_auto_off_steps.load(Ordering::Relaxed),
            dspark_v2: full.v2,
            dspark_mode: full.mode,
            dspark_gate_enabled: full.gate_enabled,
            dspark_auto_off: full.auto_off,
            dspark_accepted_prefix_tokens: full.accepted_prefix_tokens,
            dspark_drafted_tokens: full.drafted_tokens,
            dspark_mean_accepted_prefix: full.mean_accepted_prefix,
            dspark_mean_committed_tokens: full.mean_committed_tokens,
            dspark_mean_accept_per_window: full.mean_accept_per_window,
            dspark_pos_accept: full.pos_accept,
            dspark_pos_attempt: full.pos_attempt,
            dspark_rounds_by_k: full.rounds_by_k,
            dspark_rolling_accept0: full.rolling_accept0,
            dspark_committed_per_round: full.committed_per_round,
            dspark_guard: full.guard,
            dspark_last_k: full.last_k,
            dspark_last_batch: full.last_batch,
            dspark_window_reset_count: full.window_reset_count,
            dspark_prefill_inject_chunks: full.prefill_inject_chunks,
            dspark_recent_committed_64: full.recent_committed_64,
            dspark_recent_accept_64: full.recent_accept_64,
            dspark_recent_committed_256: full.recent_committed_256,
            dspark_recent_accept_256: full.recent_accept_256,
        }
    }

    fn reset_dspark_phase(&self) -> bool {
        self.counters
            .dspark_reset_requested
            .store(true, Ordering::Relaxed);
        true
    }

    fn submit(&self, req: Dsv41EngineRequest) -> Result<mpsc::UnboundedReceiver<Dsv41EngineEvent>> {
        let (tx, rx) = mpsc::unbounded_channel();
        self.job_tx
            .send(LiveJob { req, tx })
            .map_err(|_| anyhow!("DeepSeek-V4.1 GPU worker channel closed"))?;
        Ok(rx)
    }
}

fn run_live_dsv41_worker(
    mut exec: Dsv41Executor,
    tokenizer: Arc<DeepSeek41Tokenizer>,
    job_rx: std::sync::mpsc::Receiver<LiveJob>,
    counters: Arc<LiveSharedCounters>,
) {
    let mut active: HashMap<usize, ActiveLiveSession> = HashMap::new();
    let mut pending: Vec<LiveJob> = Vec::new();

    while !counters.shutdown.load(Ordering::Relaxed) {
        // 0. Honor a requested DSpark phase-counter reset from the router.
        if counters
            .dspark_reset_requested
            .swap(false, Ordering::Relaxed)
        {
            exec.dspark_reset_phase();
            let full = exec.dspark_telemetry_full();
            refresh_dspark_counters(&counters, &full);
        }
        // 1. Drain newly arrived requests (blocking briefly if idle).
        if active.is_empty() && pending.is_empty() {
            match job_rx.recv_timeout(Duration::from_millis(50)) {
                Ok(job) => pending.push(job),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        while let Ok(job) = job_rx.try_recv() {
            pending.push(job);
        }

        // 2. Admit pending sessions while slots remain free.
        let mut still_pending = Vec::new();
        for job in pending.drain(..) {
            if active.len() >= exec.pool.max_slots() {
                still_pending.push(job);
                continue;
            }
            match exec.admit(&job.req.prompt_tokens, job.req.priority, job.req.sampling) {
                Ok(slot_id) => {
                    active.insert(
                        slot_id,
                        ActiveLiveSession {
                            slot_id,
                            prompt_tokens: job.req.prompt_tokens.len(),
                            max_tokens: job.req.max_tokens.max(1),
                            completion_tokens: 0,
                            stop: job.req.stop,
                            stop_pending: String::new(),
                            started_at: Instant::now(),
                            tx: job.tx,
                        },
                    );
                }
                Err(e) => {
                    let _ = job
                        .tx
                        .send(Dsv41EngineEvent::Error(format!("admit failed: {e}")));
                }
            }
        }
        pending = still_pending;
        counters
            .active_sessions
            .store(active.len(), Ordering::Relaxed);

        if active.is_empty() {
            continue;
        }

        // 3. Execute one continuous-batching step across all active sessions.
        let step_out = match exec.step() {
            Ok(out) => out,
            Err(e) => {
                let msg = format!("Dsv41Executor::step failed: {e}");
                for (slot_id, sess) in active.drain() {
                    let _ = exec.pool.release(slot_id);
                    let _ = sess.tx.send(Dsv41EngineEvent::Error(msg.clone()));
                }
                counters.active_sessions.store(0, Ordering::Relaxed);
                continue;
            }
        };

        // Update live telemetry counters.
        if step_out.prompt_skip_applied {
            counters.prompt_skip_steps.fetch_add(1, Ordering::Relaxed);
        }
        {
            let full = exec.dspark_telemetry_full();
            refresh_dspark_counters(&counters, &full);
        }
        if let Some(ref pre) = exec.weights.engram_prefetcher {
            let es = pre.engram_stats();
            counters
                .engram_direct_rows
                .store(es.direct_rows, Ordering::Relaxed);
            counters
                .engram_l1_cache_hits
                .store(es.l1_cache_hits, Ordering::Relaxed);
        }
        let pcie_deduped_miss_pairs: u64 = if exec.weights.config.zero_copy_grouped {
            exec.scratch
                .grouped_ws
                .read_cold_expert_reads(&exec.stream_a)
        } else {
            exec.weights
                .staging_rings()
                .map(|ring| ring.stats().deduped_miss_pairs)
                .sum()
        };
        counters
            .pcie_deduped_misses
            .store(pcie_deduped_miss_pairs, Ordering::Relaxed);

        // 4. Fan out newly generated tokens to each session stream.
        let mut finished_slots: Vec<(usize, String)> = Vec::new();
        for sout in step_out.slot_outputs {
            let Some(sess) = active.get_mut(&sout.slot_id) else {
                continue;
            };
            let mut hit_stop = false;
            let mut client_disconnected = false;
            for (i, &tok) in sout.generated_tokens.iter().enumerate() {
                sess.completion_tokens += 1;
                counters.total_decode_tokens.fetch_add(1, Ordering::Relaxed);
                // Count sampled EOS for usage, but never decode it into a delta.
                if tok == tokenizer.eos_token_id as i32
                    || (i + 1 == sout.generated_tokens.len()
                        && matches!(sout.stop_reason, Some(Dsv41StopReason::Eos)))
                {
                    if !sess.stop_pending.is_empty() {
                        let tail = std::mem::take(&mut sess.stop_pending);
                        let _ = sess.tx.send(Dsv41EngineEvent::Token(tail));
                    }
                    hit_stop = true;
                    break;
                }
                let piece = tokenizer.decode(&[tok as u32], false);
                if !piece.is_empty() {
                    let (emit, matched_stop) =
                        filter_dsv41_stop_piece(&mut sess.stop_pending, &piece, &sess.stop);
                    if !emit.is_empty() && sess.tx.send(Dsv41EngineEvent::Token(emit)).is_err() {
                        client_disconnected = true;
                        hit_stop = true;
                        break;
                    }
                    if matched_stop {
                        hit_stop = true;
                        break;
                    }
                }
                if sess.completion_tokens >= sess.max_tokens {
                    if !sess.stop_pending.is_empty() {
                        let tail = std::mem::take(&mut sess.stop_pending);
                        let _ = sess.tx.send(Dsv41EngineEvent::Token(tail));
                    }
                    break;
                }
            }
            if hit_stop {
                if !client_disconnected && !sess.stop_pending.is_empty() {
                    sess.stop_pending.clear();
                }
                finished_slots.push((sout.slot_id, "stop".to_string()));
            } else if sout.finished {
                if !sess.stop_pending.is_empty() {
                    let tail = std::mem::take(&mut sess.stop_pending);
                    let _ = sess.tx.send(Dsv41EngineEvent::Token(tail));
                }
                let reason = match sout.stop_reason {
                    Some(Dsv41StopReason::ContextFull) => "length",
                    _ => "stop",
                };
                finished_slots.push((sout.slot_id, reason.to_string()));
            } else if sess.completion_tokens >= sess.max_tokens {
                if !sess.stop_pending.is_empty() {
                    let tail = std::mem::take(&mut sess.stop_pending);
                    let _ = sess.tx.send(Dsv41EngineEvent::Token(tail));
                }
                finished_slots.push((sout.slot_id, "length".to_string()));
            }
        }

        for (slot_id, reason) in finished_slots {
            let _ = exec.pool.release(slot_id);
            if let Some(sess) = active.remove(&slot_id) {
                let secs = sess.started_at.elapsed().as_secs_f64().max(0.001);
                let _ = sess.tx.send(Dsv41EngineEvent::Done {
                    finish_reason: reason,
                    prompt_tokens: sess.prompt_tokens,
                    completion_tokens: sess.completion_tokens,
                    decode_tps: sess.completion_tokens as f64 / secs,
                    session_id: sess.slot_id,
                });
                counters.completed_turns.fetch_add(1, Ordering::Relaxed);
            }
        }
        counters
            .active_sessions
            .store(active.len(), Ordering::Relaxed);
    }

    exec.shutdown();
}

// ---------------------------------------------------------------------------
// OpenAI Request Translation & Streaming SSE Formatter
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Deserialize)]
pub struct Dsv41StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Dsv41ChatRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<Value>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub max_completion_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<i32>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stream_options: Option<Dsv41StreamOptions>,
    #[serde(default)]
    pub stop: Option<Value>,
    #[serde(default)]
    pub reasoning_effort: Option<Value>,
    #[serde(default)]
    pub thinking: Option<bool>,
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub chat_template_kwargs: Option<Value>,
    #[serde(default)]
    pub priority: Option<String>,
}

pub fn build_template_options(req: &Dsv41ChatRequest) -> Dsv41TemplateOptions {
    let mut opts = Dsv41TemplateOptions::for_serving();
    let extract_effort = |v: &Value| -> Option<String> {
        if let Some(s) = v.as_str() {
            Some(s.to_string())
        } else {
            v.as_u64().map(|n| n.to_string())
        }
    };
    if let Some(ref eff) = req.reasoning_effort {
        if let Some(s) = extract_effort(eff) {
            opts.reasoning_effort = s;
        }
    }
    opts.thinking = req.thinking;
    opts.enable_thinking = req.enable_thinking;
    if let Some(ref kw) = req.chat_template_kwargs {
        if let Some(eff) = kw.get("reasoning_effort").and_then(extract_effort) {
            opts.reasoning_effort = eff;
        }
        if let Some(b) = kw.get("thinking").and_then(Value::as_bool) {
            opts.thinking = Some(b);
        }
        if let Some(b) = kw.get("enable_thinking").and_then(Value::as_bool) {
            opts.enable_thinking = Some(b);
        }
        if let Some(b) = kw.get("drop_thinking").and_then(Value::as_bool) {
            opts.drop_thinking = b;
        }
        if let Some(m) = kw.get("thinking_mode").and_then(Value::as_str) {
            if let Ok(parsed) = Dsv41ThinkingMode::parse(m) {
                opts.thinking_mode = Some(parsed);
            }
        }
    }
    opts
}

pub fn translate_chat_request(
    req: &Dsv41ChatRequest,
    tokenizer: &DeepSeek41Tokenizer,
    max_ctx: usize,
) -> Result<(Dsv41EngineRequest, Dsv41TemplateOptions)> {
    if req.messages.is_empty() {
        anyhow::bail!("messages must not be empty");
    }
    let opts = build_template_options(req);
    let rendered =
        tokenizer.render_chat_json(&req.messages, req.tools.as_deref().unwrap_or(&[]), &opts)?;
    let prompt_u32 = tokenizer.encode_prompt(&rendered);
    if prompt_u32.is_empty() {
        anyhow::bail!("rendered prompt tokenized to 0 tokens");
    }
    if prompt_u32.len() >= max_ctx {
        anyhow::bail!(
            "prompt length {} exceeds max_ctx {}",
            prompt_u32.len(),
            max_ctx
        );
    }
    let prompt_tokens: Vec<i32> = prompt_u32.into_iter().map(|t| t as i32).collect();
    let max_tokens = req
        .max_completion_tokens
        .or(req.max_tokens)
        .unwrap_or(DEFAULT_MAX_TOKENS)
        .min(max_ctx.saturating_sub(prompt_tokens.len()).max(1));

    let stop = match &req.stop {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_str().map(ToString::to_string))
            .collect(),
        _ => Vec::new(),
    };

    let priority = match req.priority.as_deref() {
        Some("background" | "bg" | "low") => Priority::Background,
        _ => Priority::Interactive,
    };

    // DeepSeek-V4.1 recommended defaults: temperature=1.0, top_p=1.0.
    let mut sampling = Dsv41SamplingParams {
        temperature: req.temperature.unwrap_or(1.0),
        top_p: req.top_p.unwrap_or(1.0),
        ..Default::default()
    };
    if let Some(k) = req.top_k {
        sampling.top_k = k.max(0);
    }
    if let Some(mp) = req.min_p {
        sampling.min_p = mp;
    }
    if let Some(seed) = req.seed {
        sampling.seed = seed;
    }

    let thinking = opts.resolved_thinking_mode() == Dsv41ThinkingMode::Thinking;
    Ok((
        Dsv41EngineRequest {
            prompt_tokens,
            max_tokens,
            sampling,
            priority,
            thinking,
            stop,
        },
        opts,
    ))
}

fn strip_leading_think_tag(text: &str) -> (&str, bool) {
    if let Some(rest) = text.strip_prefix("<think>") {
        (rest, true)
    } else {
        (text, false)
    }
}

fn emit_parse_event_chunks(
    ev: Dsv41ParseEvent,
    req_id: &str,
    created: u64,
    model: &str,
    emitted_role: &mut bool,
    saw_tool_call: &mut bool,
    out: &mut Vec<String>,
) {
    let mut push_delta = |mut obj: serde_json::Map<String, Value>| {
        if !*emitted_role {
            obj.insert("role".to_string(), json!("assistant"));
            *emitted_role = true;
        }
        out.push(sse_chunk_json(
            req_id,
            created,
            model,
            Value::Object(obj),
            None,
        ));
    };

    match ev {
        Dsv41ParseEvent::ReasoningDelta(s) if !s.is_empty() => {
            let mut obj = serde_json::Map::new();
            obj.insert("reasoning_content".to_string(), json!(s));
            push_delta(obj);
        }
        Dsv41ParseEvent::ContentDelta(s) if !s.is_empty() => {
            let mut obj = serde_json::Map::new();
            obj.insert("content".to_string(), json!(s));
            push_delta(obj);
        }
        Dsv41ParseEvent::ToolCallStart { index, id, name } => {
            *saw_tool_call = true;
            let mut obj = serde_json::Map::new();
            obj.insert(
                "tool_calls".to_string(),
                json!([{
                    "index": index,
                    "id": id,
                    "type": "function",
                    "function": { "name": name, "arguments": "" }
                }]),
            );
            push_delta(obj);
        }
        Dsv41ParseEvent::ToolArgumentsDelta { index, delta } if !delta.is_empty() => {
            *saw_tool_call = true;
            let mut obj = serde_json::Map::new();
            obj.insert(
                "tool_calls".to_string(),
                json!([{
                    "index": index,
                    "function": { "arguments": delta }
                }]),
            );
            push_delta(obj);
        }
        Dsv41ParseEvent::ToolCall { .. }
        | Dsv41ParseEvent::ReasoningDelta(_)
        | Dsv41ParseEvent::ContentDelta(_)
        | Dsv41ParseEvent::ToolArgumentsDelta { .. } => {}
    }
}

// ---------------------------------------------------------------------------
// Axum Router & Endpoints
// ---------------------------------------------------------------------------

/// Buffer decoded text against configured `stop` sequences so no stop sequence (or
/// partial prefix that turns into a stop sequence) is ever emitted to clients.
fn filter_dsv41_stop_piece(pending: &mut String, piece: &str, stops: &[String]) -> (String, bool) {
    let has_stop = stops.iter().any(|s| !s.is_empty());
    if !has_stop {
        return (piece.to_string(), false);
    }
    pending.push_str(piece);
    let mut earliest_match: Option<usize> = None;
    for s in stops.iter().filter(|s| !s.is_empty()) {
        if let Some(pos) = pending.find(s.as_str()) {
            earliest_match = Some(match earliest_match {
                Some(prev) => prev.min(pos),
                None => pos,
            });
        }
    }
    if let Some(pos) = earliest_match {
        let emit = pending[..pos].to_string();
        pending.clear();
        return (emit, true);
    }
    let mut hold_bytes = 0usize;
    for s in stops.iter().filter(|s| !s.is_empty()) {
        let max_k = pending.len().min(s.len().saturating_sub(1));
        for k in (1..=max_k).rev() {
            let start = pending.len() - k;
            if pending.is_char_boundary(start)
                && s.is_char_boundary(k)
                && pending[start..] == s[..k]
            {
                hold_bytes = hold_bytes.max(k);
                break;
            }
        }
    }
    let emit_len = pending.len() - hold_bytes;
    if emit_len == 0 {
        return (String::new(), false);
    }
    let emit = pending[..emit_len].to_string();
    pending.drain(..emit_len);
    (emit, false)
}

#[derive(Clone)]
struct Dsv41RouterState {
    engine: Arc<dyn Dsv41SessionEngine>,
    security_gate: Arc<TirSecurityGate>,
}

#[cfg(test)]
pub fn build_dsv41_router(engine: Arc<dyn Dsv41SessionEngine>) -> Router {
    build_dsv41_router_with_gate(engine, Arc::new(TirSecurityGate::disabled()))
}

pub fn build_dsv41_router_with_gate(
    engine: Arc<dyn Dsv41SessionEngine>,
    security_gate: Arc<TirSecurityGate>,
) -> Router {
    let state = Dsv41RouterState {
        engine,
        security_gate,
    };
    let mut router = Router::new()
        .route("/health", get(handle_health))
        .route("/v1/models", get(handle_models))
        .route("/v1/telemetry", get(handle_telemetry))
        .route("/v1/dspark/reset", post(handle_dspark_reset))
        .route("/v1/chat/completions", post(handle_chat_completions))
        .layer(DefaultBodyLimit::max(MAX_CHAT_BODY_BYTES))
        .with_state(state);
    if let Some(cors) = configured_cors_layer() {
        router = router.layer(cors);
    }
    router
}

async fn handle_health(State(state): State<Dsv41RouterState>) -> Json<Value> {
    let t = state.engine.telemetry();
    Json(health_ok_json(
        t.ok,
        "deepseek41",
        &t.model,
        json!({
            "active_sessions": t.active_sessions,
            "max_slots": t.max_slots,
            "max_ctx": t.max_ctx,
        }),
    ))
}

async fn handle_models(State(state): State<Dsv41RouterState>) -> Json<Value> {
    let id = state.engine.model_id();
    let max_ctx = state.engine.max_ctx();
    Json(json!({
        "object": "list",
        "data": [{
            "id": id,
            "object": "model",
            "created": unix_now(),
            "owned_by": "barbatos",
            "meta": {
                "arch": "deepseek41",
                "n_ctx": max_ctx,
            }
        }]
    }))
}

async fn handle_telemetry(
    State(state): State<Dsv41RouterState>,
    peer: Option<ConnectInfo<SocketAddr>>,
    headers: HeaderMap,
) -> std::result::Result<Json<Dsv41TelemetrySnapshot>, (StatusCode, Json<Value>)> {
    require_control_auth(&state.security_gate, peer.map(|c| c.0), &headers)?;
    Ok(Json(state.engine.telemetry()))
}

async fn handle_dspark_reset(
    State(state): State<Dsv41RouterState>,
    peer: Option<ConnectInfo<SocketAddr>>,
    headers: HeaderMap,
) -> std::result::Result<Json<Value>, (StatusCode, Json<Value>)> {
    require_control_auth(&state.security_gate, peer.map(|c| c.0), &headers)?;
    let ok = state.engine.reset_dspark_phase();
    Ok(Json(json!({ "ok": ok })))
}

async fn handle_chat_completions(
    State(state): State<Dsv41RouterState>,
    Json(req): Json<Dsv41ChatRequest>,
) -> Response {
    let (engine_req, _opts) =
        match translate_chat_request(&req, state.engine.tokenizer(), state.engine.max_ctx()) {
            Ok(v) => v,
            Err(e) => {
                return openai_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "invalid_request_error",
                    e.to_string(),
                )
                .into_response();
            }
        };

    let thinking_hint = engine_req.thinking;
    let is_stream = req.stream.unwrap_or(false);
    let include_usage = req
        .stream_options
        .as_ref()
        .map(|s| s.include_usage)
        .unwrap_or(false);
    let model = req
        .model
        .clone()
        .unwrap_or_else(|| state.engine.model_id().to_string());
    let req_id = format!("chatcmpl-dsv41-{}", uuid::Uuid::new_v4().simple());
    let created = unix_now();

    let mut rx = match state.engine.submit(engine_req) {
        Ok(rx) => rx,
        Err(e) => {
            return openai_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "server_error",
                "server_error",
                e.to_string(),
            )
            .into_response();
        }
    };

    if !is_stream {
        let mut raw = String::new();
        let mut finish_reason = "stop".to_string();
        let mut prompt_tokens = 0usize;
        let mut completion_tokens = 0usize;
        let mut decode_tps = 0.0f64;
        let mut session_id = 0usize;

        while let Some(ev) = rx.recv().await {
            match ev {
                Dsv41EngineEvent::Token(s) => raw.push_str(&s),
                Dsv41EngineEvent::Done {
                    finish_reason: fr,
                    prompt_tokens: pt,
                    completion_tokens: ct,
                    decode_tps: tps,
                    session_id: sid,
                } => {
                    finish_reason = fr;
                    prompt_tokens = pt;
                    completion_tokens = ct;
                    decode_tps = tps;
                    session_id = sid;
                    break;
                }
                Dsv41EngineEvent::Error(err) => {
                    return openai_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "server_error",
                        "server_error",
                        err,
                    )
                    .into_response();
                }
            }
        }

        let (stripped, had_think) = strip_leading_think_tag(&raw);
        let events = Dsv41StreamParser::parse_complete(thinking_hint || had_think, stripped);
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tool_calls: Vec<Value> = Vec::new();
        for ev in events {
            match ev {
                Dsv41ParseEvent::ReasoningDelta(s) => reasoning.push_str(&s),
                Dsv41ParseEvent::ContentDelta(s) => content.push_str(&s),
                Dsv41ParseEvent::ToolCall {
                    id,
                    name,
                    arguments,
                    ..
                } => {
                    tool_calls.push(json!({
                        "id": id,
                        "type": "function",
                        "function": { "name": name, "arguments": arguments }
                    }));
                }
                _ => {}
            }
        }
        if !tool_calls.is_empty() && finish_reason == "stop" {
            finish_reason = "tool_calls".to_string();
        }
        let mut msg = serde_json::Map::new();
        msg.insert("role".to_string(), json!("assistant"));
        if content.is_empty() && !tool_calls.is_empty() {
            msg.insert("content".to_string(), Value::Null);
        } else {
            msg.insert("content".to_string(), json!(content));
        }
        if !reasoning.is_empty() {
            msg.insert("reasoning_content".to_string(), json!(reasoning));
        }
        if !tool_calls.is_empty() {
            msg.insert("tool_calls".to_string(), Value::Array(tool_calls));
        }

        return Json(json!({
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "message": Value::Object(msg),
                "finish_reason": finish_reason,
            }],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "dsv41_decode_tps": decode_tps,
                "dsv41_session_id": session_id,
            }
        }))
        .into_response();
    }

    // Streaming SSE path: drive Dsv41StreamParser in a dedicated tokio task so
    // each concurrent session has fully isolated parser state and zero bleed.
    let (sse_tx, sse_rx) = mpsc::unbounded_channel::<String>();
    tokio::spawn(async move {
        let mut parser: Option<Dsv41StreamParser> = None;
        let mut lead_buf = String::new();
        let mut emitted_role = false;
        let mut saw_tool_call = false;
        let mut chunk_buf = Vec::new();

        const THINK_OPEN: &str = "<think>";

        let ensure_and_feed = |piece: &str,
                               parser: &mut Option<Dsv41StreamParser>,
                               lead_buf: &mut String,
                               emitted_role: &mut bool,
                               saw_tool_call: &mut bool,
                               chunk_buf: &mut Vec<String>| {
            if let Some(p) = parser.as_mut() {
                for ev in p.feed(piece) {
                    emit_parse_event_chunks(
                        ev,
                        &req_id,
                        created,
                        &model,
                        emitted_role,
                        saw_tool_call,
                        chunk_buf,
                    );
                }
                return;
            }
            lead_buf.push_str(piece);
            if lead_buf.len() < THINK_OPEN.len() && THINK_OPEN.starts_with(lead_buf.as_str()) {
                return;
            }
            let buf_taken = std::mem::take(lead_buf);
            let (stripped, had_think) = strip_leading_think_tag(&buf_taken);
            let mut p = Dsv41StreamParser::new(thinking_hint || had_think, true);
            for ev in p.feed(stripped) {
                emit_parse_event_chunks(
                    ev,
                    &req_id,
                    created,
                    &model,
                    emitted_role,
                    saw_tool_call,
                    chunk_buf,
                );
            }
            *parser = Some(p);
        };

        while let Some(ev) = rx.recv().await {
            match ev {
                Dsv41EngineEvent::Token(piece) => {
                    chunk_buf.clear();
                    ensure_and_feed(
                        &piece,
                        &mut parser,
                        &mut lead_buf,
                        &mut emitted_role,
                        &mut saw_tool_call,
                        &mut chunk_buf,
                    );
                    for c in chunk_buf.drain(..) {
                        if sse_tx.send(c).is_err() {
                            return;
                        }
                    }
                }
                Dsv41EngineEvent::Done {
                    mut finish_reason,
                    prompt_tokens,
                    completion_tokens,
                    decode_tps,
                    session_id,
                } => {
                    chunk_buf.clear();
                    if parser.is_none() && !lead_buf.is_empty() {
                        let buf_taken = std::mem::take(&mut lead_buf);
                        let (stripped, had_think) = strip_leading_think_tag(&buf_taken);
                        let mut p = Dsv41StreamParser::new(thinking_hint || had_think, true);
                        for pev in p.feed(stripped) {
                            emit_parse_event_chunks(
                                pev,
                                &req_id,
                                created,
                                &model,
                                &mut emitted_role,
                                &mut saw_tool_call,
                                &mut chunk_buf,
                            );
                        }
                        parser = Some(p);
                    }
                    if let Some(mut p) = parser.take() {
                        for pev in p.finish() {
                            emit_parse_event_chunks(
                                pev,
                                &req_id,
                                created,
                                &model,
                                &mut emitted_role,
                                &mut saw_tool_call,
                                &mut chunk_buf,
                            );
                        }
                    }
                    for c in chunk_buf.drain(..) {
                        if sse_tx.send(c).is_err() {
                            return;
                        }
                    }
                    if saw_tool_call && finish_reason == "stop" {
                        finish_reason = "tool_calls".to_string();
                    }
                    let final_delta = if !emitted_role {
                        json!({ "role": "assistant" })
                    } else {
                        json!({})
                    };
                    let _ = sse_tx.send(sse_chunk_json(
                        &req_id,
                        created,
                        &model,
                        final_delta,
                        Some(&finish_reason),
                    ));
                    if include_usage {
                        let _ = sse_tx.send(sse_usage_chunk_json(
                            &req_id,
                            created,
                            &model,
                            json!({
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": completion_tokens,
                                "total_tokens": prompt_tokens + completion_tokens,
                                "dsv41_decode_tps": decode_tps,
                                "dsv41_session_id": session_id,
                            }),
                        ));
                    }
                    let _ = sse_tx.send("[DONE]".to_string());
                    return;
                }
                Dsv41EngineEvent::Error(err) => {
                    let _ = sse_tx.send(
                        json!({ "error": { "message": err, "type": "server_error" } }).to_string(),
                    );
                    let _ = sse_tx.send("[DONE]".to_string());
                    return;
                }
            }
        }
        let _ = sse_tx.send("[DONE]".to_string());
    });

    sse_stream_response(sse_rx)
}

pub async fn serve_dsv41_standalone(
    model_path: &Path,
    cfg: Dsv41ServeConfig,
    bind: &str,
    security_gate: Arc<TirSecurityGate>,
) -> Result<()> {
    let engine = Arc::new(LiveDsv41Engine::load(model_path, &cfg)?);
    let t = engine.telemetry();
    println!(
        "Barbatos DeepSeek-V4.1-Flash ready: {} ({} concurrent slots x {} ctx, moe_mode={}, hot VRAM experts={}, cold RAM experts={}, ring={} MiB, vram_reserve={} MiB)",
        t.model,
        t.max_slots,
        t.max_ctx,
        t.moe_mode,
        t.hot_vram_experts,
        t.cold_ram_experts,
        cfg.ring_mib,
        cfg.vram_reserve_mib,
    );
    let app = build_dsv41_router_with_gate(engine, security_gate);
    let listener = tokio::net::TcpListener::bind(bind)
        .await
        .with_context(|| format!("binding DeepSeek-V4.1 server on {bind}"))?;
    println!("Listening on http://{bind}");
    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(shutdown_signal())
    .await?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Unit Tests (CPU-only, including 8 concurrent streaming HTTP sessions)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use barbatos_loader::dsv41_tokenizer::{
        dsv41_calls_end, dsv41_calls_start, dsv41_invoke_end, dsv41_invoke_start_prefix,
        dsv41_parameter_end, dsv41_parameter_start_prefix,
    };
    use barbatos_loader::TokenizerAssets;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    fn make_test_tokenizer() -> DeepSeek41Tokenizer {
        // GPT-2 byte-level BPE mapping for all 256 bytes.
        let mut bs: Vec<u8> = (b'!'..=b'~')
            .chain(0xa1u8..=0xacu8)
            .chain(0xaeu8..=0xffu8)
            .collect();
        let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
        let mut n = 0u32;
        for b in 0u8..=255u8 {
            if !bs.contains(&b) {
                bs.push(b);
                cs.push(256 + n);
                n += 1;
            }
        }
        let mut vocab = serde_json::Map::new();
        for (&b, &c) in bs.iter().zip(cs.iter()) {
            vocab.insert(char::from_u32(c).unwrap().to_string(), json!(b as u64));
        }
        let specials: &[(&str, u32)] = &[
            ("<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}>", 260),
            ("<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>", 261),
            ("<\u{ff5c}System\u{ff5c}>", 262),
            ("<\u{ff5c}User\u{ff5c}>", 263),
            ("<\u{ff5c}Assistant\u{ff5c}>", 264),
            ("<\u{ff5c}LatestReminder\u{ff5c}>", 265),
            ("<\u{ff5c}deepseek_image\u{ff5c}>", 266),
        ];
        for &(sp, id) in specials {
            vocab.insert(sp.to_string(), json!(id));
        }
        let mut token_types = vec![1i32; 270];
        for &(_, id) in specials {
            token_types[id as usize] = 3;
        }
        let assets = TokenizerAssets {
            tokenizer_json: "{}".to_string(),
            vocab_json: Value::Object(vocab).to_string(),
            merges_txt: "#version: 0.2\n".to_string(),
            token_type_json: Some(serde_json::to_string(&token_types).unwrap()),
            chat_template_jinja: String::new(),
            tiktoken_model: None,
            tokenizer_config_json: None,
        };
        DeepSeek41Tokenizer::from_assets(&assets).expect("synthetic tokenizer")
    }

    struct MockMultiSessionEngine {
        tokenizer: DeepSeek41Tokenizer,
        next_sid: AtomicUsize,
        active: AtomicUsize,
        completed: AtomicU64,
    }

    impl MockMultiSessionEngine {
        fn new() -> Self {
            Self {
                tokenizer: make_test_tokenizer(),
                next_sid: AtomicUsize::new(0),
                active: AtomicUsize::new(0),
                completed: AtomicU64::new(0),
            }
        }
    }

    impl Dsv41SessionEngine for MockMultiSessionEngine {
        fn model_id(&self) -> &str {
            "deepseek-v4.1-flash-1214-mock"
        }

        fn max_ctx(&self) -> usize {
            131_072
        }

        fn tokenizer(&self) -> &DeepSeek41Tokenizer {
            &self.tokenizer
        }

        fn telemetry(&self) -> Dsv41TelemetrySnapshot {
            Dsv41TelemetrySnapshot {
                ok: true,
                model: self.model_id().to_string(),
                active_sessions: self.active.load(Ordering::Relaxed),
                max_slots: 16,
                max_ctx: 131_072,
                moe_mode: "staged".to_string(),
                prompt_skip_steps: 7,
                hot_vram_experts: 11_760,
                cold_ram_experts: 3_600,
                pcie_deduped_misses: 42,
                engram_direct_rows: 1024,
                engram_l1_cache_hits: 512,
                completed_turns: self.completed.load(Ordering::Relaxed),
                total_decode_tokens: 256,
                agg_decode_tps: 210.0,
                dspark_loaded: false,
                dspark_draft_rounds: 0,
                dspark_mean_accept: 0.0,
                dspark_auto_off_steps: 0,
                dspark_v2: false,
                dspark_mode: "off".to_string(),
                dspark_gate_enabled: false,
                dspark_auto_off: false,
                dspark_accepted_prefix_tokens: 0,
                dspark_drafted_tokens: 0,
                dspark_mean_accepted_prefix: 0.0,
                dspark_mean_committed_tokens: 0.0,
                dspark_mean_accept_per_window: 0.0,
                dspark_pos_accept: [0; 5],
                dspark_pos_attempt: [0; 5],
                dspark_rounds_by_k: [0; 5],
                dspark_rolling_accept0: 0.0,
                dspark_committed_per_round: 0.0,
                dspark_guard: false,
                dspark_last_k: 0,
                dspark_last_batch: 0,
                dspark_window_reset_count: 0,
                dspark_prefill_inject_chunks: 0,
                dspark_recent_committed_64: Vec::new(),
                dspark_recent_accept_64: Vec::new(),
                dspark_recent_committed_256: Vec::new(),
                dspark_recent_accept_256: Vec::new(),
            }
        }

        fn reset_dspark_phase(&self) -> bool {
            true
        }

        fn submit(
            &self,
            req: Dsv41EngineRequest,
        ) -> Result<mpsc::UnboundedReceiver<Dsv41EngineEvent>> {
            let sid = self.next_sid.fetch_add(1, Ordering::Relaxed);
            self.active.fetch_add(1, Ordering::Relaxed);
            let prompt_len = req.prompt_tokens.len();
            // Decode prompt to extract caller marker (`S0`..`S7`) so test proves zero cross-session bleed.
            let decoded = self.tokenizer.decode(
                &req.prompt_tokens
                    .iter()
                    .map(|&t| t as u32)
                    .collect::<Vec<_>>(),
                false,
            );
            let tag = (0..16)
                .find_map(|i| {
                    let needle = format!("SESS{i:02}");
                    decoded.contains(&needle).then_some(needle)
                })
                .unwrap_or_else(|| format!("SESS{sid:02}"));

            let full_output = format!(
                "<think>plan for {tag}</think>Running tools for {tag}.{cs}{is} name=\"read_file\">{ps} name=\"path\" string=\"true\">/tmp/{tag}.txt{pe}{ie}{is} name=\"calc\">{ps} name=\"n\" string=\"false\">{sid}{pe}{ie}{ce}",
                cs = dsv41_calls_start(),
                ce = dsv41_calls_end(),
                is = dsv41_invoke_start_prefix(),
                ie = dsv41_invoke_end(),
                ps = dsv41_parameter_start_prefix(),
                pe = dsv41_parameter_end(),
            );

            let (tx, rx) = mpsc::unbounded_channel();
            tokio::spawn(async move {
                // Split into tiny 3-char chunks with slight jitter so 8 concurrent sessions interleave heavily.
                let chars: Vec<char> = full_output.chars().collect();
                for chunk in chars.chunks(3) {
                    let piece: String = chunk.iter().collect();
                    if tx.send(Dsv41EngineEvent::Token(piece)).is_err() {
                        return;
                    }
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
                let _ = tx.send(Dsv41EngineEvent::Done {
                    finish_reason: "stop".to_string(),
                    prompt_tokens: prompt_len,
                    completion_tokens: chars.len(),
                    decode_tps: 95.0,
                    session_id: sid,
                });
            });
            self.active.fetch_sub(1, Ordering::Relaxed);
            self.completed.fetch_add(1, Ordering::Relaxed);
            Ok(rx)
        }
    }

    async fn http_post_raw(addr: std::net::SocketAddr, path: &str, body: &str) -> String {
        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        let req = format!(
            "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        stream.write_all(req.as_bytes()).await.unwrap();
        let mut resp = Vec::new();
        stream.read_to_end(&mut resp).await.unwrap();
        String::from_utf8(resp).unwrap()
    }

    fn strip_http_headers_and_unchunk(raw: &str) -> (u16, String) {
        let (head, body) = raw.split_once("\r\n\r\n").expect("valid HTTP response");
        let status: u16 = head
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        if head
            .to_ascii_lowercase()
            .contains("transfer-encoding: chunked")
        {
            let mut out = String::new();
            let mut rest = body;
            while let Some((sz_line, after)) = rest.split_once("\r\n") {
                let sz = usize::from_str_radix(sz_line.trim(), 16).unwrap_or(0);
                if sz == 0 {
                    break;
                }
                out.push_str(&after[..sz]);
                rest = &after[sz + 2..];
            }
            (status, out)
        } else {
            (status, body.to_string())
        }
    }

    #[test]
    fn request_translator_maps_effort_tools_and_defaults() {
        let tok = make_test_tokenizer();
        let req: Dsv41ChatRequest = serde_json::from_value(json!({
            "messages": [{ "role": "user", "content": "Hello" }],
            "reasoning_effort": "low",
            "tools": [{
                "type": "function",
                "function": { "name": "ping", "parameters": { "type": "object" } }
            }]
        }))
        .unwrap();
        let (ereq, opts) = translate_chat_request(&req, &tok, 131_072).unwrap();
        assert_eq!(opts.reasoning_effort, "low");
        assert!(ereq.thinking);
        assert_eq!(ereq.sampling.temperature, 1.0);
        assert_eq!(ereq.sampling.top_p, 1.0);
        assert!(!ereq.prompt_tokens.is_empty());
    }

    #[tokio::test]
    async fn non_stream_chat_completion_parses_reasoning_and_parallel_tools() {
        let engine = Arc::new(MockMultiSessionEngine::new());
        let app = build_dsv41_router(engine);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let body = json!({
            "messages": [{ "role": "user", "content": "Run SESS07" }],
            "stream": false
        })
        .to_string();
        let raw = http_post_raw(addr, "/v1/chat/completions", &body).await;
        let (status, payload) = strip_http_headers_and_unchunk(&raw);
        assert_eq!(status, 200);
        let v: Value = serde_json::from_str(&payload).unwrap();
        let choice = &v["choices"][0];
        assert_eq!(choice["finish_reason"], "tool_calls");
        assert_eq!(choice["message"]["reasoning_content"], "plan for SESS07");
        assert_eq!(choice["message"]["content"], "Running tools for SESS07.");
        let tcs = choice["message"]["tool_calls"].as_array().unwrap();
        assert_eq!(tcs.len(), 2);
        assert_eq!(tcs[0]["function"]["name"], "read_file");
        assert_eq!(tcs[1]["function"]["name"], "calc");
        let a0: Value =
            serde_json::from_str(tcs[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(a0["path"], "/tmp/SESS07.txt");

        srv.abort();
    }

    #[tokio::test]
    async fn eight_concurrent_streaming_sessions_interleaved_thinking_and_parallel_tools() {
        let engine = Arc::new(MockMultiSessionEngine::new());
        let app = build_dsv41_router(engine);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let mut handles = Vec::new();
        for idx in 0..8usize {
            let tag = format!("SESS{idx:02}");
            handles.push(tokio::spawn(async move {
                let body = json!({
                    "messages": [{ "role": "user", "content": format!("Task {tag}") }],
                    "stream": true,
                    "stream_options": { "include_usage": true }
                })
                .to_string();
                let raw = http_post_raw(addr, "/v1/chat/completions", &body).await;
                let (status, sse_body) = strip_http_headers_and_unchunk(&raw);
                assert_eq!(status, 200, "session {tag} HTTP status");

                let mut reasoning = String::new();
                let mut content = String::new();
                let mut tc_names: HashMap<usize, String> = HashMap::new();
                let mut tc_args: HashMap<usize, String> = HashMap::new();
                let mut finish_reason = String::new();
                let mut saw_done = false;
                let mut saw_usage = false;

                for line in sse_body.lines() {
                    let Some(data) = line.strip_prefix("data: ") else {
                        continue;
                    };
                    if data == "[DONE]" {
                        saw_done = true;
                        continue;
                    }
                    let chunk: Value = serde_json::from_str(data)
                        .unwrap_or_else(|e| panic!("bad SSE JSON for {tag}: {e} ({data})"));
                    if chunk.get("usage").is_some() {
                        saw_usage = true;
                    }
                    if let Some(choices) = chunk["choices"].as_array() {
                        if let Some(c0) = choices.first() {
                            if let Some(fr) = c0["finish_reason"].as_str() {
                                finish_reason = fr.to_string();
                            }
                            let delta = &c0["delta"];
                            if let Some(r) = delta["reasoning_content"].as_str() {
                                reasoning.push_str(r);
                            }
                            if let Some(c) = delta["content"].as_str() {
                                content.push_str(c);
                            }
                            if let Some(tcs) = delta["tool_calls"].as_array() {
                                for tc in tcs {
                                    let ti = tc["index"].as_u64().unwrap() as usize;
                                    if let Some(name) = tc["function"]["name"].as_str() {
                                        tc_names.insert(ti, name.to_string());
                                    }
                                    if let Some(arg) = tc["function"]["arguments"].as_str() {
                                        tc_args.entry(ti).or_default().push_str(arg);
                                    }
                                }
                            }
                        }
                    }
                }

                assert!(saw_done, "{tag} missing [DONE]");
                assert!(saw_usage, "{tag} missing usage chunk");
                assert_eq!(finish_reason, "tool_calls", "{tag} finish_reason");
                assert_eq!(
                    reasoning,
                    format!("plan for {tag}"),
                    "{tag} reasoning bleed"
                );
                assert_eq!(
                    content,
                    format!("Running tools for {tag}."),
                    "{tag} content bleed"
                );
                assert_eq!(tc_names.len(), 2, "{tag} expected 2 parallel tool calls");
                assert_eq!(tc_names.get(&0).map(String::as_str), Some("read_file"));
                assert_eq!(tc_names.get(&1).map(String::as_str), Some("calc"));
                let a0: Value = serde_json::from_str(tc_args.get(&0).unwrap()).unwrap();
                assert_eq!(a0["path"], format!("/tmp/{tag}.txt"));
                let a1: Value = serde_json::from_str(tc_args.get(&1).unwrap()).unwrap();
                assert!(a1["n"].is_number());
            }));
        }

        for h in handles {
            h.await.unwrap();
        }
        srv.abort();
    }

    #[test]
    fn moe_mode_defaults_to_staged_and_accepts_grouped_zerocopy() {
        let cfg = Dsv41ServeConfig::default();
        assert_eq!(cfg.moe_mode, "staged");
        assert_eq!(cfg.vram_reserve_mib, 3072);
        assert_eq!(
            normalize_moe_mode("grouped_zerocopy"),
            Some("grouped_zerocopy")
        );
        assert_eq!(normalize_moe_mode(" staged "), Some("staged"));
        assert_eq!(normalize_moe_mode("STAGED"), Some("staged"));
        assert_eq!(normalize_moe_mode("bogus"), None);
        assert_eq!(normalize_moe_mode(""), None);
    }

    fn test_geometry_for_config() -> DeepSeek41ModelGeometry {
        let mut ratios = Vec::with_capacity(40);
        ratios.extend_from_slice(&[0u8, 0]);
        ratios.extend(std::iter::repeat(2u8).take(18));
        ratios.extend(std::iter::repeat(1u8).take(20));
        DeepSeek41ModelGeometry {
            model_name: "test".to_string(),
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
            engram_num_embeddings: vec![100, 100],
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

    #[test]
    fn wide_slots_and_prefill_chunk_config() {
        let geom = test_geometry_for_config();
        let mut cfg = Dsv41ServeConfig::default();
        assert_eq!(cfg.prefill_chunk_rows, DSV41_DEFAULT_PREFILL_CHUNK);
        assert_eq!(cfg.resolved_prefill_chunk_rows(), 128);

        // 32 @ 128K and 64 @ 64K resolve cleanly; 64 is the clamp.
        cfg.max_slots = 32;
        cfg.max_ctx = 131_072;
        assert_eq!(cfg.resolved_slots(&geom), 32);
        cfg.max_slots = 64;
        cfg.max_ctx = 65_536;
        assert_eq!(cfg.resolved_slots(&geom), 64);
        cfg.max_slots = 100;
        assert_eq!(cfg.resolved_slots(&geom), DSV41_MAX_SLOTS);

        // Prefill chunk accepts 128/256 and clamps to 1..=256.
        assert_eq!(parse_prefill_chunk("256"), Some(256));
        cfg.prefill_chunk_rows = 256;
        assert_eq!(cfg.resolved_prefill_chunk_rows(), 256);
        cfg.prefill_chunk_rows = 512;
        assert_eq!(cfg.resolved_prefill_chunk_rows(), DSV41_MAX_ROWS);
        cfg.prefill_chunk_rows = 0;
        assert_eq!(cfg.resolved_prefill_chunk_rows(), 1);
    }

    #[tokio::test]
    async fn telemetry_exposes_moe_mode_and_prompt_skip_steps_with_control_auth() {
        let engine = Arc::new(MockMultiSessionEngine::new());
        let gate = Arc::new(TirSecurityGate::from_token(
            "test-dsv41-control-secret-32b!!",
        ));
        let app = build_dsv41_router_with_gate(engine, gate);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(
                listener,
                app.into_make_service_with_connect_info::<SocketAddr>(),
            )
            .await;
        });

        // Unauthenticated requests to control endpoints must be denied (403).
        {
            let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
            let req = "GET /v1/telemetry HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
            stream.write_all(req.as_bytes()).await.unwrap();
            let mut resp = Vec::new();
            stream.read_to_end(&mut resp).await.unwrap();
            let (status, _) = strip_http_headers_and_unchunk(&String::from_utf8(resp).unwrap());
            assert_eq!(status, 403);
        }
        {
            let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
            let req = "POST /v1/dspark/reset HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            stream.write_all(req.as_bytes()).await.unwrap();
            let mut resp = Vec::new();
            stream.read_to_end(&mut resp).await.unwrap();
            let (status, _) = strip_http_headers_and_unchunk(&String::from_utf8(resp).unwrap());
            assert_eq!(status, 403);
        }

        // Authenticated request with valid kernel token succeeds.
        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        let req = "GET /v1/telemetry HTTP/1.1\r\nHost: localhost\r\nX-Basalt-Kernel-Token: test-dsv41-control-secret-32b!!\r\nConnection: close\r\n\r\n";
        stream.write_all(req.as_bytes()).await.unwrap();
        let mut resp = Vec::new();
        stream.read_to_end(&mut resp).await.unwrap();
        let raw = String::from_utf8(resp).unwrap();
        let (status, payload) = strip_http_headers_and_unchunk(&raw);
        assert_eq!(status, 200);
        let v: Value = serde_json::from_str(&payload).unwrap();
        assert_eq!(v["moe_mode"], "staged");
        assert_eq!(v["prompt_skip_steps"], 7);
        srv.abort();
    }

    #[test]
    fn stop_filter_holds_partial_prefix_and_never_leaks_stop_sequence() {
        let stops = vec!["</tool>".to_string(), "STOP!".to_string()];
        let mut pending = String::new();
        let mut emitted = String::new();
        let mut hit = false;
        for piece in ["hello ", "</to", "ol>tail"] {
            let (out, matched) = filter_dsv41_stop_piece(&mut pending, piece, &stops);
            emitted.push_str(&out);
            if matched {
                hit = true;
                break;
            }
        }
        assert!(hit);
        assert_eq!(emitted, "hello ");
        assert!(pending.is_empty());

        // False-alarm partial prefix flushes cleanly once disambiguated.
        let mut pending2 = String::new();
        let (o1, m1) = filter_dsv41_stop_piece(&mut pending2, "abc ST", &stops);
        assert!(!m1);
        assert_eq!(o1, "abc ");
        assert_eq!(pending2, "ST");
        let (o2, m2) = filter_dsv41_stop_piece(&mut pending2, "AR", &stops);
        assert!(!m2);
        assert_eq!(o2, "STAR");
        assert!(pending2.is_empty());
    }
}
