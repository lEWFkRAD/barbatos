//! Unified `BarbatosEngine` cognitive runtime:
//! Combines `Inkling2Executor` (SM120 CUDA + CUDA Graph decode + GPU argmax + LoopCD)
//! + `KvManager` (Split-State Paged CoW KV + Radix Prefix Tree + Cross-Loop ResidualQuant + 3-Tier)
//! + `ExpertOverlayRegistry` (Zero-Restart Surgical MoE RSI)
//! + `TirSessionFsm` / `TirWorkerClient` (Native In-Loop TIR + Real CoW `fork_think` GPU branches)
//! + DFlash2 Block-8 multi-token speculative verification + Session Prefix Cache.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{anyhow, Result};
use barbatos_cuda_sys::{CudaStream, DeviceBuf, GpuInfo, BarbatosKvEncoding, BARBATOS_PAGE_TOKENS};
use barbatos_kv::{KvConfig, KvManager, KvSnapshot, KvTelemetry, PageEncoding, PageId, PageTier};
use barbatos_loader::{
    BasaltContainer, ChatMessage, ChatTemplateOptions, InklingTokenizer, ModelPack,
};
use barbatos_rsi::{
    DeltaBundle, ExpertOverlayRegistry, OverlayHandle, OverlayId, OverlayInfo, BASE_OVERLAY_ID,
    NUM_LAYERS,
};
use barbatos_tir::{
    format_hop_marker, format_inkling2_tool_result, Inkling2StreamEvent, Inkling2StreamParser,
    KvAction, PassOutcome, Tier0Engine, TirDispatchDecision, TirMode, TirSecurityGate,
    TirSessionConfig, TirSessionFsm, TirWorkerClient, TirWorkerConfig, ToolCall,
};
use parking_lot::{Mutex, RwLock};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::{mpsc, oneshot, Notify, Semaphore};

use crate::dflash2::{Dflash2Runtime, Dflash2Weights, SpeculationStats, DF2_MAX_DRAFTS};
use crate::dual_motor::Qwen4PeerRuntime;
use crate::executor::{
    sample_token_filtered, BatchDecodeItem, Inkling2Executor, LoopScheduleMode,
    MicroSlotTables, PagedKvArenaGpu, SlotMicroGpu, MAX_BATCH_DECODE,
};
use crate::weights::Inkling2Weights;

#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub model_path: PathBuf,
    pub device_id: i32,
    pub max_context_tokens: usize,
    pub gpu_kv_pages: usize,
    pub ram_kv_pages: usize,
    pub nvme_kv_pages: usize,
    pub nvme_slab_path: Option<PathBuf>,
    pub micro_state_slots: usize,
    pub tir_worker_socket: Option<PathBuf>,
    pub tir_kernel_token_file: Option<PathBuf>,
    pub auto_residual_compact: bool,
    pub hot_window_pages: usize,
    pub load_dflash2: bool,
    /// Optional explicit SWA ring capacity override (e.g. `Some(2048)` in Dual-Motor mode reclaims 9.37 GiB VRAM!).
    pub dual_motor_swa_cap: Option<usize>,
}

impl EngineConfig {
    pub fn default_for_model(model_path: PathBuf) -> Self {
        Self {
            model_path,
            device_id: 0,
            max_context_tokens: 262144,
            gpu_kv_pages: 20480, // 327,680 tokens FP8 (5.0 GiB FP8 + 720 MiB Res2 -> fits full 262K ctx + 64K warm tabs!)
            ram_kv_pages: 0,     // external_gpu_arena=true: avoids 2.15 GiB unused host RAM + dummy-zero spills
            nvme_kv_pages: 0,    // external_gpu_arena=true: avoids 4.3 GiB unused NVMe slab writes
            nvme_slab_path: None,
            micro_state_slots: 20, // 16 active concurrent turns + 4 reserve for TIR rollback / fork_think
            tir_worker_socket: None,
            tir_kernel_token_file: None,
            auto_residual_compact: true,
            hot_window_pages: 16,
            load_dflash2: false,
            dual_motor_swa_cap: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnPriority {
    #[default]
    Interactive,
    Background,
}

#[derive(Debug, Clone)]
pub struct ChatTurnRequest {
    pub messages: Vec<ChatMessage>,
    pub tools: Vec<Value>,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: Option<f32>,
    pub top_k: Option<i32>,
    pub min_p: Option<f32>,
    pub reasoning_effort: String,
    pub reasoning_budget_tokens: Option<usize>,
    pub tir_mode: TirMode,
    pub tier1_authorized: bool,
    pub cwd: Option<String>,
    pub scope: String,
    pub session_id: Option<String>,
    pub overlay_tag: Option<String>,
    pub loop_mode: LoopScheduleMode,
    pub priority: TurnPriority,
    pub tir_readonly: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum EngineEvent {
    ReasoningDelta(String),
    ContentDelta(String),
    ToolCall(Value),
    Usage {
        prompt_tokens: usize,
        completion_tokens: usize,
        cached_prompt_tokens: usize,
        decode_tps: f64,
        tir_hops: usize,
        kv_rollbacks: usize,
        kv_folds: usize,
        loop_passes: usize,
        overlay_id: u32,
        loop_mode: String,
    },
    Done {
        finish_reason: String,
    },
}

const MAX_WARM_SESSIONS: usize = 6;
const PREFILL_SLICE_TOKENS: usize = 128;
const PREFILL_SLICE_TOKENS_SOLO: usize = 3584;
const DF2_PREFILL_TAIL_TOKENS: usize = 512;

fn fnv1a_tokens(tokens: &[u32]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &t in tokens {
        h ^= t as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn find_system_prefix_end(prompt_ids: &[u32], sys_tok: Option<u32>, end_msg_tok: Option<u32>, user_tok: Option<u32>) -> Option<usize> {
    let (Some(st), Some(et)) = (sys_tok, end_msg_tok) else {
        return None;
    };
    let search_limit = user_tok
        .and_then(|ut| prompt_ids.iter().position(|&t| t == ut))
        .unwrap_or(prompt_ids.len());
    let mut best: Option<usize> = None;
    let mut i = 0usize;
    while i < search_limit {
        if prompt_ids[i] == st {
            if let Some(rel_e) = prompt_ids[i + 1..search_limit].iter().position(|&t| t == et) {
                let end_idx = i + 1 + rel_e + 1;
                if end_idx >= 64 && end_idx + 4 < prompt_ids.len() {
                    best = Some(end_idx);
                }
                i = end_idx;
                continue;
            }
        }
        i += 1;
    }
    best
}

/// Shared slot lease: frees `slot_id` only after both the owning turn AND every in-flight
/// `PendingDecode` batch entry referencing this slot have dropped (after GPU stream sync).
struct SlotLease {
    kv: Arc<KvManager>,
    slot_id: u64,
    keep: AtomicBool,
}

impl SlotLease {
    fn new(kv: Arc<KvManager>, slot_id: u64) -> Arc<Self> {
        Arc::new(Self {
            kv,
            slot_id,
            keep: AtomicBool::new(false),
        })
    }

    fn mark_kept(&self) {
        self.keep.store(true, Ordering::Release);
    }
}

impl Drop for SlotLease {
    fn drop(&mut self) {
        if !self.keep.load(Ordering::Acquire) {
            let _ = self.kv.free_slot(self.slot_id);
        }
    }
}

/// RAII guard for a CoW-forked slot during GPU micro-state / DFlash2 copy setup.
struct ForkSlotGuard<'a> {
    kv: &'a KvManager,
    slot_id: u64,
    armed: bool,
}

impl<'a> ForkSlotGuard<'a> {
    fn new(kv: &'a KvManager, slot_id: u64) -> Self {
        Self {
            kv,
            slot_id,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for ForkSlotGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let _ = self.kv.free_slot(self.slot_id);
        }
    }
}

/// RAII guard for a TIR `KvSnapshot` so errors or async cancellation never leak snapshot micro-states or KV refs.
struct SnapshotGuard {
    kv: Arc<KvManager>,
    snap: Option<KvSnapshot>,
}

impl SnapshotGuard {
    fn new(kv: Arc<KvManager>, snap: Option<KvSnapshot>) -> Self {
        Self { kv, snap }
    }

    fn as_ref(&self) -> Option<&KvSnapshot> {
        self.snap.as_ref()
    }

    fn replace(&mut self, new_snap: Option<KvSnapshot>) {
        if let Some(old) = self.snap.take() {
            let _ = self.kv.release_snapshot(old);
        }
        self.snap = new_snap;
    }

    fn take(&mut self) -> Option<KvSnapshot> {
        self.snap.take()
    }

    fn clear(&mut self) {
        self.replace(None);
    }
}

impl Drop for SnapshotGuard {
    fn drop(&mut self) {
        if let Some(s) = self.snap.take() {
            let _ = self.kv.release_snapshot(s);
        }
    }
}

/// RAII guard for pages reserved by `KvManager::begin_spec_verify`.
/// Calls `KvManager::abort_spec_verify` on drop unless taken by `commit_spec_verify`.
struct SpecReserveGuard {
    kv: Arc<KvManager>,
    pages: Vec<PageId>,
}

impl SpecReserveGuard {
    fn new(kv: Arc<KvManager>, pages: Vec<PageId>) -> Self {
        Self { kv, pages }
    }

    fn take(&mut self) -> Vec<PageId> {
        std::mem::take(&mut self.pages)
    }
}

impl Drop for SpecReserveGuard {
    fn drop(&mut self) {
        if !self.pages.is_empty() {
            self.kv.abort_spec_verify(&self.pages);
        }
    }
}

/// Cached multi-turn session state (keeps both paged full KV + SWA/conv micro-state hot across Modesty turns!).
struct CachedSession {
    slot_id: u64,
    micro_idx: usize,
    overlay_id: OverlayId,
    _overlay_handle: Arc<OverlayHandle>,
    _overlay_table: Option<Arc<Vec<DeviceBuf>>>,
    tokens: Vec<u32>,
    is_background: bool,
}

struct BatchDecodeReply {
    accepted_drafts: Vec<u32>,
    next_token: u32,
}

struct PendingDecode {
    slot_id: u64,
    _slot_lease: Arc<SlotLease>,
    token: u32,
    pos: usize,
    micro_idx: usize,
    rem_tokens: usize,
    temperature: f32,
    top_k: i32,
    top_p: f32,
    min_p: f32,
    overlay_id: OverlayId,
    _overlay_handle: Arc<OverlayHandle>,
    overlay_table: Option<Arc<Vec<DeviceBuf>>>,
    loop_mode: LoopScheduleMode,
    reply: oneshot::Sender<std::result::Result<BatchDecodeReply, String>>,
}

#[derive(Default)]
struct BatchQueueState {
    queue: VecDeque<PendingDecode>,
    leader_active: bool,
}

#[derive(Default)]
struct BatchPerfStats {
    steps: u64,
    tokens: u64,
    max_batch: usize,
    batched_spec_steps: u64,
}

struct GpuRuntime {
    exec: Inkling2Executor,
    arena: PagedKvArenaGpu,
    micro_pool: Vec<SlotMicroGpu>,
    micro_tables: MicroSlotTables,
    overlay_dev_tables: HashMap<OverlayId, Arc<Vec<DeviceBuf>>>,
    /// 4-slot LRU warm multi-turn session cache keyed by `X-Basalt-Session` (instant TTFT across multi-tab Modesty!)
    warm_sessions: VecDeque<(String, CachedSession)>,
    spec_stats: SpeculationStats,
    batch_stats: BatchPerfStats,
    dflash2: Option<Dflash2Runtime>,
}

pub struct BarbatosEngine {
    pub gpu_info: GpuInfo,
    pub model_name: String,
    pub model_sha256: String,
    pub loop_config_desc: String,
    pub quantization_desc: String,
    pub base_loop_passes: usize,
    pub max_context_tokens: usize,
    pub max_active_slots: usize,
    micro_swa_cap: usize,
    sliding_window: usize,
    pub tokenizer: Arc<InklingTokenizer>,
    pub kv: Arc<KvManager>,
    pub rsi: Arc<ExpertOverlayRegistry>,
    pub security_gate: Arc<TirSecurityGate>,
    pub worker_client: Option<Arc<TirWorkerClient>>,
    pub auto_residual_compact: bool,
    pub hot_window_pages: usize,
    dflash2_loaded: bool,
    slot_semaphore: Arc<Semaphore>,
    active_turns: AtomicUsize,
    interactive_turns: AtomicUsize,
    prefilling_turns: AtomicUsize,
    decoding_turns: AtomicUsize,
    batch_state: Mutex<BatchQueueState>,
    batch_notify: Notify,
    prefill_done_notify: Notify,
    gpu: Mutex<GpuRuntime>,
    /// Non-blocking snapshot of GPU perf stats so `/v1/status` never stalls Tokio threads on `gpu.lock()`.
    perf_stats_cache: Mutex<serde_json::Value>,
    /// Optional Dual-Motor Motor B (Looped Qwen4-35B-A3B) resident in the same Barbatos process.
    peer_qwen4: RwLock<Option<Arc<Qwen4PeerRuntime>>>,
}

impl BarbatosEngine {
    pub fn load(cfg: EngineConfig) -> Result<Arc<Self>> {
        let gpu_info = barbatos_cuda_sys::init_device(cfg.device_id)?;
        let stream = CudaStream::new()?;
        let pack = BasaltContainer::open(&cfg.model_path)?;
        let tokenizer = Arc::new(InklingTokenizer::from_assets(&pack.tokenizer_assets()?)?);
        let weights = Inkling2Weights::load_from_pack(&pack, &stream)?;
        let g = weights.geo.clone();
        let model_name = g.model_name.clone();
        let model_sha256 = pack
            .sections()
            .get("meta")
            .map(|s| s.sha256_hex())
            .unwrap_or_default();
        let loop_config_desc = format!("core{}-{}/passes{}", g.loop_start, g.loop_end, g.loop_passes);
        let quantization_desc = {
            let l0 = pack.expert_layer(0).map(|l| l.gu_type);
            let l_last = g
                .n_layers
                .checked_sub(1)
                .and_then(|idx| pack.expert_layer(idx))
                .map(|l| l.gu_type);
            match (l0, l_last) {
                (Some(a), Some(b)) if a != b => "nvfp4+q8_0".to_string(),
                _ => "nvfp4".to_string(),
            }
        };
        let base_loop_passes = g.loop_passes.max(1);

        let mut dflash2 = if cfg.load_dflash2 {
            match Dflash2Weights::load_if_present_with_dir(
                &pack,
                cfg.model_path.parent(),
                &weights,
                &stream,
            )? {
                Some(w) => Some(Dflash2Runtime::new(w, &stream)?),
                None => None,
            }
        } else {
            None
        };
        let dflash2_loaded = dflash2.is_some();

        let mut base_ptrs = [[0u64; 128]; NUM_LAYERS];
        for (l, row) in weights.base_expert_ptrs_host.iter().enumerate().take(NUM_LAYERS) {
            base_ptrs[l] = *row;
        }
        let rsi = Arc::new(ExpertOverlayRegistry::new(base_ptrs));

        let mut arena = PagedKvArenaGpu::alloc(cfg.gpu_kv_pages, cfg.gpu_kv_pages, &stream)?;
        let mut micro_pool = Vec::with_capacity(cfg.micro_state_slots);
        for _ in 0..cfg.micro_state_slots {
            let slot = if let Some(cap) = cfg.dual_motor_swa_cap {
                SlotMicroGpu::alloc_with_window_cap(
                    g.num_swa_visits,
                    g.visits.len(),
                    cap,
                    g.sliding_window,
                    g.n_embd,
                    &stream,
                )?
            } else {
                SlotMicroGpu::alloc(g.num_swa_visits, g.visits.len(), g.sliding_window, g.n_embd, &stream)?
            };
            micro_pool.push(slot);
        }
        let micro_swa_cap = micro_pool
            .first()
            .map(|m| m.swa_cap)
            .unwrap_or_else(|| g.sliding_window.saturating_add(1).next_power_of_two());
        let sliding_window = g.sliding_window;
        let micro_tables = MicroSlotTables::from_pool(&micro_pool, &stream)?;

        let reserve_slots = if cfg.micro_state_slots >= 8 {
            4.min(cfg.micro_state_slots.saturating_sub(1))
        } else {
            2.min(cfg.micro_state_slots.saturating_sub(1))
        };
        let max_active_slots = cfg.micro_state_slots.saturating_sub(reserve_slots).max(1);

        let mut kv_cfg = KvConfig::from_geometry(
            &g,
            cfg.gpu_kv_pages,
            cfg.ram_kv_pages,
            cfg.nvme_kv_pages,
            cfg.micro_state_slots,
            reserve_slots,
        )?;
        kv_cfg.use_cuda = false;
        kv_cfg.external_gpu_arena = true;
        kv_cfg.nvme_slab_path = cfg.nvme_slab_path.clone();
        let kv = Arc::new(KvManager::new(kv_cfg)?);

        let security_gate = if let Some(ref tf) = cfg.tir_kernel_token_file {
            Arc::new(TirSecurityGate::from_token_file(tf)?)
        } else {
            Arc::new(TirSecurityGate::disabled())
        };
        let worker_client = cfg.tir_worker_socket.as_ref().map(|sock| {
            Arc::new(TirWorkerClient::new(TirWorkerConfig::new(sock.clone())))
        });

        let mut exec = Inkling2Executor::new(weights, stream, cfg.max_context_tokens)?;

        // Warm up 1-row & 8-row CUDA Graphs for the first 6 micro-slots (plus batch 2..=4) at startup so
        // cold requests, first-time prefix snapshots, and 4x bursts NEVER pay cudaGraphInstantiate stalls!
        {
            let warm_slots = micro_pool.len().min(6);
            let dummy_pages = [0u32];
            let dummy_encs = [0u8];
            let dummy_win = [1u32; 8];
            for m_idx in 0..warm_slots {
                let _ = exec.decode_step_sampled_graph(
                    1,
                    0,
                    &mut micro_pool[m_idx],
                    &mut arena,
                    &dummy_pages,
                    &dummy_pages,
                    &dummy_encs,
                    None,
                    LoopScheduleMode::Exact,
                    0.0,
                    dflash2.as_mut().map(|df| (df, m_idx)),
                );
                for &k_win in &[2usize, 4, 6, 8] {
                    let _ = exec.verify_window_sampled(
                        &dummy_win[..k_win],
                        0,
                        &mut micro_pool[m_idx],
                        &mut arena,
                        &dummy_pages,
                        &dummy_pages,
                        &dummy_encs,
                        None,
                        LoopScheduleMode::Exact,
                        0.0,
                        dflash2.as_ref(),
                    );
                }
                if let Some(df) = dflash2.as_mut() {
                    df.reset_slot(m_idx);
                }
            }
            for bsz in [2usize, 3, 4, 15, 16] {
                if micro_pool.is_empty() {
                    break;
                }
                let items: Vec<BatchDecodeItem<'_>> = (0..bsz)
                    .map(|i| BatchDecodeItem {
                        token: 1,
                        pos: 0,
                        micro_idx: i % micro_pool.len().min(4),
                        page_ids: &dummy_pages,
                        res2_page_ids: &dummy_pages,
                        page_encodings: &dummy_encs,
                    })
                    .collect();
                let temps = vec![0.0f32; bsz];
                let _ = exec.decode_batch_step(
                    &items,
                    &temps,
                    &micro_tables,
                    &mut arena,
                    None,
                    LoopScheduleMode::Exact,
                    dflash2.as_ref(),
                );
            }
            // Zero warmed micro-state slots so dummy warmup data never leaks into real turns.
            for m_idx in 0..warm_slots {
                let _ = micro_pool[m_idx].zero_all(&exec.stream);
            }
            let _ = exec.stream.sync();
        }

        Ok(Arc::new(Self {
            gpu_info,
            model_name,
            model_sha256,
            loop_config_desc,
            quantization_desc,
            base_loop_passes,
            max_context_tokens: cfg.max_context_tokens,
            max_active_slots,
            micro_swa_cap,
            sliding_window,
            tokenizer,
            kv,
            rsi,
            security_gate,
            worker_client,
            auto_residual_compact: cfg.auto_residual_compact,
            hot_window_pages: cfg.hot_window_pages,
            dflash2_loaded,
            slot_semaphore: Arc::new(Semaphore::new(max_active_slots)),
            active_turns: AtomicUsize::new(0),
            interactive_turns: AtomicUsize::new(0),
            prefilling_turns: AtomicUsize::new(0),
            decoding_turns: AtomicUsize::new(0),
            batch_state: Mutex::new(BatchQueueState::default()),
            batch_notify: Notify::new(),
            prefill_done_notify: Notify::new(),
            gpu: Mutex::new(GpuRuntime {
                exec,
                arena,
                micro_pool,
                micro_tables,
                overlay_dev_tables: HashMap::new(),
                warm_sessions: VecDeque::new(),
                spec_stats: SpeculationStats::default(),
                batch_stats: BatchPerfStats::default(),
                dflash2,
            }),
            perf_stats_cache: Mutex::new(serde_json::json!({
                "active_turns": 0,
                "max_active_slots": max_active_slots,
            })),
            peer_qwen4: RwLock::new(None),
        }))
    }

    /// Attach a co-resident Motor B (Looped Qwen4-35B-A3B) runtime to form Barbatos Twin-Reactor.
    pub fn attach_qwen4_peer(&self, peer: Arc<Qwen4PeerRuntime>) {
        *self.peer_qwen4.write() = Some(peer);
    }

    pub fn qwen4_peer(&self) -> Option<Arc<Qwen4PeerRuntime>> {
        self.peer_qwen4.read().clone()
    }

    /// True live Dual-Motor EVOI Optimal Stopping + `<8 µs` Precision-Weighted UTF-8 Byte-Trie
    /// KL-Barycenter generation across co-resident Inkling 2 Mini (Motor A) and Looped Qwen4-35B-A3B (Motor B).
    /// Confident tokens run strictly on Motor A (`0` Motor B compute); uncertain tokens (`u_t >= theta_hi`)
    /// fuse both motors' Top-64 distributions in shared UTF-8 byte space and record version-pinned journals!
    pub fn run_dual_barycenter_sync(
        &self,
        messages: &[ChatMessage],
        tools: &[serde_json::Value],
        max_tokens: usize,
        reasoning_effort: &str,
        tx: &mpsc::UnboundedSender<EngineEvent>,
    ) -> Result<crate::dual_motor::DualCostLedger> {
        let peer = self
            .qwen4_peer()
            .ok_or_else(|| anyhow!("no co-resident Motor B (Qwen4) attached"))?;

        let opts_a = ChatTemplateOptions {
            reasoning_effort: reasoning_effort.to_string(),
            add_generation_prompt: true,
            preserve_thinking: false,
        };
        let prompt_a = self.tokenizer.render_chat(messages, tools, &opts_a)?;
        let prompt_ids_a = self.tokenizer.render_chat_tokens(messages, tools, &opts_a)?;
        if prompt_ids_a.is_empty() {
            return Err(anyhow!("rendered Motor A prompt produced 0 tokens"));
        }
        if prompt_ids_a.len() >= self.max_context_tokens {
            return Err(anyhow!(
                "Motor A prompt length ({}) meets or exceeds max_context_tokens ({})",
                prompt_ids_a.len(),
                self.max_context_tokens
            ));
        }
        let max_tokens = max_tokens.min(self.max_context_tokens.saturating_sub(prompt_ids_a.len()));

        let mut prompt_ids_b = peer.tokenizer.render_chat_tokens(messages, &opts_a)?;
        if barbatos_loader::is_qwen4_thinking_disabled(reasoning_effort) {
            prompt_ids_b.extend(peer.tokenizer.encode("<think>\n\n</think>\n\n", true));
        }

        let mut evoi_state = crate::coupling::EvoiState::default();
        let mut arena = crate::coupling::ByteTrieArena::new();
        let mut ledger = crate::dual_motor::DualCostLedger::default();
        let mut motor_b_synced = false;
        let mut last_top_b: Option<crate::qwen4_executor::TopKLogitSummary> = None;
        let mut pending_text_for_b = String::new();
        let mut committed_all = String::new();

        // Helper: compute top-K (K=64) (token_id, prob), EXACT full-vocab Shannon entropy, and top-2 margin.
        let topk_from_logits = |logits: &[f32], k: usize| -> (Vec<u32>, Vec<f32>, f32, f32) {
            let mut max_v = f32::NEG_INFINITY;
            for &v in logits {
                if v.is_finite() && v > max_v {
                    max_v = v;
                }
            }
            if !max_v.is_finite() {
                return (Vec::new(), Vec::new(), 0.0, 1.0);
            }
            let mut sum_e = 0.0f64;
            let mut sum_xe = 0.0f64;
            for &v in logits {
                if !v.is_finite() {
                    continue;
                }
                let dx = (v - max_v) as f64;
                let e = dx.exp();
                sum_e += e;
                sum_xe += dx * e;
            }
            let z = sum_e.max(1e-30);
            let inv_z = 1.0 / z;
            let ent = (z.ln() - sum_xe * inv_z).max(0.0) as f32;
            let mut best: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
            for (i, &v) in logits.iter().enumerate() {
                if !v.is_finite() {
                    continue;
                }
                if best.len() < k || v > best.last().unwrap().1 {
                    best.push((i as u32, v));
                    best.sort_by(|a, b| b.1.total_cmp(&a.1));
                    if best.len() > k {
                        best.pop();
                    }
                }
            }
            let mut ids = Vec::with_capacity(best.len());
            let mut probs = Vec::with_capacity(best.len());
            for (id, v) in best {
                let p = (((v - max_v) as f64).exp() * inv_z) as f32;
                ids.push(id);
                probs.push(p);
            }
            let margin = if probs.len() >= 2 {
                probs[0] - probs[1]
            } else {
                1.0
            };
            (ids, probs, ent, margin)
        };

        // Allocate a real paged KV slot + micro-state via `self.kv` (evicting LRU warm session if tight)
        // and guarantee release on exit so concurrent turns' KV pages can NEVER be overwritten!
        let (g, slot_id, micro_idx) = {
            let mut gpu = self.gpu.lock();
            while !gpu.warm_sessions.is_empty()
                && self.kv.telemetry().active_slots >= self.max_active_slots.saturating_sub(1)
            {
                if let Some((_, old)) = gpu.warm_sessions.pop_front() {
                    let _ = self.kv.free_slot(old.slot_id);
                }
            }
            let needed_pages = prompt_ids_a.len().div_ceil(BARBATOS_PAGE_TOKENS) + 2;
            self.evict_warm_sessions_for_pages(&mut gpu, needed_pages, None);
            let slot = self.kv.alloc_slot(0)?;
            let slot_id = slot.id();
            let micro_idx = slot.micro_state_id.as_u32() as usize;
            let g = gpu.exec.weights.geo.clone();
            let GpuRuntime {
                ref exec,
                ref mut micro_pool,
                ..
            } = *gpu;
            micro_pool[micro_idx].zero_all(&exec.stream)?;
            (g, slot_id, micro_idx)
        };
        struct BarySlotCleanup {
            kv: Arc<KvManager>,
            slot_id: u64,
        }
        impl Drop for BarySlotCleanup {
            fn drop(&mut self) {
                let _ = self.kv.free_slot(self.slot_id);
            }
        }
        let _bary_slot_guard = BarySlotCleanup {
            kv: Arc::clone(&self.kv),
            slot_id,
        };

        let forward_a = |toks: &[u32], pos0: usize| -> Result<Vec<f32>> {
            let needed_pages = toks.len().div_ceil(BARBATOS_PAGE_TOKENS) + 1;
            if self.kv.telemetry().free_gpu_pages < needed_pages {
                let mut gpu = self.gpu.lock();
                self.evict_warm_sessions_for_pages(&mut gpu, needed_pages, Some(slot_id));
            }
            let _ = self.kv.append_tokens(slot_id, toks)?;
            let (page_ids, page_encs) = self.kv.page_table_for_cuda(slot_id)?;
            let mut gpu = self.gpu.lock();
            self.forward_chunk_synced(
                &mut gpu,
                toks,
                pos0,
                micro_idx,
                &page_ids,
                &page_encs,
                None,
                LoopScheduleMode::Exact,
                true,
                false,
            )?
            .ok_or_else(|| anyhow!("Motor A step returned no logits"))
        };

        let thought_tok = self
            .tokenizer
            .special_token_id("<|content_thinking|>")
            .or_else(|| self.tokenizer.special_token_id("<|content_thought|>"));
        let msg_model_tok = self.tokenizer.special_token_id("<|message_model|>");
        let text_tok = self.tokenizer.special_token_id("<|content_text|>");
        let invoke_tool_tok = self.tokenizer.special_token_id("<|content_invoke_tool_json|>");
        let legacy_tool_tok = self.tokenizer.special_token_id("<|content_tool_call|>");
        let end_msg_tok = self.tokenizer.special_token_id("<|end_message|>");
        let eot_tok = self.tokenizer.special_token_id("<|endoftext|>");
        let mut stream_parser = Inkling2StreamParser::new();
        if prompt_a.ends_with("<|content_thinking|>") {
            let _ = stream_parser.feed("<|message_model|><|content_thinking|>");
        } else if prompt_a.ends_with("<|content_thought|>") {
            let _ = stream_parser.feed("<|message_model|><|content_thought|>");
        } else if prompt_a.ends_with("<|content_text|>") {
            let _ = stream_parser.feed("<|message_model|><|content_text|>");
        }
        let mut has_tool_calls = false;
        let mut tool_call_seq = 0usize;
        let emit_parsed = |events: Vec<Inkling2StreamEvent>,
                               has_tc: &mut bool,
                               tc_seq: &mut usize| {
            for ev in events {
                match ev {
                    Inkling2StreamEvent::Reasoning(s) => {
                        let _ = tx.send(EngineEvent::ReasoningDelta(s));
                    }
                    Inkling2StreamEvent::Content(s) => {
                        let _ = tx.send(EngineEvent::ContentDelta(s));
                    }
                    Inkling2StreamEvent::ToolCall(call) => {
                        *tc_seq += 1;
                        *has_tc = true;
                        let args_json = serde_json::to_string(&call.arguments)
                            .unwrap_or_else(|_| "{}".to_string());
                        let _ = tx.send(EngineEvent::ToolCall(serde_json::json!({
                            "id": format!("call_bary_{}", *tc_seq),
                            "type": "function",
                            "function": {
                                "name": call.name,
                                "arguments": args_json,
                            }
                        })));
                    }
                }
            }
        };

        let t0 = Instant::now();
        let mut logits_a = forward_a(&prompt_ids_a, 0)?;
        let mut pos_a = prompt_ids_a.len();

        let mut steps = 0usize;
        let mut hit_eos = false;
        while steps < max_tokens {
            if tx.is_closed() {
                break;
            }
            let (ids_a, probs_a, ent_a, mar_a) = topk_from_logits(&logits_a, 64);
            let Some(&id0) = ids_a.first() else {
                break;
            };

            // Handle Inkling structural control tokens cleanly without polluting the UTF-8 byte trie.
            if id0 == self.tokenizer.eos_token_id || Some(id0) == eot_tok {
                hit_eos = true;
                break;
            }
            let is_structural = Some(id0) == end_msg_tok
                || Some(id0) == msg_model_tok
                || Some(id0) == thought_tok
                || Some(id0) == text_tok
                || Some(id0) == invoke_tool_tok
                || Some(id0) == legacy_tool_tok;
            if is_structural {
                let raw_tag = String::from_utf8_lossy(&self.tokenizer.token_bytes(id0)).into_owned();
                let events = stream_parser.feed(&raw_tag);
                emit_parsed(events, &mut has_tool_calls, &mut tool_call_seq);
                ledger.motor_a_tokens += 1;
                ledger.motor_a_loop_passes += g.loop_passes;
                steps += 1;
                if steps >= max_tokens || pos_a + 1 > self.max_context_tokens {
                    break;
                }
                logits_a = forward_a(&[id0], pos_a)?;
                pos_a += 1;
                continue;
            }

            let dec = peer
                .coordinator
                .evaluate_evoi(&mut evoi_state, ent_a, 64, mar_a, 0.0);

            // Never run cross-tokenizer Byte-Trie fusion inside a native Inkling tool-call JSON block
            // (Motor A emits JSON while Motor B emits XML `<tool_call>`), or when tools are active
            // and the model is immediately after `<|message_model|>` naming a tool.
            let allow_bary = !stream_parser.in_tool_call() && (tools.is_empty() || stream_parser.in_thought());
            let (commit_text, next_tokens_a): (String, Vec<u32>) = if allow_bary
                && matches!(
                    dec.action,
                    crate::coupling::EvoiAction::ByteBarycenter
                        | crate::coupling::EvoiAction::MotorConsult
                        | crate::coupling::EvoiAction::MotorDelegate
                ) {
                // Lazy Motor B sync: only pay Motor B prefill/catch-up when EVOI triggers!
                let top_b = if !motor_b_synced {
                    let mut feed = prompt_ids_b.clone();
                    if !pending_text_for_b.is_empty() {
                        feed.extend(peer.tokenizer.encode(&pending_text_for_b, false));
                        pending_text_for_b.clear();
                    }
                    motor_b_synced = true;
                    ledger.motor_b_tokens += feed.len();
                    ledger.motor_b_loop_passes += 2;
                    let tb = peer.eval_topk_sync(&feed, true, 64, false)?;
                    last_top_b = Some(tb.clone());
                    tb
                } else {
                    let catchup = peer.tokenizer.encode(&pending_text_for_b, false);
                    pending_text_for_b.clear();
                    if catchup.is_empty() {
                        // Reuse the cached Motor B distribution rather than corrupting KV with BOS!
                        last_top_b
                            .clone()
                            .ok_or_else(|| anyhow!("Motor B top-k cache unexpectedly empty"))?
                    } else {
                        ledger.motor_b_tokens += catchup.len();
                        ledger.motor_b_loop_passes += 2;
                        let tb = peer.eval_topk_sync(&catchup, false, 64, false)?;
                        last_top_b = Some(tb.clone());
                        tb
                    }
                };

                let bytes_a_owned: Vec<(Vec<u8>, f32)> = ids_a
                    .iter()
                    .zip(probs_a.iter())
                    .filter(|&(&id, _)| {
                        id != self.tokenizer.eos_token_id
                            && Some(id) != end_msg_tok
                            && Some(id) != thought_tok
                            && Some(id) != text_tok
                    })
                    .map(|(&id, &p)| (self.tokenizer.token_bytes(id), p))
                    .filter(|(b, _)| !b.is_empty())
                    .collect();
                let slice_a: Vec<(&[u8], f32)> = bytes_a_owned
                    .iter()
                    .map(|(b, p)| (b.as_slice(), *p))
                    .collect();
                let slice_b: Vec<(&[u8], f32)> = top_b
                    .token_ids
                    .iter()
                    .zip(top_b.probs.iter())
                    .filter(|&(&id, _)| {
                        id != peer.tokenizer.eos_token_id && id != peer.tokenizer.im_end_id
                    })
                    .map(|(&id, &p)| (peer.tokenizer.token_bytes(id), p))
                    .filter(|(b, _)| !b.is_empty() && !b.starts_with(b"<think>") && !b.starts_with(b"</think>"))
                    .collect();

                let fused = peer.coordinator.fuse_byte_barycenter(
                    &mut arena,
                    &slice_a,
                    ent_a,
                    &slice_b,
                    top_b.entropy,
                    &mut ledger,
                );
                let _ = peer.coordinator.append_journal(&crate::dual_motor::RequestJournalEntry {
                    timestamp_ms: crate::dual_motor::DualMotorCoordinator::now_ms(),
                    request_id: format!("bary-step-{steps}"),
                    pack_sha256_a: self.model_sha256.clone(),
                    pack_sha256_b: peer.pack_sha256.clone(),
                    driver: crate::dual_motor::MotorId::Inkling,
                    action: crate::dual_motor::DualMotorCoordinator::evoi_action_label(dec.action).to_string(),
                    prompt_hash: fnv1a_tokens(&prompt_ids_a),
                    uncertainty: dec.uncertainty,
                    topk_ids_a: ids_a[..ids_a.len().min(8)].to_vec(),
                    topk_probs_a: probs_a[..probs_a.len().min(8)].to_vec(),
                    topk_ids_b: top_b.token_ids[..top_b.token_ids.len().min(8)].to_vec(),
                    topk_probs_b: top_b.probs[..top_b.probs.len().min(8)].to_vec(),
                    hidden_a_2304: None,
                    hidden_b_2048: top_b.hidden_state,
                    committed_text: fused.text.clone(),
                    cost: ledger.clone(),
                });

                let re_a = self.tokenizer.encode(&fused.text, false);
                if re_a.is_empty() {
                    (self.tokenizer.decode(&[id0], true), vec![id0])
                } else {
                    (fused.text, re_a)
                }
            } else {
                // Confident token: ZERO Motor B compute!
                (self.tokenizer.decode(&[id0], true), vec![id0])
            };

            if next_tokens_a.contains(&self.tokenizer.eos_token_id) {
                hit_eos = true;
                break;
            }
            if !commit_text.is_empty() {
                let events = stream_parser.feed(&commit_text);
                emit_parsed(events, &mut has_tool_calls, &mut tool_call_seq);
                committed_all.push_str(&commit_text);
                pending_text_for_b.push_str(&commit_text);
            }
            ledger.motor_a_tokens += next_tokens_a.len();
            ledger.motor_a_loop_passes += g.loop_passes.saturating_mul(next_tokens_a.len());
            steps += next_tokens_a.len();
            if steps >= max_tokens || pos_a + next_tokens_a.len() > self.max_context_tokens {
                break;
            }
            logits_a = forward_a(&next_tokens_a, pos_a)?;
            pos_a += next_tokens_a.len();
        }
        let flushed = stream_parser.finish();
        emit_parsed(flushed, &mut has_tool_calls, &mut tool_call_seq);
        let finish_reason = if has_tool_calls {
            "tool_calls".to_string()
        } else if !hit_eos && steps >= max_tokens {
            "length".to_string()
        } else {
            "stop".to_string()
        };
        let elapsed = t0.elapsed().as_secs_f64().max(1e-6);
        let _ = tx.send(EngineEvent::Usage {
            prompt_tokens: prompt_ids_a.len(),
            completion_tokens: ledger.motor_a_tokens,
            cached_prompt_tokens: 0,
            decode_tps: ledger.motor_a_tokens as f64 / elapsed,
            tir_hops: ledger.byte_barycenter_steps,
            kv_rollbacks: 0,
            kv_folds: 0,
            loop_passes: g.loop_passes,
            overlay_id: 0,
            loop_mode: format!(
                "dual-barycenter(b_tok={},bary_steps={})",
                ledger.motor_b_tokens, ledger.byte_barycenter_steps
            ),
        });
        let _ = tx.send(EngineEvent::Done { finish_reason });
        let _ = committed_all;
        Ok(ledger)
    }

    pub fn gpu_vram_mib(&self) -> (f64, f64) {
        if let Ok((free, total)) = barbatos_cuda_sys::mem_info(self.gpu_info.device_id) {
            let used = total.saturating_sub(free);
            return (used as f64 / (1024.0 * 1024.0), total as f64 / (1024.0 * 1024.0));
        }
        (0.0, self.gpu_info.total_vram_bytes as f64 / (1024.0 * 1024.0))
    }

    pub fn kv_telemetry(&self) -> KvTelemetry {
        self.kv.telemetry()
    }

    pub fn overlays(&self) -> Vec<OverlayInfo> {
        self.rsi.list_overlays()
    }

    pub fn dflash2_loaded(&self) -> bool {
        self.dflash2_loaded
    }

    pub fn engine_perf_stats(&self) -> serde_json::Value {
        let active = self.active_turns.load(Ordering::Relaxed);
        if let Some(g) = self.gpu.try_lock() {
            let mean_accept = if g.spec_stats.dflash2_blocks > 0 {
                (g.spec_stats.dflash2_accepted_tokens as f64) / (g.spec_stats.dflash2_blocks as f64)
            } else {
                0.0
            };
            let avg_batch = if g.batch_stats.steps > 0 {
                (g.batch_stats.tokens as f64) / (g.batch_stats.steps as f64)
            } else {
                0.0
            };
            let snap = serde_json::json!({
                "cuda_graph_captures": g.exec.graph_captures,
                "cuda_graph_replays": g.exec.graph_replays,
                "dflash2_blocks": g.spec_stats.dflash2_blocks,
                "dflash2_proposed_tokens": g.spec_stats.dflash2_proposed_tokens,
                "dflash2_accepted_tokens": g.spec_stats.dflash2_accepted_tokens,
                "dflash2_mean_accept_len": (mean_accept * 100.0).round() / 100.0,
                "dflash2_graph_replays": g.dflash2.as_ref().map(|d| d.graph_replays).unwrap_or(0),
                "continuous_batch_steps": g.batch_stats.steps,
                "continuous_batch_tokens": g.batch_stats.tokens,
                "continuous_batch_max_size": g.batch_stats.max_batch,
                "continuous_batch_avg_size": (avg_batch * 100.0).round() / 100.0,
                "batched_spec_steps": g.batch_stats.batched_spec_steps,
                "active_turns": active,
                "max_active_slots": self.max_active_slots,
                "warm_sessions_cached": g.warm_sessions.len(),
                "warm_session_cached": g.warm_sessions.back().map(|(k, s)| serde_json::json!({"session": k, "tokens": s.tokens.len()})),
            });
            *self.perf_stats_cache.lock() = snap.clone();
            snap
        } else {
            let mut snap = self.perf_stats_cache.lock().clone();
            if let Some(obj) = snap.as_object_mut() {
                obj.insert("active_turns".to_string(), serde_json::json!(active));
            }
            snap
        }
    }

    pub fn load_rsi_overlay(&self, bundle_path: &std::path::Path) -> Result<OverlayInfo> {
        let bundle = DeltaBundle::load(bundle_path)?;
        let mut gpu_guard = self.gpu.lock();
        let id = self.rsi.mount_bundle_gpu(bundle, &gpu_guard.exec.stream)?;

        let build_res: Result<Vec<DeviceBuf>> = (|| {
            let table_bytes = self.rsi.device_ptr_table_bytes(id)?;
            let mut layer_bufs = Vec::with_capacity(NUM_LAYERS);
            for l in 0..NUM_LAYERS {
                let slice = &table_bytes[l * 1024..(l + 1) * 1024];
                let mut db = DeviceBuf::alloc(1024)?;
                db.copy_from_host_async(slice, &gpu_guard.exec.stream)?;
                layer_bufs.push(db);
            }
            gpu_guard.exec.stream.sync()?;
            Ok(layer_bufs)
        })();

        let layer_bufs = match build_res {
            Ok(bufs) => bufs,
            Err(e) => {
                let _ = self.rsi.unload(id);
                return Err(e);
            }
        };

        gpu_guard
            .overlay_dev_tables
            .insert(id, Arc::new(layer_bufs));
        drop(gpu_guard);

        self.rsi
            .list_overlays()
            .into_iter()
            .find(|o| o.id == id)
            .ok_or_else(|| anyhow!("mounted overlay {id:?} missing from list"))
    }

    pub fn promote_rsi_overlay(&self, id: OverlayId) -> Result<()> {
        self.rsi.promote(id)?;
        Ok(())
    }

    pub fn rollback_rsi_to_base(&self) {
        self.rsi.rollback_to_base();
    }

    pub fn unload_rsi_overlay(&self, id: OverlayId) -> Result<()> {
        self.rsi.unload(id)?;
        let mut gpu = self.gpu.lock();
        gpu.overlay_dev_tables.remove(&id);
        let mut i = 0usize;
        while i < gpu.warm_sessions.len() {
            if gpu.warm_sessions[i].1.overlay_id == id {
                if let Some((_, old)) = gpu.warm_sessions.remove(i) {
                    let _ = self.kv.free_slot(old.slot_id);
                }
            } else {
                i += 1;
            }
        }
        gpu.exec.invalidate_graphs();
        Ok(())
    }

    pub fn pin_rsi_overlay(&self, id: OverlayId, holder: &str) -> Result<()> {
        self.rsi.pin_overlay(id, holder)
    }

    pub fn unpin_rsi_overlay(&self, id: OverlayId, holder: &str) -> bool {
        self.rsi.unpin_overlay(id, holder)
    }

    /// Submits one token decode step to the decoupled Continuous Batching dispatcher task.
    /// Because the dispatcher runs on its own Tokio task (never borrowing a request task!),
    /// ALL `c` concurrent requests (up to `MAX_BATCH_DECODE = 16`) enter `batch_queue`
    /// simultaneously — automatically upgrading `c = 2..4` into Batched DFlash2 Speculation
    /// (`2x8`, `3x5`, `4x4` rows in ONE 16-row CUDA Graph!) and `c = 5..16` into pure `B`-row batching!
    #[allow(clippy::too_many_arguments)]
    async fn submit_batch_decode(
        self: &Arc<Self>,
        slot_id: u64,
        slot_lease: Arc<SlotLease>,
        token: u32,
        pos: usize,
        micro_idx: usize,
        rem_tokens: usize,
        temperature: f32,
        top_k: i32,
        top_p: f32,
        min_p: f32,
        overlay_id: OverlayId,
        overlay_handle: Arc<OverlayHandle>,
        overlay_table: Option<Arc<Vec<DeviceBuf>>>,
        loop_mode: LoopScheduleMode,
    ) -> Result<BatchDecodeReply> {
        let (reply_tx, reply_rx) = oneshot::channel();
        let item = PendingDecode {
            slot_id,
            _slot_lease: slot_lease,
            token,
            pos,
            micro_idx,
            rem_tokens,
            temperature,
            top_k,
            top_p,
            min_p,
            overlay_id,
            _overlay_handle: overlay_handle,
            overlay_table,
            loop_mode,
            reply: reply_tx,
        };

        let (spawn_leader, qlen) = {
            let mut st = self.batch_state.lock();
            st.queue.push_back(item);
            let qlen = st.queue.len();
            if !st.leader_active {
                st.leader_active = true;
                (true, qlen)
            } else {
                (false, qlen)
            }
        };

        if spawn_leader {
            let engine = Arc::clone(self);
            tokio::spawn(async move {
                engine.run_batch_leader().await;
            });
        } else {
            let target = self
                .decoding_turns
                .load(Ordering::Acquire)
                .clamp(1, MAX_BATCH_DECODE);
            if qlen >= target {
                self.batch_notify.notify_one();
            }
        }

        reply_rx
            .await
            .map_err(|_| anyhow!("continuous batch leader dropped reply"))?
            .map_err(|e| anyhow!(e))
    }

    async fn run_batch_leader(self: Arc<Self>) {
        struct LeaderGuard<'a>(&'a BarbatosEngine);
        impl Drop for LeaderGuard<'_> {
            fn drop(&mut self) {
                let mut st = self.0.batch_state.lock();
                st.leader_active = false;
                while let Some(rem) = st.queue.pop_front() {
                    let _ = rem.reply.send(Err("continuous batch leader cancelled".to_string()));
                }
            }
        }
        let guard = LeaderGuard(&self);

        loop {
            // 1. If sibling short-prompt requests are actively prefilling on a burst arrival,
            //    let prefills finish cleanly (up to 20ms wait, waking immediately when prefilling_turns == 0)
            //    Register `notified()` BEFORE checking `prefilling_turns` to prevent lost wakeups!
            if self.prefilling_turns.load(Ordering::Acquire) > 0 {
                let pf_deadline = tokio::time::Instant::now() + Duration::from_millis(20);
                loop {
                    let notified = self.prefill_done_notify.notified();
                    tokio::pin!(notified);
                    notified.as_mut().enable();
                    if self.prefilling_turns.load(Ordering::Acquire) == 0 {
                        break;
                    }
                    let cur_len = self.batch_state.lock().queue.len();
                    if cur_len >= MAX_BATCH_DECODE {
                        break;
                    }
                    let now = tokio::time::Instant::now();
                    if now >= pf_deadline {
                        break;
                    }
                    let _ = tokio::time::timeout(pf_deadline - now, notified).await;
                }
            }

            let t_coal = Instant::now();
            // 2. Coalesce all active decoders into ONE B-row pass!
            //    Wakes IMMEDIATELY (<50 us) when `cur_len >= target`; 250us cap handles EOS exits cleanly.
            let deadline = tokio::time::Instant::now() + Duration::from_micros(250);
            loop {
                let notified = self.batch_notify.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                let target = self
                    .decoding_turns
                    .load(Ordering::Acquire)
                    .clamp(1, MAX_BATCH_DECODE);
                let cur_len = self.batch_state.lock().queue.len();
                if cur_len >= target {
                    break;
                }
                let now = tokio::time::Instant::now();
                if now >= deadline {
                    break;
                }
                let _ = tokio::time::timeout(deadline - now, notified).await;
            }
            let coal_us = t_coal.elapsed().as_micros();

            let batch = {
                let mut st = self.batch_state.lock();
                let first = loop {
                    match st.queue.pop_front() {
                        Some(item) if item.reply.is_closed() => {
                            // Cancelled caller: drop without touching KV or GPU (releases SlotLease).
                            drop(item);
                            continue;
                        }
                        Some(item) => break Some(item),
                        None => {
                            st.leader_active = false;
                            break None;
                        }
                    }
                };
                let Some(first) = first else {
                    break;
                };
                let key_ov = first.overlay_id;
                let key_mode = first.loop_mode;
                let key_ov_tbl_ptr = first.overlay_table.as_ref().map(Arc::as_ptr);
                let mut b = Vec::with_capacity(MAX_BATCH_DECODE);
                b.push(first);
                let mut i = 0usize;
                while b.len() < MAX_BATCH_DECODE && i < st.queue.len() {
                    if st.queue[i].reply.is_closed() {
                        let _ = st.queue.remove(i);
                        continue;
                    }
                    let same_tbl = st.queue[i].overlay_table.as_ref().map(Arc::as_ptr) == key_ov_tbl_ptr;
                    if st.queue[i].overlay_id == key_ov
                        && st.queue[i].loop_mode == key_mode
                        && same_tbl
                    {
                        b.push(st.queue.remove(i).unwrap());
                    } else {
                        i += 1;
                    }
                }
                b
            };

            let key_mode = batch[0].loop_mode;
            let batch_ov_table: Option<Arc<Vec<DeviceBuf>>> = batch[0].overlay_table.clone();
            let b_len = batch.len();

            static TRACE_BATCH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *TRACE_BATCH.get_or_init(|| std::env::var_os("BARBATOS_TRACE_BATCH").is_some()) {
                eprintln!(
                    "[BATCH] b={} coal={}us active={} pf={} dec={}",
                    b_len,
                    coal_us,
                    self.active_turns.load(Ordering::Relaxed),
                    self.prefilling_turns.load(Ordering::Relaxed),
                    self.decoding_turns.load(Ordering::Relaxed),
                );
            }

            // Execute GPU batch while holding `batch` (and therefore every item's `SlotLease`,
            // `OverlayHandle`, and `overlay_table`) alive until AFTER `exec.stream.sync()` finishes!
            let per_item_results: Vec<std::result::Result<BatchDecodeReply, String>> =
                tokio::task::block_in_place(|| {
                    let mut results: Vec<Option<std::result::Result<BatchDecodeReply, String>>> =
                        (0..b_len).map(|_| None).collect();
                    let live_indices: Vec<usize> = batch
                        .iter()
                        .enumerate()
                        .filter_map(|(i, p)| {
                            if p.reply.is_closed() {
                                results[i] = Some(Err("client disconnected".to_string()));
                                None
                            } else {
                                Some(i)
                            }
                        })
                        .collect();
                    if live_indices.is_empty() {
                        return results
                            .into_iter()
                            .map(|r| r.unwrap_or_else(|| Err("cancelled".to_string())))
                            .collect();
                    }

                    let mut gpu = self.gpu.lock();
                    let live_len = live_indices.len();
                    let max_d = match live_len {
                        2 => DF2_MAX_DRAFTS, // 7 -> exact 2x8=16 rows (1 CUDA Graph!)
                        3 => 4,              // 4 -> exact 3x5=15 rows (1 CUDA Graph!)
                        4 => 3,              // 3 -> exact 4x4=16 rows (1 CUDA Graph!)
                        _ => 0,
                    };
                    let can_batched_df2 = max_d > 0
                        && key_mode == LoopScheduleMode::Exact
                        && live_indices.iter().all(|&i| batch[i].rem_tokens >= max_d)
                        && gpu.dflash2.as_ref().is_some_and(|df| {
                            live_indices
                                .iter()
                                .all(|&i| df.can_draft(batch[i].micro_idx, batch[i].pos))
                        });

                    if can_batched_df2 {
                        let td0 = Instant::now();
                        self.evict_warm_sessions_for_pages(&mut gpu, live_len * 2, None);

                        let draft_res: Result<Vec<Vec<u32>>> = {
                            let GpuRuntime {
                                ref exec,
                                ref mut dflash2,
                                ..
                            } = *gpu;
                            let df = dflash2.as_mut().unwrap();
                            let draft_reqs: Vec<(usize, u32, usize, usize)> = live_indices
                                .iter()
                                .map(|&i| {
                                    let p = &batch[i];
                                    (p.micro_idx, p.token, p.pos, max_d.min(p.rem_tokens))
                                })
                                .collect();
                            df.draft_block_many(&draft_reqs, &exec.weights, &exec.stream)
                        };

                        let batch_drafts = match draft_res {
                            Ok(d) => d,
                            Err(e) => {
                                let msg = e.to_string();
                                for &i in &live_indices {
                                    results[i] = Some(Err(msg.clone()));
                                }
                                return results
                                    .into_iter()
                                    .map(|r| r.unwrap_or_else(|| Err(msg.clone())))
                                    .collect();
                            }
                        };

                        struct SpecPrep {
                            batch_idx: usize,
                            draft: Vec<u32>,
                            window: Vec<u32>,
                            reserve: SpecReserveGuard,
                            pids: Vec<u32>,
                            pencs: Vec<u8>,
                            row_offset: usize,
                        }
                        let mut prepared: Vec<SpecPrep> = Vec::with_capacity(live_len);
                        let mut total_rows = 0usize;
                        for (&batch_idx, d) in live_indices.iter().zip(batch_drafts) {
                            let p = &batch[batch_idx];
                            let mut w = Vec::with_capacity(1 + d.len());
                            w.push(p.token);
                            w.extend_from_slice(&d);
                            match self.kv.begin_spec_verify(p.slot_id, w.len()) {
                                Ok((reserved, pids, pencs)) => {
                                    let row_offset = total_rows;
                                    total_rows += w.len();
                                    prepared.push(SpecPrep {
                                        batch_idx,
                                        draft: d,
                                        window: w,
                                        reserve: SpecReserveGuard::new(Arc::clone(&self.kv), reserved),
                                        pids,
                                        pencs,
                                        row_offset,
                                    });
                                }
                                Err(e) => {
                                    results[batch_idx] = Some(Err(e.to_string()));
                                }
                            }
                        }

                        if !prepared.is_empty() {
                            let draft_ms = td0.elapsed().as_secs_f64() * 1000.0;
                            let tv0 = Instant::now();
                            let ov_refs: Option<Vec<&DeviceBuf>> = batch_ov_table
                                .as_ref()
                                .map(|v| v.iter().collect());
                            let verified_res: Result<Vec<u32>> = (|| {
                                let GpuRuntime {
                                    ref mut exec,
                                    ref mut arena,
                                    ref micro_tables,
                                    ref dflash2,
                                    ..
                                } = *gpu;
                                self.sync_kv_cow_copies(arena, &exec.stream)?;
                                let mut flat_items: Vec<BatchDecodeItem<'_>> =
                                    Vec::with_capacity(total_rows);
                                let mut flat_sampling: Vec<(f32, i32, f32, f32)> =
                                    Vec::with_capacity(total_rows);
                                for prep in &prepared {
                                    let p = &batch[prep.batch_idx];
                                    for (k, &tok) in prep.window.iter().enumerate() {
                                        flat_items.push(BatchDecodeItem {
                                            token: tok,
                                            pos: p.pos + k,
                                            micro_idx: p.micro_idx,
                                            page_ids: &prep.pids,
                                            res2_page_ids: &prep.pids,
                                            page_encodings: &prep.pencs,
                                        });
                                        flat_sampling.push((p.temperature, p.top_k, p.top_p, p.min_p));
                                    }
                                }
                                exec.decode_batch_step_with_sampling(
                                    &flat_items,
                                    &flat_sampling,
                                    micro_tables,
                                    arena,
                                    ov_refs.as_deref(),
                                    key_mode,
                                    dflash2.as_ref(),
                                )
                            })();

                            match verified_res {
                                Err(e) => {
                                    let msg = e.to_string();
                                    for prep in &prepared {
                                        results[prep.batch_idx] = Some(Err(msg.clone()));
                                    }
                                    // `prepared` drops here -> every `SpecReserveGuard::drop` aborts reserved pages!
                                }
                                Ok(verified) => {
                                    let verify_ms = tv0.elapsed().as_secs_f64() * 1000.0;
                                    let tc0 = Instant::now();
                                    let mut total_accepted_all = 0u64;
                                    let mut committed_any_taps = false;
                                    let GpuRuntime {
                                        ref exec,
                                        ref mut dflash2,
                                        ref mut spec_stats,
                                        ref mut batch_stats,
                                        ..
                                    } = *gpu;
                                    let df = dflash2.as_mut().unwrap();
                                    let eos_tok = self.tokenizer.eos_token_id;
                                    let eot_tok = self.tokenizer.special_token_id("<|endoftext|>");
                                    let end_msg_tok = self.tokenizer.special_token_id("<|end_message|>");

                                    for mut prep in prepared {
                                        let p = &batch[prep.batch_idx];
                                        let r0 = prep.row_offset;
                                        let mut accepted_drafts = Vec::new();
                                        let mut commit_drafts = 0usize;
                                        for (k, &d_tok) in prep.draft.iter().enumerate() {
                                            if verified[r0 + k] == d_tok {
                                                accepted_drafts.push(d_tok);
                                                if d_tok == eos_tok || Some(d_tok) == eot_tok {
                                                    break;
                                                }
                                                commit_drafts += 1;
                                                if Some(d_tok) == end_msg_tok {
                                                    break;
                                                }
                                            } else {
                                                break;
                                            }
                                        }
                                        let acc = commit_drafts;
                                        let bonus = verified[r0 + accepted_drafts.len()];
                                        let reserved_pages = prep.reserve.take();
                                        if let Err(e) = self.kv.commit_spec_verify(
                                            p.slot_id,
                                            &prep.window[..1 + acc],
                                            reserved_pages,
                                        ) {
                                            results[prep.batch_idx] = Some(Err(e.to_string()));
                                            continue;
                                        }
                                        if let Err(e) = df.commit_taps(
                                            p.micro_idx,
                                            exec.pos_dev(),
                                            r0,
                                            1 + acc,
                                            p.pos,
                                            &exec.stream,
                                        ) {
                                            results[prep.batch_idx] = Some(Err(e.to_string()));
                                            continue;
                                        }
                                        committed_any_taps = true;
                                        spec_stats.dflash2_blocks += 1;
                                        spec_stats.dflash2_proposed_tokens += prep.draft.len() as u64;
                                        spec_stats.dflash2_accepted_tokens += accepted_drafts.len() as u64;
                                        total_accepted_all += (1 + accepted_drafts.len()) as u64;
                                        results[prep.batch_idx] = Some(Ok(BatchDecodeReply {
                                            accepted_drafts,
                                            next_token: bonus,
                                        }));
                                    }
                                    if committed_any_taps {
                                        let _ = exec.stream.sync();
                                    }
                                    let commit_ms = tc0.elapsed().as_secs_f64() * 1000.0;
                                    if *TRACE_BATCH
                                        .get_or_init(|| std::env::var_os("BARBATOS_TRACE_BATCH").is_some())
                                    {
                                        eprintln!(
                                            "[DF2_BATCH] b_seq={} rows={} acc_tot={} draft={:.2}ms verify={:.2}ms commit={:.2}ms",
                                            live_len, total_rows, total_accepted_all, draft_ms, verify_ms, commit_ms
                                        );
                                    }
                                    batch_stats.steps += 1;
                                    batch_stats.batched_spec_steps += 1;
                                    batch_stats.tokens += total_accepted_all;
                                    if total_rows > batch_stats.max_batch {
                                        batch_stats.max_batch = total_rows;
                                    }
                                }
                            }
                        }
                    } else {
                        // Pure Continuous Batching (K=1 per sequence, B up to 16!)
                        self.evict_warm_sessions_for_pages(&mut gpu, live_len, None);
                        let mut prepared: Vec<(usize, Vec<u32>, Vec<u8>)> =
                            Vec::with_capacity(live_len);
                        for &batch_idx in &live_indices {
                            let p = &batch[batch_idx];
                            if let Err(e) = self.kv.append_tokens(p.slot_id, &[p.token]) {
                                results[batch_idx] = Some(Err(e.to_string()));
                                continue;
                            }
                            match self.kv.page_table_for_cuda(p.slot_id) {
                                Ok((pids, pencs)) => prepared.push((batch_idx, pids, pencs)),
                                Err(e) => {
                                    results[batch_idx] = Some(Err(e.to_string()));
                                }
                            }
                        }

                        if !prepared.is_empty() {
                            let prep_len = prepared.len();
                            let keep_df2_taps = prep_len <= 4
                                && self.active_turns.load(Ordering::Relaxed) <= 4
                                && key_mode == LoopScheduleMode::Exact
                                && gpu.dflash2.is_some();
                            let ov_refs: Option<Vec<&DeviceBuf>> = batch_ov_table
                                .as_ref()
                                .map(|v| v.iter().collect());
                            let step_res: Result<Vec<u32>> = (|| {
                                let GpuRuntime {
                                    ref mut exec,
                                    ref mut arena,
                                    ref micro_tables,
                                    ref mut batch_stats,
                                    ref mut dflash2,
                                    ..
                                } = *gpu;
                                self.sync_kv_cow_copies(arena, &exec.stream)?;
                                let items: Vec<BatchDecodeItem<'_>> = prepared
                                    .iter()
                                    .map(|(batch_idx, pids, pencs)| {
                                        let p = &batch[*batch_idx];
                                        BatchDecodeItem {
                                            token: p.token,
                                            pos: p.pos,
                                            micro_idx: p.micro_idx,
                                            page_ids: pids,
                                            res2_page_ids: pids,
                                            page_encodings: pencs,
                                        }
                                    })
                                    .collect();
                                let sampling: Vec<(f32, i32, f32, f32)> = prepared
                                    .iter()
                                    .map(|(batch_idx, _, _)| {
                                        let p = &batch[*batch_idx];
                                        (p.temperature, p.top_k, p.top_p, p.min_p)
                                    })
                                    .collect();
                                let preds = exec.decode_batch_step_with_sampling(
                                    &items,
                                    &sampling,
                                    micro_tables,
                                    arena,
                                    ov_refs.as_deref(),
                                    key_mode,
                                    if keep_df2_taps { dflash2.as_ref() } else { None },
                                )?;
                                if keep_df2_taps {
                                    if let Some(df) = dflash2.as_mut() {
                                        for (si, &(batch_idx, _, _)) in prepared.iter().enumerate() {
                                            let p = &batch[batch_idx];
                                            df.commit_taps(
                                                p.micro_idx,
                                                exec.pos_dev(),
                                                si,
                                                1,
                                                p.pos,
                                                &exec.stream,
                                            )?;
                                        }
                                        exec.stream.sync()?;
                                    }
                                }
                                batch_stats.steps += 1;
                                batch_stats.tokens += prep_len as u64;
                                if prep_len > batch_stats.max_batch {
                                    batch_stats.max_batch = prep_len;
                                }
                                Ok(preds)
                            })();

                            match step_res {
                                Ok(preds) => {
                                    for ((batch_idx, _, _), pred) in
                                        prepared.into_iter().zip(preds.into_iter())
                                    {
                                        results[batch_idx] = Some(Ok(BatchDecodeReply {
                                            accepted_drafts: Vec::new(),
                                            next_token: pred,
                                        }));
                                    }
                                }
                                Err(e) => {
                                    let msg = e.to_string();
                                    for (batch_idx, _, _) in prepared {
                                        results[batch_idx] = Some(Err(msg.clone()));
                                    }
                                }
                            }
                        }
                    }

                    results
                        .into_iter()
                        .map(|r| r.unwrap_or_else(|| Err("batch slot produced no result".to_string())))
                        .collect()
                });

            for (item, rep) in batch.into_iter().zip(per_item_results.into_iter()) {
                let _ = item.reply.send(rep);
            }

            // Yield once so all just-replied request tasks can enqueue their next token before we check empty!
            tokio::task::yield_now().await;
            let mut st = self.batch_state.lock();
            if st.queue.is_empty() {
                st.leader_active = false;
                break;
            }
        }
        std::mem::forget(guard);
    }

    /// Executes a complete chat turn with:
    /// - Admission-controlled micro-state pool (up to 16 concurrent turns + 4 TIR reserve)
    /// - Continuous batching (`B = 2..=16`) when concurrent turns >= 2
    /// - Real 5-layer GPU DFlash2 Block-8 Speculative Decoding when single-stream (`c = 1`)
    /// - Multi-turn warm session prefix reuse (`cached_prompt_tokens` > 0 on follow-up Modesty turns!)
    /// - Native in-loop TIR (Tier-0, Tier-1 worker, O(1) KV rollback, In-KV ResidualQuant folding, real CoW `fork_think`)
    /// - Live RSI overlay routing (`X-Barbatos-Overlay`)
    pub async fn run_chat_turn(
        self: &Arc<Self>,
        req: ChatTurnRequest,
        tx: mpsc::UnboundedSender<EngineEvent>,
    ) -> Result<()> {
        // Background turns yield briefly when interactive turns are active so
        // desktop/phone chats keep first claim on GPU prefill & decode slots.
        if req.priority == TurnPriority::Background {
            for _ in 0..10 {
                if self.interactive_turns.load(Ordering::Acquire) == 0 {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(25)).await;
            }
        }

        let _slot_permit = self
            .slot_semaphore
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| anyhow!("engine shutting down"))?;

        struct AtomicCounterGuard<'a>(&'a AtomicUsize);
        impl Drop for AtomicCounterGuard<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::AcqRel);
            }
        }
        self.active_turns.fetch_add(1, Ordering::AcqRel);
        let _active_guard = AtomicCounterGuard(&self.active_turns);
        let _interactive_guard = if req.priority == TurnPriority::Interactive {
            self.interactive_turns.fetch_add(1, Ordering::AcqRel);
            Some(AtomicCounterGuard(&self.interactive_turns))
        } else {
            None
        };

        let overlay_handle = self.rsi.resolve_overlay(req.overlay_tag.as_deref())?;
        let overlay_id = overlay_handle.id();

        let eff_top_k = req.top_k.unwrap_or(40).max(0);
        let eff_top_p = req
            .top_p
            .filter(|v| v.is_finite())
            .unwrap_or(0.95)
            .clamp(0.0, 1.0);
        let eff_min_p = req
            .min_p
            .filter(|v| v.is_finite())
            .unwrap_or(0.05)
            .clamp(0.0, 1.0);

        static PROF_TTFT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let prof_ttft = *PROF_TTFT.get_or_init(|| std::env::var_os("BARBATOS_PROFILE_TTFT").is_some());
        let t_req0 = Instant::now();
        let chat_opts = ChatTemplateOptions {
            reasoning_effort: req.reasoning_effort.clone(),
            add_generation_prompt: true,
            preserve_thinking: true,
        };
        let rendered = self
            .tokenizer
            .render_chat(&req.messages, &req.tools, &chat_opts)?;
        let prompt_ids = self
            .tokenizer
            .render_chat_tokens(&req.messages, &req.tools, &chat_opts)?;
        let prompt_tokens = prompt_ids.len();
        if prompt_tokens == 0 {
            return Err(anyhow!("rendered prompt produced 0 tokens"));
        }
        if prompt_tokens >= self.max_context_tokens {
            return Err(anyhow!(
                "prompt length ({prompt_tokens} tokens) meets or exceeds max_context_tokens ({})",
                self.max_context_tokens
            ));
        }
        let ms_tok = t_req0.elapsed().as_secs_f64() * 1000.0;

        // Check 4-slot LRU warm session + CoW prompt/system prefix cache:
        // 1. Exact `X-Basalt-Session` match -> move slot in-place (zero copy).
        // 2. Longest prefix match across ALL warm sessions & `__pfx__:` snapshots -> O(1) CoW fork + D2D micro copy!
        let effective_sid = req.session_id.clone().unwrap_or_else(|| "__auto__".to_string());
        let mut cached_prompt_tokens = 0usize;
        let (slot_id, micro_idx, prefill_start, overlay_table) =
            tokio::task::block_in_place(|| -> Result<(u64, usize, usize, Option<Arc<Vec<DeviceBuf>>>)> {
                let mut gpu = self.gpu.lock();
                let overlay_table = gpu.overlay_dev_tables.get(&overlay_id).cloned();
                if overlay_id != BASE_OVERLAY_ID && overlay_table.is_none() {
                    return Err(anyhow!(
                        "RSI overlay {overlay_id:?} was unloaded before turn start"
                    ));
                }

                let mut reused = None;
                if effective_sid != "__auto__" {
                    if let Some(pos_idx) = gpu.warm_sessions.iter().rposition(|(cached_sid, cached)| {
                        cached_sid == &effective_sid
                            && cached.overlay_id == overlay_id
                            && prompt_ids.len() > cached.tokens.len()
                            && prompt_ids.starts_with(&cached.tokens)
                    }) {
                        let (_, cached) = gpu.warm_sessions.remove(pos_idx).unwrap();
                        cached_prompt_tokens = cached.tokens.len();
                        reused = Some((cached.slot_id, cached.micro_idx, cached.tokens.len()));
                    }
                }
                if reused.is_none() {
                    // Find longest matching cached prefix (handles exact repeat, shared system prompt, & anonymous follow-up!)
                    let best_idx = gpu
                        .warm_sessions
                        .iter()
                        .enumerate()
                        .filter(|(_, (_, cached))| {
                            cached.overlay_id == overlay_id
                                && prompt_ids.len() > cached.tokens.len()
                                && cached.tokens.len() >= 16
                                && prompt_ids.starts_with(&cached.tokens)
                        })
                        .max_by_key(|(_, (_, cached))| cached.tokens.len())
                        .map(|(idx, _)| idx);
                    if let Some(idx) = best_idx {
                        let is_pfx = gpu.warm_sessions[idx].0.starts_with("__pfx__:");
                        let same_auto = gpu.warm_sessions[idx].0 == "__auto__" && effective_sid == "__auto__";
                        if same_auto && !is_pfx {
                            // Move anonymous follow-up slot in-place (zero copy)
                            let (_, cached) = gpu.warm_sessions.remove(idx).unwrap();
                            cached_prompt_tokens = cached.tokens.len();
                            reused = Some((cached.slot_id, cached.micro_idx, cached.tokens.len()));
                        } else {
                            // Immutable CoW fork from prefix snapshot (or cross-session prefix): keeps snapshot reusable!
                            let src_slot = gpu.warm_sessions[idx].1.slot_id;
                            let src_micro = gpu.warm_sessions[idx].1.micro_idx;
                            let src_len = gpu.warm_sessions[idx].1.tokens.len();
                            // Touch LRU position
                            if let Some(entry) = gpu.warm_sessions.remove(idx) {
                                gpu.warm_sessions.push_back(entry);
                            }
                            if let Ok(child) = self.kv.fork_slot(src_slot) {
                                let child_slot = child.id();
                                let mut fork_guard = ForkSlotGuard::new(&self.kv, child_slot);
                                let child_micro = child.micro_state_id.as_u32() as usize;
                                let GpuRuntime {
                                    ref exec,
                                    ref mut micro_pool,
                                    ref mut dflash2,
                                    ..
                                } = *gpu;
                                if child_micro < micro_pool.len()
                                    && src_micro < micro_pool.len()
                                    && child_micro != src_micro
                                {
                                    let (src_m, dst_m) = if src_micro < child_micro {
                                        let (a, b) = micro_pool.split_at_mut(child_micro);
                                        (&a[src_micro], &mut b[0])
                                    } else {
                                        let (a, b) = micro_pool.split_at_mut(src_micro);
                                        (&b[0], &mut a[child_micro])
                                    };
                                    src_m.copy_into(dst_m, &exec.stream)?;
                                }
                                if let Some(df) = dflash2.as_mut() {
                                    df.copy_slot(src_micro, child_micro, &exec.stream)?;
                                }
                                fork_guard.disarm();
                                cached_prompt_tokens = src_len;
                                reused = Some((child_slot, child_micro, src_len));
                            }
                        }
                    }
                }
                if let Some((sid, midx, pf_start)) = reused {
                    let needed_pages =
                        prompt_ids[pf_start..].len().div_ceil(BARBATOS_PAGE_TOKENS) + 2;
                    self.evict_warm_sessions_for_pages(&mut gpu, needed_pages, Some(sid));
                    Ok((sid, midx, pf_start, overlay_table))
                } else {
                    // Evict stale entry with the same explicit session_id if conversation diverged
                    if effective_sid != "__auto__" {
                        if let Some(stale_idx) = gpu
                            .warm_sessions
                            .iter()
                            .position(|(sid, _)| sid == &effective_sid)
                        {
                            let (_, old) = gpu.warm_sessions.remove(stale_idx).unwrap();
                            let _ = self.kv.free_slot(old.slot_id);
                        }
                    }
                    // Evict LRU warm sessions whenever micro-state pool or GPU KV pages are tight
                    let needed_pages = prompt_tokens.div_ceil(BARBATOS_PAGE_TOKENS) + 2;
                    while !gpu.warm_sessions.is_empty()
                        && (self.kv.telemetry().active_slots >= self.max_active_slots.saturating_sub(1)
                            || self.kv.telemetry().free_gpu_pages < needed_pages
                            || (self.active_turns.load(Ordering::Relaxed) >= 4
                                && self.kv.telemetry().active_slots + 2 > self.max_active_slots))
                    {
                        if let Some((_, old)) = gpu.warm_sessions.pop_front() {
                            let _ = self.kv.free_slot(old.slot_id);
                        }
                    }
                    let slot = self.kv.alloc_slot(overlay_id.0 as u64)?;
                    let new_slot_id = slot.id();
                    let new_micro = slot.micro_state_id.as_u32() as usize;
                    let mut init_guard = ForkSlotGuard::new(&self.kv, new_slot_id);
                    let GpuRuntime {
                        ref exec,
                        ref mut micro_pool,
                        ..
                    } = *gpu;
                    if new_micro < micro_pool.len() {
                        micro_pool[new_micro].zero_all(&exec.stream)?;
                    }
                    init_guard.disarm();
                    Ok((new_slot_id, new_micro, 0usize, overlay_table))
                }
            })?;

        // Shared slot lease keeps `slot_id` alive until both this turn AND any in-flight batch entry finish.
        let slot_lease = SlotLease::new(Arc::clone(&self.kv), slot_id);

        // Build page-aligned CoW prefix checkpoints (multiples of BARBATOS_PAGE_TOKENS = 16)
        // so snapshots never split a partial tail page while keeping instant repeat/shared-prefix TTFT!
        let new_prompt_slice = &prompt_ids[prefill_start..];
        let want_prefix_snap = prompt_tokens >= 32
            && new_prompt_slice.len() >= 16
            && self.active_turns.load(Ordering::Relaxed) <= 4;
        let mut checkpoints: Vec<(usize, bool)> = Vec::with_capacity(3);
        if want_prefix_snap {
            let sys_tok = self.tokenizer.special_token_id("<|message_system|>");
            let end_msg_t = self.tokenizer.special_token_id("<|end_message|>");
            let user_tok = self.tokenizer.special_token_id("<|message_user|>");
            if let Some(sys_end) = find_system_prefix_end(&prompt_ids, sys_tok, end_msg_t, user_tok) {
                let sys_aligned = (sys_end / BARBATOS_PAGE_TOKENS) * BARBATOS_PAGE_TOKENS;
                if sys_aligned >= 64 && sys_aligned > prefill_start && sys_aligned + 4 < prompt_tokens {
                    checkpoints.push((sys_aligned, true));
                }
            }
            let pfx_aligned = ((prompt_tokens - 1) / BARBATOS_PAGE_TOKENS) * BARBATOS_PAGE_TOKENS;
            if pfx_aligned > prefill_start
                && checkpoints.last().map(|&(c, _)| c).unwrap_or(0) < pfx_aligned
            {
                checkpoints.push((pfx_aligned, true));
            }
        }
        checkpoints.push((prompt_tokens, false));

        // Chunked Prefill on GPU:
        // - Short prompts (<= 256 tok) signal `prefilling_turns` for burst TTFT priority.
        // - Solo long prompts (`decoding_turns == 0`) use `PREFILL_SLICE_TOKENS_SOLO = 512` to minimize lock/sync churn.
        // - When sibling decoders are active, yields between 128-token slices so SSE streams stay smooth.
        // - Commits DFlash2 taps only on the last `DF2_PREFILL_TAIL_TOKENS` (512) tokens before each checkpoint/end!
        let greedy = req.temperature <= 0.0;
        let mut next_ready_id: Option<u32> = None;
        let mut cur_logits: Option<Vec<f32>> = None;

        struct PrefillGuard<'a>(&'a BarbatosEngine);
        impl Drop for PrefillGuard<'_> {
            fn drop(&mut self) {
                if self.0.prefilling_turns.fetch_sub(1, Ordering::AcqRel) == 1 {
                    self.0.prefill_done_notify.notify_waiters();
                }
            }
        }
        let is_short_burst = new_prompt_slice.len() <= 256;
        let _pf_guard = if is_short_burst {
            self.prefilling_turns.fetch_add(1, Ordering::AcqRel);
            Some(PrefillGuard(self))
        } else {
            None
        };
        let want_df2_prefill = self.active_turns.load(Ordering::Relaxed) <= 4;
        let df2_tail_start = prompt_tokens.saturating_sub(DF2_PREFILL_TAIL_TOKENS);
        let mut cur_pf_pos = prefill_start;
        let ms_pfx = t_req0.elapsed().as_secs_f64() * 1000.0;
        let mut ms_pf_gpu = 0.0f64;
        let mut ms_snap = 0.0f64;
        let mut ms_step1 = 0.0f64;
        let max_swa_slice = self.micro_swa_cap.saturating_sub(self.sliding_window).max(1);
        for (ckpt_end, do_snapshot) in checkpoints {
            if tx.is_closed() {
                return Ok(());
            }
            if ckpt_end <= cur_pf_pos {
                continue;
            }
            let seg_slice = &prompt_ids[cur_pf_pos..ckpt_end];
            let seg_pages = seg_slice.len().div_ceil(BARBATOS_PAGE_TOKENS) + 1;
            if self.kv.telemetry().free_gpu_pages < seg_pages {
                tokio::task::block_in_place(|| {
                    let mut gpu = self.gpu.lock();
                    self.evict_warm_sessions_for_pages(&mut gpu, seg_pages, Some(slot_id));
                });
            }
            let _ = self.kv.append_tokens(slot_id, seg_slice)?;
            let (page_ids, page_encs) = self.kv.page_table_for_cuda(slot_id)?;
            let is_final_ckpt = ckpt_end == prompt_tokens;
            let mut seg_off = 0usize;
            while seg_off < seg_slice.len() {
                if tx.is_closed() {
                    return Ok(());
                }
                let busy = self.decoding_turns.load(Ordering::Relaxed) > 0
                    || self.active_turns.load(Ordering::Relaxed) > 1;
                let slice_cap = if busy {
                    PREFILL_SLICE_TOKENS.min(max_swa_slice)
                } else {
                    PREFILL_SLICE_TOKENS_SOLO.min(max_swa_slice)
                };
                let rem = seg_slice.len() - seg_off;
                let take = rem.min(slice_cap);
                let is_last_slice_of_ckpt = seg_off + take == seg_slice.len();
                let is_final_slice = is_final_ckpt && is_last_slice_of_ckpt;
                let slice_toks = &seg_slice[seg_off..seg_off + take];
                let slice_pos0 = cur_pf_pos + seg_off;
                let reset_df2 = slice_pos0 == 0;
                let need_df2_this_slice = want_df2_prefill
                    && (slice_pos0 + take > df2_tail_start
                        || (do_snapshot && slice_pos0 + take > ckpt_end.saturating_sub(128)));

                tokio::task::block_in_place(|| -> Result<()> {
                    let mut gpu = self.gpu.lock();
                    {
                        let res2_ids = page_ids.clone();
                        let GpuRuntime {
                            ref mut exec,
                            ref mut arena,
                            ref mut micro_pool,
                            ref mut dflash2,
                            ..
                        } = *gpu;
                        self.sync_kv_cow_copies(arena, &exec.stream)?;
                        if reset_df2 {
                            if let Some(df) = dflash2.as_mut() {
                                df.reset_slot(micro_idx);
                            }
                        }
                        let ov_refs: Option<Vec<&DeviceBuf>> = overlay_table
                            .as_ref()
                            .map(|v| v.iter().collect());
                        let df_arg = if need_df2_this_slice {
                            dflash2.as_mut().map(|df| (df, micro_idx))
                        } else {
                            None
                        };
                        if is_final_slice && slice_toks.len() == 1 {
                            // Fast 1-token CUDA-Graph final prefill step (6ms + 4B D2H instead of 25ms ungraphed + 800 KiB D2H!)
                            let ts1 = Instant::now();
                            exec.set_sampling_filter(req.top_k, req.top_p, req.min_p);
                            let tok_out = exec.decode_step_sampled_graph(
                                slice_toks[0],
                                slice_pos0,
                                &mut micro_pool[micro_idx],
                                arena,
                                &page_ids,
                                &res2_ids,
                                &page_encs,
                                ov_refs.as_deref(),
                                req.loop_mode,
                                req.temperature,
                                df_arg,
                            )?;
                            ms_step1 += ts1.elapsed().as_secs_f64() * 1000.0;
                            next_ready_id = Some(tok_out);
                        } else {
                            let tpf = Instant::now();
                            let maybe_logits = exec.forward_chunk(
                                slice_toks,
                                slice_pos0,
                                &mut micro_pool[micro_idx],
                                arena,
                                &page_ids,
                                &res2_ids,
                                &page_encs,
                                ov_refs.as_deref(),
                                req.loop_mode,
                                is_final_slice,
                                df_arg,
                            )?;
                            ms_pf_gpu += tpf.elapsed().as_secs_f64() * 1000.0;
                            if let Some(logits) = maybe_logits {
                                if greedy || self.active_turns.load(Ordering::Relaxed) >= 2 {
                                    next_ready_id = Some(sample_token_filtered(
                                        &logits,
                                        req.temperature,
                                        eff_top_k,
                                        eff_top_p,
                                        eff_min_p,
                                    ));
                                } else {
                                    cur_logits = Some(logits);
                                }
                            }
                        }
                    }

                    // Atomically publish CoW prefix snapshot BEFORE releasing `gpu.lock()` so concurrent
                    // sibling requests queued on `gpu.lock()` immediately hit this prefix without re-prefilling!
                    if is_last_slice_of_ckpt
                        && do_snapshot
                        && self.active_turns.load(Ordering::Relaxed) <= 4
                        && (self.kv.telemetry().active_slots + 2 <= self.max_active_slots
                            || !gpu.warm_sessions.is_empty())
                    {
                        let tsn = Instant::now();
                        let pfx_tokens = prompt_ids[..ckpt_end].to_vec();
                        let pfx_key = format!("__pfx__:{}:{:016x}", ckpt_end, fnv1a_tokens(&pfx_tokens));
                        if !gpu
                            .warm_sessions
                            .iter()
                            .any(|(k, c)| k == &pfx_key && c.overlay_id == overlay_id)
                        {
                            while !gpu.warm_sessions.is_empty()
                                && (gpu.warm_sessions.len() >= MAX_WARM_SESSIONS
                                    || self.kv.telemetry().active_slots + 2 > self.max_active_slots)
                            {
                                if let Some(evict_idx) = gpu
                                    .warm_sessions
                                    .iter()
                                    .position(|(k, _)| k.starts_with("__pfx__:") || k == "__auto__")
                                    .or(Some(0))
                                {
                                    if let Some((_, old)) = gpu.warm_sessions.remove(evict_idx) {
                                        if old.slot_id != slot_id {
                                            let _ = self.kv.free_slot(old.slot_id);
                                        }
                                    }
                                } else {
                                    break;
                                }
                            }
                            if self.kv.telemetry().active_slots + 2 <= self.max_active_slots {
                                if let Ok(snap_slot) = self.kv.fork_slot(slot_id) {
                                    let snap_id = snap_slot.id();
                                    let mut snap_fork_guard = ForkSlotGuard::new(&self.kv, snap_id);
                                    let snap_micro = snap_slot.micro_state_id.as_u32() as usize;
                                    let GpuRuntime {
                                        ref exec,
                                        ref mut micro_pool,
                                        ref mut dflash2,
                                        ..
                                    } = *gpu;
                                    if snap_micro < micro_pool.len()
                                        && micro_idx < micro_pool.len()
                                        && snap_micro != micro_idx
                                    {
                                        let (src_m, dst_m) = if micro_idx < snap_micro {
                                            let (a, b) = micro_pool.split_at_mut(snap_micro);
                                            (&a[micro_idx], &mut b[0])
                                        } else {
                                            let (a, b) = micro_pool.split_at_mut(micro_idx);
                                            (&b[0], &mut a[snap_micro])
                                        };
                                        src_m.copy_into(dst_m, &exec.stream)?;
                                    }
                                    if let Some(df) = dflash2.as_mut() {
                                        df.copy_slot(micro_idx, snap_micro, &exec.stream)?;
                                    }
                                    snap_fork_guard.disarm();
                                    gpu.warm_sessions.push_back((
                                        pfx_key,
                                        CachedSession {
                                            slot_id: snap_id,
                                            micro_idx: snap_micro,
                                            overlay_id,
                                            _overlay_handle: Arc::clone(&overlay_handle),
                                            _overlay_table: overlay_table.clone(),
                                            tokens: pfx_tokens,
                                            is_background: req.priority == TurnPriority::Background,
                                        },
                                    ));
                                }
                            }
                        }
                        ms_snap += tsn.elapsed().as_secs_f64() * 1000.0;
                    }
                    Ok(())
                })?;

                seg_off += take;
                if !is_final_slice {
                    if self.decoding_turns.load(Ordering::Relaxed) > 0
                        || (req.priority == TurnPriority::Background
                            && self.active_turns.load(Ordering::Relaxed) > 1)
                    {
                        // Yield briefly between slices so active decoders / interactive turns get a GPU turn!
                        tokio::time::sleep(Duration::from_millis(2)).await;
                    } else if self.active_turns.load(Ordering::Relaxed) > 1 {
                        // Fair interleaving between concurrent fleet prefillers (prevents 145K HOL starvation!)
                        tokio::task::yield_now().await;
                    }
                }
            }
            cur_pf_pos = ckpt_end;
        }
        drop(_pf_guard);
        if prof_ttft {
            eprintln!(
                "[TTFT_PROF tok={prompt_tokens} cached={cached_prompt_tokens} micro={micro_idx}] total={:.1}ms | encode={:.1}ms pfx_chk={:.1}ms pf_gpu={:.1}ms snap={:.1}ms step1={:.1}ms",
                t_req0.elapsed().as_secs_f64() * 1000.0,
                ms_tok,
                ms_pfx - ms_tok,
                ms_pf_gpu,
                ms_snap,
                ms_step1,
            );
        }
        // Defer cold-page ResidualQuant compaction until after response Done (keeps TTFT 100% unblocked!)

        let client_tool_names: HashSet<String> = req
            .tools
            .iter()
            .filter_map(|t| {
                t.get("function")
                    .unwrap_or(t)
                    .get("name")
                    .and_then(|v| v.as_str())
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            })
            .collect();

        let mut tir_fsm = TirSessionFsm::new(TirSessionConfig {
            mode: req.tir_mode,
            tier1_authorized: req.tier1_authorized,
            cwd: req.cwd.clone(),
            client_tool_names,
            kv_rollback_enabled: true,
            kv_fold_enabled: true,
            readonly_only: req.tir_readonly,
            ..TirSessionConfig::default()
        });
        let tier0 = Arc::new(Tier0Engine::new(rendered.clone()));
        let mut stream_parser = Inkling2StreamParser::new();
        let mut utf8_buf: Vec<u8> = Vec::with_capacity(64);

        let thought_tok = self
            .tokenizer
            .special_token_id("<|content_thinking|>")
            .or_else(|| self.tokenizer.special_token_id("<|content_thought|>"));
        let end_msg_tok = self.tokenizer.special_token_id("<|end_message|>");
        let end_sample_tok = Some(self.tokenizer.eos_token_id);
        let eot_tok = self.tokenizer.special_token_id("<|endoftext|>");

        let mut reason_guard = ReasoningLoopGuard::new(req.reasoning_budget_tokens);
        let mut seq_tokens = prompt_ids.clone();
        let mut completion_tokens = 0usize;
        let mut finish_reason = "length".to_string();
        let mut has_outer_tool_calls = false;
        let mut outer_tool_call_seq = 0usize;

        // Only allocate a TIR rollback snapshot when TIR is enabled (avoids stealing micro-state slots for plain chat!)
        let mut active_snapshot = SnapshotGuard::new(
            Arc::clone(&self.kv),
            if req.tir_mode != TirMode::Off {
                self.capture_tir_snapshot(slot_id, micro_idx)?
            } else {
                None
            },
        );
        let mut tokens_since_snapshot = 0usize;
        let t_decode = Instant::now();
        let remaining_ctx = self.max_context_tokens.saturating_sub(prompt_tokens);
        let max_steps = req.max_tokens.max(1).min(remaining_ctx);

        // Register this turn as actively decoding so the continuous-batch leader coalesces all active decoders!
        self.decoding_turns.fetch_add(1, Ordering::AcqRel);
        let _decoding_guard = AtomicCounterGuard(&self.decoding_turns);

        // Queue of already-verified speculative tokens ready to emit
        let mut pending_verified: std::collections::VecDeque<u32> = std::collections::VecDeque::new();

        while completion_tokens < max_steps {
            if tx.is_closed() {
                return Ok(());
            }
            let (next_id, from_pending) = if let Some(tid) = pending_verified.pop_front() {
                (tid, true)
            } else if let Some(tid) = next_ready_id.take() {
                (tid, false)
            } else {
                let logits = cur_logits.take();
                (
                    sample_token_filtered(
                        logits.as_deref().unwrap_or(&[]),
                        req.temperature,
                        eff_top_k,
                        eff_top_p,
                        eff_min_p,
                    ),
                    false,
                )
            };

            completion_tokens += 1;
            tokens_since_snapshot += 1;

            // Only `<|content_model_end_sampling|>` (eos_token_id) and `<|endoftext|>` end an Inkling 2 turn.
            // `<|end_message|>` closes a single block (thinking, text, or tool call) and MUST continue decoding!
            if Some(next_id) == end_sample_tok || Some(next_id) == eot_tok {
                let was_in_thought = stream_parser.in_thought();
                let mut flushed = Vec::new();
                if !utf8_buf.is_empty() {
                    let rem = String::from_utf8_lossy(&utf8_buf).into_owned();
                    utf8_buf.clear();
                    flushed.extend(stream_parser.feed(&rem));
                }
                flushed.extend(stream_parser.finish());
                for ev in flushed {
                    match ev {
                        Inkling2StreamEvent::Reasoning(s) => {
                            let _ = tx.send(EngineEvent::ReasoningDelta(s));
                        }
                        Inkling2StreamEvent::Content(s) => {
                            reason_guard.note_content(&s);
                            let _ = tx.send(EngineEvent::ContentDelta(s));
                        }
                        Inkling2StreamEvent::ToolCall(call) => {
                            reason_guard.note_tool_call();
                            outer_tool_call_seq += 1;
                            let _ = tx.send(EngineEvent::ToolCall(format_openai_tool_call(
                                &call,
                                outer_tool_call_seq,
                            )));
                            has_outer_tool_calls = true;
                        }
                    }
                }
                if has_outer_tool_calls {
                    finish_reason = "tool_calls".to_string();
                    break;
                }
                match reason_guard.on_stop_token(was_in_thought, false) {
                    ReasoningGuardAction::None => {
                        finish_reason = "stop".to_string();
                        break;
                    }
                    ReasoningGuardAction::WrapToModelHeader { reason, .. } => {
                        let inj_text = "<|end_message|><|message_model|>";
                        let inj_ids = self.tokenizer.encode(inj_text, true);
                        if inj_ids.is_empty()
                            || completion_tokens >= max_steps
                            || seq_tokens.len() + inj_ids.len() > self.max_context_tokens
                        {
                            finish_reason = "stop".to_string();
                            break;
                        }
                        tracing::info!(
                            reason,
                            reasoning_tokens = reason_guard.reasoning_tokens,
                            "barbatos: thinking closed before answer; opening model turn"
                        );
                        pending_verified.clear();
                        next_ready_id = None;
                        stream_parser.reset();
                        let _ = stream_parser.feed(inj_text);
                        let pos0 = seq_tokens.len();
                        let needed_pages = inj_ids.len().div_ceil(BARBATOS_PAGE_TOKENS) + 1;
                        if self.kv.telemetry().free_gpu_pages < needed_pages {
                            tokio::task::block_in_place(|| {
                                let mut gpu = self.gpu.lock();
                                self.evict_warm_sessions_for_pages(&mut gpu, needed_pages, Some(slot_id));
                            });
                        }
                        let _ = self.kv.append_tokens(slot_id, &inj_ids)?;
                        seq_tokens.extend_from_slice(&inj_ids);
                        let (pids, pencs) = self.kv.page_table_for_cuda(slot_id)?;
                        let logits = tokio::task::block_in_place(|| -> Result<Vec<f32>> {
                            let mut gpu = self.gpu.lock();
                            self.forward_chunk_synced(
                                &mut gpu,
                                &inj_ids,
                                pos0,
                                micro_idx,
                                &pids,
                                &pencs,
                                overlay_table.as_ref(),
                                req.loop_mode,
                                true,
                                true,
                            )?
                            .ok_or_else(|| anyhow!("WrapToModelHeader forward_chunk returned no logits"))
                        })?;
                        if greedy {
                            next_ready_id = Some(sample_token_filtered(
                                &logits, 0.0, eff_top_k, eff_top_p, eff_min_p,
                            ));
                        } else {
                            cur_logits = Some(logits);
                        }
                        continue;
                    }
                    ReasoningGuardAction::ForceOpenAnswer {
                        include_end_msg,
                        reason,
                    } => {
                        let inj_text = if include_end_msg {
                            "<|end_message|><|message_model|><|content_text|>"
                        } else {
                            "<|message_model|><|content_text|>"
                        };
                        let inj_ids = self.tokenizer.encode(inj_text, true);
                        if inj_ids.is_empty()
                            || completion_tokens >= max_steps
                            || seq_tokens.len() + inj_ids.len() > self.max_context_tokens
                        {
                            finish_reason = "stop".to_string();
                            break;
                        }
                        tracing::warn!(
                            reason,
                            reasoning_tokens = reason_guard.reasoning_tokens,
                            "barbatos: stop reached after thinking with no answer; opening answer block"
                        );
                        pending_verified.clear();
                        next_ready_id = None;
                        stream_parser.reset();
                        let _ = stream_parser.feed(inj_text);
                        let pos0 = seq_tokens.len();
                        let needed_pages = inj_ids.len().div_ceil(BARBATOS_PAGE_TOKENS) + 1;
                        if self.kv.telemetry().free_gpu_pages < needed_pages {
                            tokio::task::block_in_place(|| {
                                let mut gpu = self.gpu.lock();
                                self.evict_warm_sessions_for_pages(&mut gpu, needed_pages, Some(slot_id));
                            });
                        }
                        let _ = self.kv.append_tokens(slot_id, &inj_ids)?;
                        seq_tokens.extend_from_slice(&inj_ids);
                        let (pids, pencs) = self.kv.page_table_for_cuda(slot_id)?;
                        let logits = tokio::task::block_in_place(|| -> Result<Vec<f32>> {
                            let mut gpu = self.gpu.lock();
                            self.forward_chunk_synced(
                                &mut gpu,
                                &inj_ids,
                                pos0,
                                micro_idx,
                                &pids,
                                &pencs,
                                overlay_table.as_ref(),
                                req.loop_mode,
                                true,
                                true,
                            )?
                            .ok_or_else(|| anyhow!("ForceOpenAnswer forward_chunk returned no logits"))
                        })?;
                        if greedy {
                            next_ready_id = Some(sample_token_filtered(
                                &logits, 0.0, eff_top_k, eff_top_p, eff_min_p,
                            ));
                        } else {
                            cur_logits = Some(logits);
                        }
                        continue;
                    }
                }
            }

            // Incremental UTF-8 decode + Inkling-2 zero-leak block parser (handles `<|message_model|>`,
            // `<|content_thinking|>`, `<|content_text|>`, `NAME<|content_invoke_tool_json|>{...}<|end_message|>`,
            // and multi-block turns without ever leaking structural tags or tool payloads into `content`).
            let raw_bytes = self.tokenizer.token_bytes(next_id);
            let is_special_bytes = raw_bytes.starts_with(b"<|") && raw_bytes.ends_with(b"|>");
            let mut decoded_piece = String::new();
            if is_special_bytes {
                if !utf8_buf.is_empty() {
                    decoded_piece.push_str(&String::from_utf8_lossy(&utf8_buf));
                    utf8_buf.clear();
                }
                decoded_piece.push_str(&String::from_utf8_lossy(&raw_bytes));
            } else {
                utf8_buf.extend_from_slice(&raw_bytes);
                let valid_len = match std::str::from_utf8(&utf8_buf) {
                    Ok(_) => utf8_buf.len(),
                    Err(e) => e.valid_up_to(),
                };
                if valid_len > 0 {
                    if let Ok(s) = std::str::from_utf8(&utf8_buf[..valid_len]) {
                        decoded_piece.push_str(s);
                    }
                    utf8_buf.drain(..valid_len);
                }
            }

            if !decoded_piece.is_empty() {
                let events = stream_parser.feed(&decoded_piece);
                let mut emitted_any_delta = false;
                let mut pass_outcomes = Vec::new();
                let mut inject_text = String::new();
                let mut kernel_batch = Vec::new();
                let mut has_gpu_peer_call = false;
                let max_batch = tir_fsm.max_batch_size();
                let remaining_budget = tir_fsm.remaining_tir_budget();
                let mut tir_accepted = 0usize;

                for ev in events {
                    match ev {
                        Inkling2StreamEvent::Reasoning(s) => {
                            let _ = tx.send(EngineEvent::ReasoningDelta(s));
                            emitted_any_delta = true;
                        }
                        Inkling2StreamEvent::Content(s) => {
                            reason_guard.note_content(&s);
                            let _ = tx.send(EngineEvent::ContentDelta(s));
                            emitted_any_delta = true;
                        }
                        Inkling2StreamEvent::ToolCall(call) => {
                            let dec = if has_outer_tool_calls {
                                // Already emitting outer tool calls in this turn: keep parallel calls outer.
                                TirDispatchDecision::PassThroughToOuter {
                                    call,
                                    reason: "parallel outer tool call in active tool turn".to_string(),
                                }
                            } else {
                                tir_fsm.decide(&call)
                            };
                            match dec {
                                TirDispatchDecision::PassThroughToOuter { call, .. } => {
                                    if !kernel_batch.is_empty() {
                                        // Never mix outer tool calls and TIR injection in the same turn,
                                        // and never silently drop the outer call.
                                        kernel_batch.push(TirDispatchDecision::RefusedTier1 {
                                            tool_name: call.name,
                                            reason: "outer tool call deferred: cannot be batched in the same step as internal TIR calls; re-emit in the next step after reviewing these results".to_string(),
                                        });
                                    } else {
                                        reason_guard.note_tool_call();
                                        outer_tool_call_seq += 1;
                                        let _ = tx.send(EngineEvent::ToolCall(format_openai_tool_call(
                                            &call,
                                            outer_tool_call_seq,
                                        )));
                                        has_outer_tool_calls = true;
                                    }
                                }
                                other => {
                                    if tir_accepted >= max_batch {
                                        let (tool_name, _) = barbatos_tir::batch::decision_name_and_summary(&other);
                                        kernel_batch.push(TirDispatchDecision::RefusedTier1 {
                                            tool_name,
                                            reason: format!(
                                                "TIR batch size cap exceeded (max {max_batch}); re-emit in the next step"
                                            ),
                                        });
                                    } else if tir_accepted >= remaining_budget {
                                        let (tool_name, _) = barbatos_tir::batch::decision_name_and_summary(&other);
                                        kernel_batch.push(TirDispatchDecision::RefusedTier1 {
                                            tool_name,
                                            reason: format!(
                                                "TIR call budget exhausted ({}/{})",
                                                tir_fsm.total_calls() + tir_accepted,
                                                tir_fsm.config().max_tir_calls
                                            ),
                                        });
                                    } else {
                                        if matches!(
                                            other,
                                            TirDispatchDecision::ForkThink { .. }
                                                | TirDispatchDecision::MotorConsult { .. }
                                                | TirDispatchDecision::MotorDelegate { .. }
                                        ) {
                                            has_gpu_peer_call = true;
                                        }
                                        tir_accepted += 1;
                                        kernel_batch.push(other);
                                    }
                                }
                            }
                        }
                    }
                }

                if kernel_batch.is_empty() {
                    if emitted_any_delta && self.active_turns.load(Ordering::Relaxed) <= 1 {
                        tokio::task::yield_now().await;
                    }
                } else {
                    if !has_gpu_peer_call {
                        let batch_id = tir_fsm.next_batch_id();
                        let per_call_timeout = tir_fsm.per_call_timeout();
                        let exec = barbatos_tir::execute_tir_batch(
                            kernel_batch,
                            Arc::clone(&tier0),
                            self.worker_client.clone(),
                            batch_id,
                            per_call_timeout,
                        )
                        .await;
                        let _ = tx.send(EngineEvent::ReasoningDelta(exec.telemetry_block.clone()));
                        inject_text.push_str(&exec.format_inkling2_injection());
                        pass_outcomes.extend(exec.pass_outcomes());
                        tir_fsm.record_batch_journal(exec.journal_entry);
                    } else {
                        for dec in kernel_batch {
                            match dec {
                                TirDispatchDecision::InterceptTier0 {
                                    tool_name,
                                    arguments,
                                    summary,
                                } => {
                                    let t0 = Instant::now();
                                    let res = tier0.execute(&tool_name, &arguments).await;
                                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                                    let marker =
                                        format_hop_marker(&tool_name, &summary, &res.output, ms, true);
                                    let _ = tx.send(EngineEvent::ReasoningDelta(marker));
                                    inject_text.push_str(&format_inkling2_tool_result(
                                        &tool_name,
                                        &res.output,
                                    ));
                                    pass_outcomes.push(PassOutcome {
                                        tool_name,
                                        summary,
                                        output: res.output,
                                        latency_ms: ms,
                                        is_tier0: true,
                                        is_error: !res.ok,
                                    });
                                }
                                TirDispatchDecision::InterceptTier1 {
                                    tool_name,
                                    worker_method,
                                    worker_params,
                                    summary,
                                } => {
                                    let t0 = Instant::now();
                                    let (out, is_err) = if let Some(ref wc) = self.worker_client {
                                        match wc.call(&worker_method, worker_params).await {
                                            Ok(r) => (r.output, !r.ok),
                                            Err(e) => (format!("ERROR: tir_worker: {e}"), true),
                                        }
                                    } else {
                                        ("ERROR: tir_worker socket not configured".to_string(), true)
                                    };
                                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                                    let marker =
                                        format_hop_marker(&tool_name, &summary, &out, ms, false);
                                    let _ = tx.send(EngineEvent::ReasoningDelta(marker));
                                    inject_text
                                        .push_str(&format_inkling2_tool_result(&tool_name, &out));
                                    pass_outcomes.push(PassOutcome {
                                        tool_name,
                                        summary,
                                        output: out,
                                        latency_ms: ms,
                                        is_tier0: false,
                                        is_error: is_err,
                                    });
                                }
                                TirDispatchDecision::ForkThink {
                                    tasks,
                                    max_tokens: fork_max_toks,
                                    summary,
                                } => {
                                    let t0 = Instant::now();
                                    let branch_budget = fork_max_toks.clamp(16, 128);
                                    let mut summaries = Vec::new();
                                    for (ti, task) in tasks.iter().take(4).enumerate() {
                                        match tokio::task::block_in_place(|| {
                                            self.run_cow_fork_branch(
                                                slot_id,
                                                micro_idx,
                                                &seq_tokens,
                                                overlay_table.as_ref(),
                                                task,
                                                branch_budget,
                                            )
                                        }) {
                                            Ok(ans) => {
                                                summaries.push(format!("[branch {ti}]: {ans}"))
                                            }
                                            Err(e) => summaries
                                                .push(format!("[branch {ti} skipped]: {e}")),
                                        }
                                    }
                                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                                    let out = summaries.join("\n");
                                    let marker =
                                        format_hop_marker("fork_think", &summary, &out, ms, false);
                                    let _ = tx.send(EngineEvent::ReasoningDelta(marker));
                                    inject_text
                                        .push_str(&format_inkling2_tool_result("fork_think", &out));
                                    pass_outcomes.push(PassOutcome {
                                        tool_name: "fork_think".to_string(),
                                        summary,
                                        output: out,
                                        latency_ms: ms,
                                        is_tier0: false,
                                        is_error: false,
                                    });
                                }
                                TirDispatchDecision::MotorConsult {
                                    query,
                                    budget_tokens,
                                    summary,
                                } => {
                                    let t0 = Instant::now();
                                    let (out, is_err) = if let Some(peer) = self.qwen4_peer() {
                                        match peer
                                            .handle_peer_call(&query, budget_tokens, false)
                                            .await
                                        {
                                            Ok(ans) => (ans, false),
                                            Err(e) => (
                                                format!("ERROR: peer motor_consult failed: {e}"),
                                                true,
                                            ),
                                        }
                                    } else {
                                        (
                                            "ERROR: no peer motor (Qwen4) attached to this Barbatos instance"
                                                .to_string(),
                                            true,
                                        )
                                    };
                                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                                    let marker = format_hop_marker(
                                        "motor_consult",
                                        &summary,
                                        &out,
                                        ms,
                                        false,
                                    );
                                    let _ = tx.send(EngineEvent::ReasoningDelta(marker));
                                    inject_text.push_str(&format_inkling2_tool_result(
                                        "motor_consult",
                                        &out,
                                    ));
                                    pass_outcomes.push(PassOutcome {
                                        tool_name: "motor_consult".to_string(),
                                        summary,
                                        output: out,
                                        latency_ms: ms,
                                        is_tier0: false,
                                        is_error: is_err,
                                    });
                                }
                                TirDispatchDecision::MotorDelegate {
                                    subproblem,
                                    budget_tokens,
                                    summary,
                                } => {
                                    let t0 = Instant::now();
                                    let (out, is_err) = if let Some(peer) = self.qwen4_peer() {
                                        match peer
                                            .handle_peer_call(&subproblem, budget_tokens, true)
                                            .await
                                        {
                                            Ok(ans) => (ans, false),
                                            Err(e) => (
                                                format!("ERROR: peer motor_delegate failed: {e}"),
                                                true,
                                            ),
                                        }
                                    } else {
                                        (
                                            "ERROR: no peer motor (Qwen4) attached to this Barbatos instance"
                                                .to_string(),
                                            true,
                                        )
                                    };
                                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                                    let marker = format_hop_marker(
                                        "motor_delegate",
                                        &summary,
                                        &out,
                                        ms,
                                        false,
                                    );
                                    let _ = tx.send(EngineEvent::ReasoningDelta(marker));
                                    inject_text.push_str(&format_inkling2_tool_result(
                                        "motor_delegate",
                                        &out,
                                    ));
                                    pass_outcomes.push(PassOutcome {
                                        tool_name: "motor_delegate".to_string(),
                                        summary,
                                        output: out,
                                        latency_ms: ms,
                                        is_tier0: false,
                                        is_error: is_err,
                                    });
                                }
                                TirDispatchDecision::InterceptTier1Calc {
                                    tool_name,
                                    code,
                                    summary,
                                } => {
                                    let t0 = Instant::now();
                                    let res = tier0
                                        .execute("python_calc", &serde_json::json!({"code": code}))
                                        .await;
                                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                                    let marker = format_hop_marker(
                                        &tool_name,
                                        &summary,
                                        &res.output,
                                        ms,
                                        false,
                                    );
                                    let _ = tx.send(EngineEvent::ReasoningDelta(marker));
                                    inject_text.push_str(&format_inkling2_tool_result(
                                        &tool_name,
                                        &res.output,
                                    ));
                                    pass_outcomes.push(PassOutcome {
                                        tool_name,
                                        summary,
                                        output: res.output,
                                        latency_ms: ms,
                                        is_tier0: false,
                                        is_error: !res.ok,
                                    });
                                }
                                TirDispatchDecision::RefusedTier1 { tool_name, reason } => {
                                    let out = format!("POLICY_DENIED: {reason}");
                                    let marker =
                                        format_hop_marker(&tool_name, "refused", &out, 0.1, false);
                                    let _ = tx.send(EngineEvent::ReasoningDelta(marker));
                                    inject_text
                                        .push_str(&format_inkling2_tool_result(&tool_name, &out));
                                    pass_outcomes.push(PassOutcome {
                                        tool_name,
                                        summary: "refused".to_string(),
                                        output: out,
                                        latency_ms: 0.1,
                                        is_tier0: false,
                                        is_error: true,
                                    });
                                }
                                TirDispatchDecision::PassThroughToOuter { .. } => {}
                            }
                        }
                    }

                    if !pass_outcomes.is_empty() {
                        pending_verified.clear();
                        next_ready_id = None;
                        utf8_buf.clear();
                        stream_parser.reset();
                        let kv_act = tir_fsm.record_pass(&pass_outcomes, tokens_since_snapshot);
                        let mut rolled_back = false;
                        match kv_act {
                            KvAction::Rollback {
                                tombstone_block,
                                telemetry_marker,
                                ..
                            } => {
                                if let Some(snap) = active_snapshot.as_ref() {
                                    if self.kv.rollback_slot(slot_id, snap).is_ok() {
                                        let snap_micro = snap.micro_state_id.as_u32() as usize;
                                        let snap_seq_len = snap.seq_len;
                                        tokio::task::block_in_place(|| -> Result<()> {
                                            let mut gpu = self.gpu.lock();
                                            if snap_micro < gpu.micro_pool.len() && snap_micro != micro_idx {
                                                let GpuRuntime {
                                                    ref exec,
                                                    ref mut micro_pool,
                                                    ..
                                                } = *gpu;
                                                let (src, dst) = if snap_micro < micro_idx {
                                                    let (a, b) = micro_pool.split_at_mut(micro_idx);
                                                    (&a[snap_micro], &mut b[0])
                                                } else {
                                                    let (a, b) = micro_pool.split_at_mut(snap_micro);
                                                    (&b[0], &mut a[micro_idx])
                                                };
                                                src.copy_into(dst, &exec.stream)?;
                                                exec.stream.sync()?;
                                            }
                                            if let Some(df) = gpu.dflash2.as_mut() {
                                                df.truncate_hi(micro_idx, snap_seq_len);
                                            }
                                            Ok(())
                                        })?;
                                        seq_tokens.truncate(snap_seq_len);
                                        let _ = tx.send(EngineEvent::ReasoningDelta(telemetry_marker));
                                        inject_text = format!("{tombstone_block}\n");
                                        rolled_back = true;
                                    }
                                }
                            }
                            KvAction::Fold {
                                telemetry_marker,
                                ..
                            } => {
                                let pages = self.kv.slot_pages(slot_id).unwrap_or_default();
                                if pages.len() > 4 {
                                    let _ = self.kv.fold_slot_range(
                                        slot_id,
                                        0..pages.len() - 2,
                                        PageEncoding::LoopAnchorShared,
                                    );
                                }
                                let _ = tx.send(EngineEvent::ReasoningDelta(telemetry_marker));
                            }
                            KvAction::None => {}
                        }

                        if !inject_text.is_empty() {
                            let mut inj_ids = Vec::new();
                            if !from_pending && !rolled_back {
                                inj_ids.push(next_id);
                            }
                            inj_ids.extend_from_slice(&self.tokenizer.encode(&inject_text, true));
                            if !inj_ids.is_empty()
                                && seq_tokens.len() + inj_ids.len() <= self.max_context_tokens
                            {
                                let pos0 = seq_tokens.len();
                                let needed_pages = inj_ids.len().div_ceil(BARBATOS_PAGE_TOKENS) + 1;
                                if self.kv.telemetry().free_gpu_pages < needed_pages {
                                    tokio::task::block_in_place(|| {
                                        let mut gpu = self.gpu.lock();
                                        self.evict_warm_sessions_for_pages(
                                            &mut gpu,
                                            needed_pages,
                                            Some(slot_id),
                                        );
                                    });
                                }
                                let _ = self.kv.append_tokens(slot_id, &inj_ids)?;
                                seq_tokens.extend_from_slice(&inj_ids);
                                let (pids, pencs) = self.kv.page_table_for_cuda(slot_id)?;
                                let logits = tokio::task::block_in_place(|| -> Result<Vec<f32>> {
                                    let mut gpu = self.gpu.lock();
                                    self.forward_chunk_synced(
                                        &mut gpu,
                                        &inj_ids,
                                        pos0,
                                        micro_idx,
                                        &pids,
                                        &pencs,
                                        overlay_table.as_ref(),
                                        req.loop_mode,
                                        true,
                                        true,
                                    )?
                                    .ok_or_else(|| {
                                        anyhow!("TIR injection forward_chunk returned no logits")
                                    })
                                })?;
                                if greedy {
                                    next_ready_id = Some(sample_token_filtered(
                                        &logits, 0.0, eff_top_k, eff_top_p, eff_min_p,
                                    ));
                                } else {
                                    cur_logits = Some(logits);
                                }
                                active_snapshot.clear();
                                active_snapshot
                                    .replace(self.capture_tir_snapshot(slot_id, micro_idx)?);
                                tokens_since_snapshot = 0;
                                continue;
                            } else if seq_tokens.len() + inj_ids.len() > self.max_context_tokens {
                                finish_reason = "length".to_string();
                                break;
                            }
                        }
                    }
                }
            }

            // Check reasoning cycle / budget guard when safely aligned at a non-speculative boundary.
            if stream_parser.in_thought() && Some(next_id) != thought_tok {
                let guard_act =
                    reason_guard.on_reasoning_token(next_id, !from_pending && pending_verified.is_empty());
                if !matches!(guard_act, ReasoningGuardAction::None) {
                    let (inj_text, log_label, detail) = match guard_act {
                        ReasoningGuardAction::WrapToModelHeader { reason, detail } => (
                            "<|end_message|><|message_model|>",
                            reason,
                            detail,
                        ),
                        ReasoningGuardAction::ForceOpenAnswer {
                            include_end_msg,
                            reason,
                        } => (
                            if include_end_msg {
                                "<|end_message|><|message_model|><|content_text|>"
                            } else {
                                "<|message_model|><|content_text|>"
                            },
                            reason,
                            reason_guard.reasoning_tokens,
                        ),
                        ReasoningGuardAction::None => unreachable!(),
                    };
                    let mut inj_ids = Vec::with_capacity(8);
                    inj_ids.push(next_id);
                    inj_ids.extend_from_slice(&self.tokenizer.encode(inj_text, true));
                    if seq_tokens.len() + inj_ids.len() > self.max_context_tokens {
                        finish_reason = "length".to_string();
                        break;
                    }
                    tracing::warn!(
                        reason = log_label,
                        detail,
                        reasoning_tokens = reason_guard.reasoning_tokens,
                        "barbatos: forcing wrap out of reasoning"
                    );
                    next_ready_id = None;
                    if !utf8_buf.is_empty() {
                        let rem = String::from_utf8_lossy(&utf8_buf).into_owned();
                        utf8_buf.clear();
                        for ev in stream_parser.feed(&rem) {
                            if let Inkling2StreamEvent::Reasoning(s) = ev {
                                let _ = tx.send(EngineEvent::ReasoningDelta(s));
                            }
                        }
                    }
                    for ev in stream_parser.feed(inj_text) {
                        if let Inkling2StreamEvent::Reasoning(s) = ev {
                            let _ = tx.send(EngineEvent::ReasoningDelta(s));
                        }
                    }
                    let pos0 = seq_tokens.len();
                    let needed_pages = inj_ids.len().div_ceil(BARBATOS_PAGE_TOKENS) + 1;
                    if self.kv.telemetry().free_gpu_pages < needed_pages {
                        tokio::task::block_in_place(|| {
                            let mut gpu = self.gpu.lock();
                            self.evict_warm_sessions_for_pages(&mut gpu, needed_pages, Some(slot_id));
                        });
                    }
                    let _ = self.kv.append_tokens(slot_id, &inj_ids)?;
                    seq_tokens.extend_from_slice(&inj_ids);
                    let (pids, pencs) = self.kv.page_table_for_cuda(slot_id)?;
                    let logits = tokio::task::block_in_place(|| -> Result<Vec<f32>> {
                        let mut gpu = self.gpu.lock();
                        self.forward_chunk_synced(
                            &mut gpu,
                            &inj_ids,
                            pos0,
                            micro_idx,
                            &pids,
                            &pencs,
                            overlay_table.as_ref(),
                            req.loop_mode,
                            true,
                            true,
                        )?
                        .ok_or_else(|| anyhow!("ReasoningGuard forward_chunk returned no logits"))
                    })?;
                    if greedy {
                        next_ready_id = Some(sample_token_filtered(
                            &logits, 0.0, eff_top_k, eff_top_p, eff_min_p,
                        ));
                    } else {
                        cur_logits = Some(logits);
                    }
                    continue;
                }
            }

            // If we still have pre-verified speculative tokens OR a bonus token ready, keep emitting without extra GPU step!
            if !pending_verified.is_empty() || next_ready_id.is_some() {
                continue;
            }

            if completion_tokens >= max_steps {
                break;
            }

            // Advance GPU state!
            let pos = seq_tokens.len();
            if pos >= self.max_context_tokens {
                finish_reason = "length".to_string();
                break;
            }
            let use_continuous_batch = self.decoding_turns.load(Ordering::Relaxed) >= 2
                && !matches!(req.loop_mode, LoopScheduleMode::Contrastive { .. });

            if use_continuous_batch {
                // Multi-user Continuous Batching (c=2..4 auto-upgrades to Batched DFlash2; c=5..16 pure B-row!)
                let rem = max_steps
                    .saturating_sub(completion_tokens + 1)
                    .min(self.max_context_tokens.saturating_sub(pos + 1));
                let rep = self
                    .submit_batch_decode(
                        slot_id,
                        Arc::clone(&slot_lease),
                        next_id,
                        pos,
                        micro_idx,
                        rem,
                        req.temperature,
                        eff_top_k,
                        eff_top_p,
                        eff_min_p,
                        overlay_id,
                        Arc::clone(&overlay_handle),
                        overlay_table.clone(),
                        req.loop_mode,
                    )
                    .await?;
                seq_tokens.push(next_id);
                for d_tok in rep.accepted_drafts {
                    pending_verified.push_back(d_tok);
                    if Some(d_tok) != end_sample_tok && Some(d_tok) != eot_tok {
                        seq_tokens.push(d_tok);
                    }
                }
                next_ready_id = Some(rep.next_token);
            } else {
                // Single-stream CUDA-Graph decode + DFlash2 Block-8 (exact greedy when temp<=0,
                // exact GPU top-k/top-p/min-p when temp>0 -> zero 800 KiB D2H logits!)
                let rem = max_steps
                    .saturating_sub(completion_tokens + 1)
                    .min(self.max_context_tokens.saturating_sub(pos + 1));
                let allow_spec = req.loop_mode == LoopScheduleMode::Exact && rem >= 2;
                // 1. Real 5-layer GPU DFlash2 Block-8 drafter when single-stream, loaded & eligible!
                let draft = if allow_spec {
                    tokio::task::block_in_place(|| -> Result<Vec<u32>> {
                        let mut gpu = self.gpu.lock();
                        let GpuRuntime {
                            ref exec,
                            ref mut dflash2,
                            ..
                        } = *gpu;
                        if let Some(df) = dflash2.as_mut() {
                            if df.can_draft(micro_idx, pos) {
                                df.draft_block(micro_idx, next_id, pos, rem.min(DF2_MAX_DRAFTS), &exec.weights, &exec.stream)
                            } else {
                                Ok(Vec::new())
                            }
                        } else {
                            Ok(Vec::new())
                        }
                    })?
                } else {
                    Vec::new()
                };

                if !draft.is_empty() {
                    let mut window = Vec::with_capacity(1 + draft.len());
                    window.push(next_id);
                    window.extend_from_slice(&draft);

                    // Hold `self.gpu.lock()` continuously across `verify_window_sampled` ->
                    // `commit_spec_verify` -> `commit_taps` so sibling requests cannot clobber
                    // `dflash2.tap_buf` or `exec.scratch.pos_dev` between verify and tap commit!
                    let (accepted, matched_total, bonus) =
                        tokio::task::block_in_place(|| -> Result<(usize, usize, u32)> {
                            let mut gpu = self.gpu.lock();
                            let needed_pages = window.len().div_ceil(BARBATOS_PAGE_TOKENS) + 1;
                            self.evict_warm_sessions_for_pages(&mut gpu, needed_pages, Some(slot_id));

                            let (reserved, pids, pencs) =
                                self.kv.begin_spec_verify(slot_id, window.len())?;
                            let mut reserve_guard = SpecReserveGuard::new(Arc::clone(&self.kv), reserved);

                            gpu.spec_stats.dflash2_blocks += 1;
                            gpu.spec_stats.dflash2_proposed_tokens += draft.len() as u64;
                            let r2 = pids.clone();
                            let ov_refs: Option<Vec<&DeviceBuf>> = overlay_table
                                .as_ref()
                                .map(|v| v.iter().collect());

                            let verified = {
                                let GpuRuntime {
                                    ref mut exec,
                                    ref mut arena,
                                    ref mut micro_pool,
                                    ref dflash2,
                                    ..
                                } = *gpu;
                                self.sync_kv_cow_copies(arena, &exec.stream)?;
                                exec.set_sampling_filter(req.top_k, req.top_p, req.min_p);
                                exec.verify_window_sampled(
                                    &window,
                                    pos,
                                    &mut micro_pool[micro_idx],
                                    arena,
                                    &pids,
                                    &r2,
                                    &pencs,
                                    ov_refs.as_deref(),
                                    req.loop_mode,
                                    req.temperature,
                                    dflash2.as_ref(),
                                )?
                            };

                            // Commit anchor `next_id` + all matching draft tokens.
                            // Commit `<|end_message|>` and pause spec window right after it so TIR injection
                            // never collides with post-tag draft tokens; never commit past turn-ending EOS.
                            let mut accepted = 0usize;
                            let mut matched_total = 0usize;
                            for (i, &d_tok) in draft.iter().enumerate() {
                                if verified[i] == d_tok {
                                    matched_total += 1;
                                    if Some(d_tok) == end_sample_tok || Some(d_tok) == eot_tok {
                                        break;
                                    }
                                    accepted += 1;
                                    if Some(d_tok) == end_msg_tok {
                                        break;
                                    }
                                } else {
                                    break;
                                }
                            }
                            let accepted_slice = &window[..1 + accepted];
                            let _ = self.kv.commit_spec_verify(
                                slot_id,
                                accepted_slice,
                                reserve_guard.take(),
                            )?;

                            gpu.spec_stats.dflash2_accepted_tokens += matched_total as u64;
                            let GpuRuntime {
                                ref exec,
                                ref mut dflash2,
                                ..
                            } = *gpu;
                            if let Some(df) = dflash2.as_mut() {
                                df.commit_taps(micro_idx, exec.pos_dev(), 0, 1 + accepted, pos, &exec.stream)?;
                                exec.stream.sync()?;
                            }
                            Ok((accepted, matched_total, verified[matched_total]))
                        })?;

                    for &d_tok in &draft[..matched_total] {
                        pending_verified.push_back(d_tok);
                    }
                    seq_tokens.extend_from_slice(&window[..1 + accepted]);
                    next_ready_id = Some(bonus);
                } else {
                    // Ultra-fast CUDA-Graph single-token decode (1 cudaGraphLaunch + 4B D2H for ALL temperatures!)
                    if self.kv.telemetry().free_gpu_pages < 2 {
                        tokio::task::block_in_place(|| {
                            let mut gpu = self.gpu.lock();
                            self.evict_warm_sessions_for_pages(&mut gpu, 2, Some(slot_id));
                        });
                    }
                    let _ = self.kv.append_tokens(slot_id, &[next_id])?;
                    seq_tokens.push(next_id);
                    let (pids, pencs) = self.kv.page_table_for_cuda(slot_id)?;
                    let pred = tokio::task::block_in_place(|| -> Result<u32> {
                        let mut gpu = self.gpu.lock();
                        let r2 = pids.clone();
                        let GpuRuntime {
                            ref mut exec,
                            ref mut arena,
                            ref mut micro_pool,
                            ref mut dflash2,
                            ..
                        } = *gpu;
                        self.sync_kv_cow_copies(arena, &exec.stream)?;
                        let ov_refs: Option<Vec<&DeviceBuf>> = overlay_table
                            .as_ref()
                            .map(|v| v.iter().collect());
                        exec.set_sampling_filter(req.top_k, req.top_p, req.min_p);
                        exec.decode_step_sampled_graph(
                            next_id,
                            pos,
                            &mut micro_pool[micro_idx],
                            arena,
                            &pids,
                            &r2,
                            &pencs,
                            ov_refs.as_deref(),
                            req.loop_mode,
                            req.temperature,
                            dflash2.as_mut().map(|df| (df, micro_idx)),
                        )
                    })?;
                    next_ready_id = Some(pred);
                }
            }

            // Cold-page ResidualQuant compaction runs asynchronously after `EngineEvent::Done` so it
            // never stalls mid-decode streaming throughput on cold long prompts!
        }

        // Flush any buffered bytes/events if the loop terminated by `max_steps` rather than EOS.
        {
            let mut tail_events = Vec::new();
            if !utf8_buf.is_empty() {
                let rem = String::from_utf8_lossy(&utf8_buf).into_owned();
                utf8_buf.clear();
                tail_events.extend(stream_parser.feed(&rem));
            }
            tail_events.extend(stream_parser.finish());
            for ev in tail_events {
                match ev {
                    Inkling2StreamEvent::Reasoning(s) => {
                        let _ = tx.send(EngineEvent::ReasoningDelta(s));
                    }
                    Inkling2StreamEvent::Content(s) => {
                        let _ = tx.send(EngineEvent::ContentDelta(s));
                    }
                    Inkling2StreamEvent::ToolCall(call) => {
                        outer_tool_call_seq += 1;
                        let _ = tx.send(EngineEvent::ToolCall(format_openai_tool_call(
                            &call,
                            outer_tool_call_seq,
                        )));
                        has_outer_tool_calls = true;
                    }
                }
            }
            if has_outer_tool_calls && finish_reason == "stop" {
                finish_reason = "tool_calls".to_string();
            }
        }

        active_snapshot.clear();

        // Preserve up to MAX_WARM_SESSIONS LRU warm multi-turn sessions (keeps multi-tab Modesty instant without starving c=16!).
        // Background turns never evict interactive sessions; interactive turns evict background sessions first.
        let mut kept_warm = false;
        if !tx.is_closed()
            && (req.session_id.is_some() || seq_tokens.len() >= 128)
            && self.active_turns.load(Ordering::Relaxed) <= MAX_WARM_SESSIONS
            && self.kv.telemetry().active_slots <= self.max_active_slots.saturating_sub(1)
        {
            let sid = effective_sid;
            let is_bg = req.priority == TurnPriority::Background;
            kept_warm = tokio::task::block_in_place(|| {
                let mut gpu = self.gpu.lock();
                if let Some(dup_idx) = gpu.warm_sessions.iter().position(|(k, _)| k == &sid) {
                    let (_, old) = gpu.warm_sessions.remove(dup_idx).unwrap();
                    if old.slot_id != slot_id {
                        let _ = self.kv.free_slot(old.slot_id);
                    }
                }
                let can_insert = if gpu.warm_sessions.len() < MAX_WARM_SESSIONS {
                    true
                } else if is_bg {
                    // Background turn may only evict another background warm session.
                    if let Some(bg_idx) = gpu.warm_sessions.iter().position(|(_, s)| s.is_background) {
                        let (_, old) = gpu.warm_sessions.remove(bg_idx).unwrap();
                        if old.slot_id != slot_id {
                            let _ = self.kv.free_slot(old.slot_id);
                        }
                        true
                    } else {
                        false
                    }
                } else {
                    // Interactive turn prefers evicting background sessions first, then LRU.
                    let evict_idx = gpu
                        .warm_sessions
                        .iter()
                        .position(|(_, s)| s.is_background)
                        .unwrap_or(0);
                    if let Some((_, old)) = gpu.warm_sessions.remove(evict_idx) {
                        if old.slot_id != slot_id {
                            let _ = self.kv.free_slot(old.slot_id);
                        }
                    }
                    true
                };
                if can_insert {
                    gpu.warm_sessions.push_back((
                        sid,
                        CachedSession {
                            slot_id,
                            micro_idx,
                            overlay_id,
                            _overlay_handle: Arc::clone(&overlay_handle),
                            _overlay_table: overlay_table.clone(),
                            tokens: seq_tokens,
                            is_background: is_bg,
                        },
                    ));
                    slot_lease.mark_kept();
                    true
                } else {
                    false
                }
            });
        }

        let elapsed_s = t_decode.elapsed().as_secs_f64().max(1e-6);
        let passes_per_tok = match req.loop_mode {
            LoopScheduleMode::Passes(p) => p.max(1),
            LoopScheduleMode::Exact | LoopScheduleMode::Contrastive { .. } => self.base_loop_passes,
        };
        let loop_mode_str = match req.loop_mode {
            LoopScheduleMode::Exact => "exact",
            LoopScheduleMode::Contrastive { .. } => "contrastive",
            LoopScheduleMode::Passes(1) => "pass1",
            LoopScheduleMode::Passes(2) => "pass2",
            LoopScheduleMode::Passes(_) => "custom",
        };
        let uncached_prompt = prompt_tokens.saturating_sub(cached_prompt_tokens);
        let loop_passes = (uncached_prompt + completion_tokens).saturating_mul(passes_per_tok);
        let _ = tx.send(EngineEvent::Usage {
            prompt_tokens,
            completion_tokens,
            cached_prompt_tokens,
            decode_tps: completion_tokens as f64 / elapsed_s,
            tir_hops: tir_fsm.hops().len(),
            kv_rollbacks: tir_fsm.rollback_count(),
            kv_folds: tir_fsm.fold_count(),
            loop_passes,
            overlay_id: overlay_id.0,
            loop_mode: loop_mode_str.to_string(),
        });
        let _ = tx.send(EngineEvent::Done { finish_reason });
        if self.auto_residual_compact && kept_warm {
            let _ = tokio::task::block_in_place(|| self.compact_cold_pages_for_slot(slot_id));
        }
        Ok(())
    }

    /// Runs a real CoW-forked child reasoning branch sharing 100% of parent's full-attention KV pages!
    fn run_cow_fork_branch(
        &self,
        parent_slot_id: u64,
        parent_micro_idx: usize,
        parent_tokens: &[u32],
        overlay_table: Option<&Arc<Vec<DeviceBuf>>>,
        sub_task: &str,
        max_tokens: usize,
    ) -> Result<String> {
        let child = self.kv.fork_slot(parent_slot_id)?;
        let child_slot_id = child.id();
        let child_micro_idx = child.micro_state_id.as_u32() as usize;
        let _child_guard = ForkSlotGuard::new(&self.kv, child_slot_id);

        let prompt_suffix = format!(
            "\n<|message_user|><|content_text|>[fork_think sub-task]: {sub_task}<|end_message|><|message_model|><|content_text|>"
        );
        let suffix_ids = self.tokenizer.encode(&prompt_suffix, true);
        if suffix_ids.is_empty() {
            return Err(anyhow!("fork_think suffix encoded to 0 tokens"));
        }
        if parent_tokens.len() + suffix_ids.len() >= self.max_context_tokens {
            return Err(anyhow!("fork_think branch exceeds max_context_tokens"));
        }
        let needed_pages = suffix_ids.len().div_ceil(BARBATOS_PAGE_TOKENS) + 2;
        if self.kv.telemetry().free_gpu_pages < needed_pages {
            let mut gpu = self.gpu.lock();
            self.evict_warm_sessions_for_pages(&mut gpu, needed_pages, Some(parent_slot_id));
        }
        let _ = self.kv.append_tokens(child_slot_id, &suffix_ids)?;
        let (mut pids, mut pencs) = self.kv.page_table_for_cuda(child_slot_id)?;

        let mut cur_tok = {
            let mut gpu = self.gpu.lock();
            if child_micro_idx < gpu.micro_pool.len() && child_micro_idx != parent_micro_idx {
                let GpuRuntime {
                    ref exec,
                    ref mut micro_pool,
                    ..
                } = *gpu;
                let (src, dst) = if parent_micro_idx < child_micro_idx {
                    let (a, b) = micro_pool.split_at_mut(child_micro_idx);
                    (&a[parent_micro_idx], &mut b[0])
                } else {
                    let (a, b) = micro_pool.split_at_mut(parent_micro_idx);
                    (&b[0], &mut a[child_micro_idx])
                };
                src.copy_into(dst, &exec.stream)?;
            }
            let logits = self
                .forward_chunk_synced(
                    &mut gpu,
                    &suffix_ids,
                    parent_tokens.len(),
                    child_micro_idx,
                    &pids,
                    &pencs,
                    overlay_table,
                    LoopScheduleMode::Exact,
                    true,
                    false,
                )?
                .ok_or_else(|| anyhow!("fork_think forward_chunk returned no logits"))?;
            sample_token_filtered(&logits, 0.0, 40, 1.0, 0.0)
        };

        let end_msg = self.tokenizer.special_token_id("<|end_message|>");
        let eos = self.tokenizer.eos_token_id;
        let mut pos = parent_tokens.len() + suffix_ids.len();
        let branch_steps = max_tokens.min(self.max_context_tokens.saturating_sub(pos));
        let mut out_ids = Vec::with_capacity(branch_steps);

        for _ in 0..branch_steps {
            if cur_tok == eos || Some(cur_tok) == end_msg {
                break;
            }
            out_ids.push(cur_tok);
            let _ = self.kv.append_tokens(child_slot_id, &[cur_tok])?;
            let (np, ne) = self.kv.page_table_for_cuda(child_slot_id)?;
            pids = np;
            pencs = ne;
            let mut gpu = self.gpu.lock();
            let r2 = pids.clone();
            let GpuRuntime {
                ref mut exec,
                ref mut arena,
                ref mut micro_pool,
                ..
            } = *gpu;
            self.sync_kv_cow_copies(arena, &exec.stream)?;
            let ov_refs: Option<Vec<&DeviceBuf>> = overlay_table.map(|v| v.iter().collect());
            cur_tok = exec.decode_step_greedy_graph(
                cur_tok,
                pos,
                &mut micro_pool[child_micro_idx],
                arena,
                &pids,
                &r2,
                &pencs,
                ov_refs.as_deref(),
                LoopScheduleMode::Exact,
                None,
            )?;
            pos += 1;
        }
        Ok(self.tokenizer.decode(&out_ids, true).trim().to_string())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_chunk_synced(
        &self,
        gpu: &mut GpuRuntime,
        tokens: &[u32],
        pos0: usize,
        micro_idx: usize,
        page_ids: &[u32],
        page_encs: &[u8],
        overlay_table: Option<&Arc<Vec<DeviceBuf>>>,
        loop_mode: LoopScheduleMode,
        compute_logits: bool,
        use_dflash2: bool,
    ) -> Result<Option<Vec<f32>>> {
        let r2 = page_ids.to_vec();
        let GpuRuntime {
            ref mut exec,
            ref mut arena,
            ref mut micro_pool,
            ref mut dflash2,
            ..
        } = *gpu;
        self.sync_kv_cow_copies(arena, &exec.stream)?;
        let ov_refs: Option<Vec<&DeviceBuf>> = overlay_table.map(|v| v.iter().collect());
        let df_arg = if use_dflash2 {
            dflash2.as_mut().map(|df| (df, micro_idx))
        } else {
            None
        };
        exec.forward_chunk(
            tokens,
            pos0,
            &mut micro_pool[micro_idx],
            arena,
            page_ids,
            &r2,
            page_encs,
            ov_refs.as_deref(),
            loop_mode,
            compute_logits,
            df_arg,
        )
    }

    /// Allocates a TIR `KvSnapshot` AND copies GPU micro-state (`micro_idx -> snap_micro`) + syncs stream.
    fn capture_tir_snapshot(&self, slot_id: u64, micro_idx: usize) -> Result<Option<KvSnapshot>> {
        let Ok(snap) = self.kv.snapshot_slot(slot_id) else {
            return Ok(None);
        };
        let snap_micro = snap.micro_state_id.as_u32() as usize;
        let mut guard = SnapshotGuard::new(Arc::clone(&self.kv), Some(snap));
        tokio::task::block_in_place(|| -> Result<()> {
            let mut gpu = self.gpu.lock();
            let GpuRuntime {
                ref exec,
                ref mut micro_pool,
                ..
            } = *gpu;
            if snap_micro < micro_pool.len() && micro_idx < micro_pool.len() && snap_micro != micro_idx {
                let (src, dst) = if micro_idx < snap_micro {
                    let (a, b) = micro_pool.split_at_mut(snap_micro);
                    (&a[micro_idx], &mut b[0])
                } else {
                    let (a, b) = micro_pool.split_at_mut(micro_idx);
                    (&b[0], &mut a[snap_micro])
                };
                src.copy_into(dst, &exec.stream)?;
                exec.stream.sync()?;
            }
            Ok(())
        })?;
        Ok(guard.take())
    }

    /// Evicts LRU warm sessions (preferring background sessions first) while GPU KV pages are below `needed_pages`.
    fn evict_warm_sessions_for_pages(
        &self,
        gpu: &mut GpuRuntime,
        needed_pages: usize,
        keep_slot_id: Option<u64>,
    ) {
        while !gpu.warm_sessions.is_empty() && self.kv.telemetry().free_gpu_pages < needed_pages {
            let evict_idx = gpu
                .warm_sessions
                .iter()
                .position(|(_, s)| keep_slot_id != Some(s.slot_id) && s.is_background)
                .or_else(|| {
                    gpu.warm_sessions
                        .iter()
                        .position(|(_, s)| keep_slot_id != Some(s.slot_id))
                });
            let Some(idx) = evict_idx else {
                break;
            };
            if let Some((_, old)) = gpu.warm_sessions.remove(idx) {
                let _ = self.kv.free_slot(old.slot_id);
            }
        }
    }

    fn sync_kv_cow_copies(&self, arena: &mut PagedKvArenaGpu, stream: &CudaStream) -> Result<()> {
        let copies = self.kv.drain_pending_gpu_copies();
        for (src_slot, dst_slot) in copies {
            arena.copy_fp8_page_d2d_async(src_slot, dst_slot, stream)?;
        }
        Ok(())
    }

    fn compact_cold_pages_for_slot(&self, slot_id: u64) -> Result<usize> {
        // Skip compaction when another turn is active (> 1, since the current finishing turn's
        // `_active_guard` is still held!) or GPU KV pressure is low (<50% used), so back-to-back
        // warm prefix repeats NEVER stall waiting on background compaction!
        if self.active_turns.load(Ordering::Relaxed) > 1 {
            return Ok(0);
        }
        let tel = self.kv.telemetry();
        let gpu_used = tel.gpu_fp8_pages + tel.gpu_res2_pages;
        if gpu_used < tel.free_gpu_pages {
            return Ok(0);
        }
        let mut gpu = self.gpu.lock();
        if self.active_turns.load(Ordering::Relaxed) > 1 {
            return Ok(0);
        }
        // Verify `slot_id` is still retained in `warm_sessions` under `gpu.lock()` so no concurrent
        // eviction can free or recycle its pages while we compact them.
        if !gpu.warm_sessions.iter().any(|(_, s)| s.slot_id == slot_id) {
            return Ok(0);
        }
        let pages = self.kv.slot_pages(slot_id)?;
        if pages.len() <= self.hot_window_pages + 1 {
            return Ok(0);
        }
        let compact_end = pages.len() - self.hot_window_pages;
        let mut compacted = 0usize;
        for &pid in &pages[..compact_end] {
            if self.active_turns.load(Ordering::Relaxed) > 1 {
                break;
            }
            if let Some(meta) = self.kv.page_meta(pid) {
                if meta.encoding == PageEncoding::Fp8Exact && meta.tier == PageTier::GpuVram {
                    let Some(phys) = meta.gpu_slot else {
                        continue;
                    };
                    let GpuRuntime {
                        ref exec,
                        ref mut arena,
                        ..
                    } = *gpu;
                    if (phys as usize) >= arena.max_fp8_pages
                        || (phys as usize) >= arena.max_res2_pages
                    {
                        continue;
                    }
                    exec.compact_page_to_residual_async(arena, phys, phys)?;
                    let _ = self.kv.compact_page(pid, PageEncoding::LoopResidualInt2);
                    compacted += 1;
                }
            }
        }
        if compacted > 0 {
            gpu.exec.stream.sync()?;
        }
        Ok(compacted)
    }
}

static TOOL_CALL_ID_SEQ: AtomicU64 = AtomicU64::new(1);

fn format_openai_tool_call(call: &ToolCall, seq: usize) -> Value {
    let uid = TOOL_CALL_ID_SEQ.fetch_add(1, Ordering::Relaxed);
    serde_json::json!({
        "id": format!("call_{uid:x}_{seq}"),
        "type": "function",
        "function": {
            "name": call.name,
            "arguments": serde_json::to_string(&call.arguments).unwrap_or_else(|_| "{}".to_string()),
        }
    })
}

pub fn encoding_to_cuda(enc: PageEncoding) -> BarbatosKvEncoding {
    match enc {
        PageEncoding::Fp8Exact => BarbatosKvEncoding::Fp8Exact,
        PageEncoding::LoopResidualInt2 => BarbatosKvEncoding::LoopResidualInt2,
        PageEncoding::LoopAnchorShared => BarbatosKvEncoding::LoopAnchorShared,
    }
}

const REASONING_LOOP_MIN_SPAN: usize = 192;
const REASONING_LOOP_WINDOW: usize = 512;
const REASONING_LOOP_MAX_PERIOD: usize = 64;
const REASONING_SINGLE_TOK_CAP: usize = 256;
const REASONING_POST_WRAP_REOPEN_CAP: usize = 128;

/// Return period `p` (`1..=max_period`) if the tail of `ids` is a consecutive cycle spanning
/// at least `min_span` tokens (parity with Basalt's `_detect_token_cycle`).
fn detect_reasoning_token_cycle(ids: &[u32], min_span: usize, max_period: usize) -> usize {
    let n = ids.len();
    if min_span == 0 || n < min_span {
        return 0;
    }
    let upper = max_period.min(n / 4);
    for p in 1..=upper {
        let reps = 4.max(min_span.div_ceil(p));
        let span = p * reps;
        if n < span {
            continue;
        }
        let unit = &ids[n - p..];
        if (1..reps).all(|k| &ids[n - (k + 1) * p..n - k * p] == unit) {
            return p;
        }
    }
    0
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ReasoningGuardAction {
    None,
    WrapToModelHeader { reason: &'static str, detail: usize },
    ForceOpenAnswer { include_end_msg: bool, reason: &'static str },
}

#[derive(Debug)]
struct ReasoningLoopGuard {
    reasoning_tokens: usize,
    post_wrap_reasoning_tokens: usize,
    answered: bool,
    wrapped: bool,
    forced_answer_open: bool,
    budget: Option<usize>,
    run_id: Option<u32>,
    run_n: usize,
    tail: Vec<u32>,
}

impl ReasoningLoopGuard {
    fn new(budget: Option<usize>) -> Self {
        Self {
            reasoning_tokens: 0,
            post_wrap_reasoning_tokens: 0,
            answered: false,
            wrapped: false,
            forced_answer_open: false,
            budget: budget.filter(|&b| b > 0),
            run_id: None,
            run_n: 0,
            tail: Vec::with_capacity(REASONING_LOOP_WINDOW),
        }
    }

    fn note_content(&mut self, piece: &str) {
        if !piece.trim().is_empty() {
            self.answered = true;
        }
    }

    fn note_tool_call(&mut self) {
        self.answered = true;
    }

    fn note_left_thought(&mut self) {
        self.run_id = None;
        self.run_n = 0;
        self.tail.clear();
    }

    fn on_reasoning_token(&mut self, tok: u32, can_wrap: bool) -> ReasoningGuardAction {
        self.reasoning_tokens += 1;
        if self.run_id == Some(tok) {
            self.run_n += 1;
        } else {
            self.run_id = Some(tok);
            self.run_n = 1;
        }
        self.tail.push(tok);
        if self.tail.len() > REASONING_LOOP_WINDOW {
            let drain = self.tail.len() - REASONING_LOOP_WINDOW;
            self.tail.drain(0..drain);
        }
        if !can_wrap {
            if self.wrapped && !self.forced_answer_open {
                self.post_wrap_reasoning_tokens += 1;
            }
            return ReasoningGuardAction::None;
        }

        if !self.wrapped && !self.forced_answer_open {
            if self.run_n >= REASONING_SINGLE_TOK_CAP {
                let n = self.run_n;
                self.wrapped = true;
                self.budget = None;
                self.note_left_thought();
                return ReasoningGuardAction::WrapToModelHeader {
                    reason: "single_token_repeat",
                    detail: n,
                };
            }
            if self.tail.len() >= REASONING_LOOP_MIN_SPAN {
                let p = detect_reasoning_token_cycle(
                    &self.tail,
                    REASONING_LOOP_MIN_SPAN,
                    REASONING_LOOP_MAX_PERIOD,
                );
                if p > 0 {
                    self.wrapped = true;
                    self.budget = None;
                    self.note_left_thought();
                    return ReasoningGuardAction::WrapToModelHeader {
                        reason: "token_cycle",
                        detail: p,
                    };
                }
            }
            if let Some(b) = self.budget {
                if self.reasoning_tokens >= b {
                    self.wrapped = true;
                    self.budget = None;
                    self.note_left_thought();
                    return ReasoningGuardAction::WrapToModelHeader {
                        reason: "budget",
                        detail: self.reasoning_tokens,
                    };
                }
            }
        } else if self.wrapped && !self.forced_answer_open {
            // If the model reopened thinking after a forced wrap, cap it and open content directly.
            self.post_wrap_reasoning_tokens += 1;
            if self.post_wrap_reasoning_tokens >= REASONING_POST_WRAP_REOPEN_CAP {
                self.forced_answer_open = true;
                self.note_left_thought();
                return ReasoningGuardAction::ForceOpenAnswer {
                    include_end_msg: true,
                    reason: "reopened_thought_after_wrap",
                };
            }
        }
        ReasoningGuardAction::None
    }

    fn on_stop_token(&mut self, in_thought: bool, is_end_msg: bool) -> ReasoningGuardAction {
        if self.answered || self.forced_answer_open {
            return ReasoningGuardAction::None;
        }
        if in_thought {
            if is_end_msg && !self.wrapped {
                // Model closed its thought block with `<|end_message|>` before emitting an answer
                // or tool call: open `<|message_model|>` so it can emit either text or a tool call.
                self.wrapped = true;
                self.note_left_thought();
                return ReasoningGuardAction::WrapToModelHeader {
                    reason: "thought_end_msg",
                    detail: self.reasoning_tokens,
                };
            }
            self.forced_answer_open = true;
            self.note_left_thought();
            return ReasoningGuardAction::ForceOpenAnswer {
                include_end_msg: true,
                reason: "ended_in_thought",
            };
        }
        if self.wrapped && self.reasoning_tokens > 0 {
            self.forced_answer_open = true;
            self.note_left_thought();
            return ReasoningGuardAction::ForceOpenAnswer {
                include_end_msg: is_end_msg,
                reason: "empty_after_wrap",
            };
        }
        ReasoningGuardAction::None
    }
}

#[cfg(test)]
mod reasoning_guard_tests {
    use super::*;

    #[test]
    fn detects_period_57_reasoning_cycle_and_wraps_then_catches_empty_stop() {
        let mut g = ReasoningLoopGuard::new(None);
        let unit: Vec<u32> = (1000..1057).collect();
        let mut wrapped_act = None;
        for _ in 0..5 {
            for &t in &unit {
                let act = g.on_reasoning_token(t, true);
                if !matches!(act, ReasoningGuardAction::None) {
                    wrapped_act = Some(act);
                    break;
                }
            }
            if wrapped_act.is_some() {
                break;
            }
        }
        assert_eq!(
            wrapped_act,
            Some(ReasoningGuardAction::WrapToModelHeader {
                reason: "token_cycle",
                detail: 57,
            })
        );

        // Simulate model immediately hitting EOS after wrap with no content/tool call.
        assert_eq!(
            g.on_stop_token(false, false),
            ReasoningGuardAction::ForceOpenAnswer {
                include_end_msg: false,
                reason: "empty_after_wrap",
            }
        );

        // Second stop must terminate cleanly (no infinite loop).
        assert_eq!(g.on_stop_token(false, false), ReasoningGuardAction::None);
    }

    #[test]
    fn closes_thought_end_message_into_model_header_and_respects_answered() {
        let mut g = ReasoningLoopGuard::new(None);
        assert_eq!(g.on_reasoning_token(42, true), ReasoningGuardAction::None);
        assert_eq!(
            g.on_stop_token(true, true),
            ReasoningGuardAction::WrapToModelHeader {
                reason: "thought_end_msg",
                detail: 1,
            }
        );
        // Once content is emitted, stopping terminates normally.
        g.note_content("Top-3 plan ready.");
        assert_eq!(g.on_stop_token(false, true), ReasoningGuardAction::None);
    }

    #[test]
    fn enforces_reasoning_budget_and_caps_reopened_thought() {
        let mut g = ReasoningLoopGuard::new(Some(10));
        for i in 0..9 {
            assert_eq!(g.on_reasoning_token(i, true), ReasoningGuardAction::None);
        }
        assert_eq!(
            g.on_reasoning_token(9, true),
            ReasoningGuardAction::WrapToModelHeader {
                reason: "budget",
                detail: 10,
            }
        );
        // If model reopens thinking after wrap, cap at REASONING_POST_WRAP_REOPEN_CAP.
        let mut escalated = None;
        for i in 0..REASONING_POST_WRAP_REOPEN_CAP {
            let act = g.on_reasoning_token(500 + i as u32, true);
            if !matches!(act, ReasoningGuardAction::None) {
                escalated = Some(act);
                break;
            }
        }
        assert_eq!(
            escalated,
            Some(ReasoningGuardAction::ForceOpenAnswer {
                include_end_msg: true,
                reason: "reopened_thought_after_wrap",
            })
        );
    }
}
