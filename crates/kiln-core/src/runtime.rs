//! Unified `KilnEngine` cognitive runtime:
//! Combines `Inkling2Executor` (SM120 CUDA + CUDA Graph decode + GPU argmax + LoopCD)
//! + `KvManager` (Split-State Paged CoW KV + Radix Prefix Tree + Cross-Loop ResidualQuant + 3-Tier)
//! + `ExpertOverlayRegistry` (Zero-Restart Surgical MoE RSI)
//! + `TirSessionFsm` / `TirWorkerClient` (Native In-Loop TIR + Real CoW `fork_think` GPU branches)
//! + `CorpusNgramDrafter` multi-token speculative verification + Session Prefix Cache.

use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{anyhow, Result};
use kiln_cuda_sys::{CudaStream, DeviceBuf, GpuInfo, KilnKvEncoding, KILN_PAGE_TOKENS};
use kiln_kv::{KvConfig, KvManager, KvTelemetry, PageEncoding};
use kiln_loader::{
    BasaltContainer, ChatMessage, ChatTemplateOptions, InklingTokenizer, ModelPack,
};
use kiln_rsi::{DeltaBundle, ExpertOverlayRegistry, OverlayId, OverlayInfo, NUM_LAYERS};
use kiln_tir::{
    format_hop_marker, format_inkling2_tool_result, KvAction, PassOutcome, Tier0Engine,
    TirDispatchDecision, TirMode, TirSecurityGate, TirSessionConfig, TirSessionFsm,
    TirWorkerClient, TirWorkerConfig, ToolCall,
};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::{mpsc, oneshot, Notify, Semaphore};

use crate::dflash2::{Dflash2Runtime, Dflash2Weights, SpeculationStats, DF2_MAX_DRAFTS};
use crate::executor::{
    sample_token, BatchDecodeItem, CorpusNgramDrafter, Inkling2Executor, LoopScheduleMode,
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
    pub enable_ngram_spec: bool,
}

impl EngineConfig {
    pub fn default_for_model(model_path: PathBuf) -> Self {
        Self {
            model_path,
            device_id: 0,
            max_context_tokens: 65536,
            gpu_kv_pages: 6144, // 98,304 tokens FP8 (1.5 GiB FP8 + 216 MiB Res2 -> fits c=16 cleanly!)
            ram_kv_pages: 8192,
            nvme_kv_pages: 16384,
            nvme_slab_path: None,
            micro_state_slots: 20, // 16 active concurrent turns + 4 reserve for TIR rollback / fork_think
            tir_worker_socket: None,
            tir_kernel_token_file: None,
            auto_residual_compact: true,
            hot_window_pages: 16,
            load_dflash2: false,
            enable_ngram_spec: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ChatTurnRequest {
    pub messages: Vec<ChatMessage>,
    pub tools: Vec<Value>,
    pub max_tokens: usize,
    pub temperature: f32,
    pub reasoning_effort: String,
    pub reasoning_budget_tokens: Option<usize>,
    pub tir_mode: TirMode,
    pub tier1_authorized: bool,
    pub cwd: Option<String>,
    pub scope: String,
    pub session_id: Option<String>,
    pub overlay_tag: Option<String>,
    pub loop_mode: LoopScheduleMode,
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
    },
    Done {
        finish_reason: String,
    },
}

/// Cached multi-turn session state (keeps both paged full KV + SWA/conv micro-state hot across Modesty turns!).
struct CachedSession {
    slot_id: u64,
    micro_idx: usize,
    overlay_id: OverlayId,
    tokens: Vec<u32>,
}

struct PendingDecode {
    token: u32,
    pos: usize,
    micro_idx: usize,
    page_ids: Vec<u32>,
    res2_page_ids: Vec<u32>,
    page_encodings: Vec<u8>,
    temperature: f32,
    overlay_id: OverlayId,
    loop_mode: LoopScheduleMode,
    reply: oneshot::Sender<std::result::Result<u32, String>>,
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
}

struct GpuRuntime {
    exec: Inkling2Executor,
    arena: PagedKvArenaGpu,
    micro_pool: Vec<SlotMicroGpu>,
    micro_tables: MicroSlotTables,
    overlay_dev_tables: HashMap<OverlayId, Vec<DeviceBuf>>,
    /// Single warm multi-turn session cache keyed by `X-Basalt-Session` (instant TTFT on follow-up turns!)
    warm_session: Option<(String, CachedSession)>,
    ngram: CorpusNgramDrafter,
    spec_stats: SpeculationStats,
    batch_stats: BatchPerfStats,
    dflash2_loaded: bool,
    dflash2: Option<Dflash2Runtime>,
}

pub struct KilnEngine {
    pub gpu_info: GpuInfo,
    pub model_name: String,
    pub max_context_tokens: usize,
    pub max_active_slots: usize,
    pub tokenizer: Arc<InklingTokenizer>,
    pub kv: Arc<KvManager>,
    pub rsi: Arc<ExpertOverlayRegistry>,
    pub security_gate: Arc<TirSecurityGate>,
    pub worker_client: Option<Arc<TirWorkerClient>>,
    pub auto_residual_compact: bool,
    pub hot_window_pages: usize,
    pub enable_ngram_spec: bool,
    slot_semaphore: Arc<Semaphore>,
    active_turns: AtomicUsize,
    prefilling_turns: AtomicUsize,
    decoding_turns: AtomicUsize,
    batch_state: Mutex<BatchQueueState>,
    batch_notify: Notify,
    prefill_done_notify: Notify,
    gpu: Mutex<GpuRuntime>,
}

impl KilnEngine {
    pub fn load(cfg: EngineConfig) -> Result<Arc<Self>> {
        let gpu_info = kiln_cuda_sys::init_device(cfg.device_id)?;
        let stream = CudaStream::new()?;
        let pack = BasaltContainer::open(&cfg.model_path)?;
        let tokenizer = Arc::new(InklingTokenizer::from_assets(&pack.tokenizer_assets()?)?);
        let weights = Inkling2Weights::load_from_pack(&pack, &stream)?;
        let g = weights.geo.clone();
        let model_name = g.model_name.clone();

        let dflash2 = if cfg.load_dflash2 {
            match Dflash2Weights::load_if_present(&pack, &weights, &stream)? {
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

        let arena = PagedKvArenaGpu::alloc(cfg.gpu_kv_pages, cfg.gpu_kv_pages, &stream)?;
        let mut micro_pool = Vec::with_capacity(cfg.micro_state_slots);
        for _ in 0..cfg.micro_state_slots {
            micro_pool.push(SlotMicroGpu::alloc(
                g.num_swa_visits,
                g.visits.len(),
                g.sliding_window,
                g.n_embd,
                &stream,
            )?);
        }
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

        let exec = Inkling2Executor::new(weights, stream, cfg.max_context_tokens)?;

        Ok(Arc::new(Self {
            gpu_info,
            model_name,
            max_context_tokens: cfg.max_context_tokens,
            max_active_slots,
            tokenizer,
            kv,
            rsi,
            security_gate,
            worker_client,
            auto_residual_compact: cfg.auto_residual_compact,
            hot_window_pages: cfg.hot_window_pages,
            enable_ngram_spec: cfg.enable_ngram_spec,
            slot_semaphore: Arc::new(Semaphore::new(max_active_slots)),
            active_turns: AtomicUsize::new(0),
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
                warm_session: None,
                ngram: CorpusNgramDrafter::default(),
                spec_stats: SpeculationStats::default(),
                batch_stats: BatchPerfStats::default(),
                dflash2_loaded,
                dflash2,
            }),
        }))
    }

    pub fn gpu_vram_mib(&self) -> (f64, f64) {
        if let Ok((free, total)) = kiln_cuda_sys::mem_info(self.gpu_info.device_id) {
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
        self.gpu.lock().dflash2_loaded
    }

    pub fn engine_perf_stats(&self) -> serde_json::Value {
        let g = self.gpu.lock();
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
        serde_json::json!({
            "cuda_graph_captures": g.exec.graph_captures,
            "cuda_graph_replays": g.exec.graph_replays,
            "ngram_proposals": g.spec_stats.draft_proposals,
            "ngram_proposed_tokens": g.spec_stats.draft_tokens_proposed,
            "ngram_accepted_tokens": g.spec_stats.draft_tokens_accepted,
            "dflash2_blocks": g.spec_stats.dflash2_blocks,
            "dflash2_proposed_tokens": g.spec_stats.dflash2_proposed_tokens,
            "dflash2_accepted_tokens": g.spec_stats.dflash2_accepted_tokens,
            "dflash2_mean_accept_len": (mean_accept * 100.0).round() / 100.0,
            "dflash2_graph_replays": g.dflash2.as_ref().map(|d| d.graph_replays).unwrap_or(0),
            "continuous_batch_steps": g.batch_stats.steps,
            "continuous_batch_tokens": g.batch_stats.tokens,
            "continuous_batch_max_size": g.batch_stats.max_batch,
            "continuous_batch_avg_size": (avg_batch * 100.0).round() / 100.0,
            "active_turns": self.active_turns.load(Ordering::Relaxed),
            "max_active_slots": self.max_active_slots,
            "warm_session_cached": g.warm_session.as_ref().map(|(k, s)| serde_json::json!({"session": k, "tokens": s.tokens.len()})),
        })
    }

    pub fn load_rsi_overlay(&self, bundle_path: &std::path::Path) -> Result<OverlayInfo> {
        let bundle = DeltaBundle::load(bundle_path)?;
        let gpu_guard = self.gpu.lock();
        let id = self.rsi.mount_bundle_gpu(bundle, &gpu_guard.exec.stream)?;
        let table_bytes = self.rsi.device_ptr_table_bytes(id)?;

        let mut layer_bufs = Vec::with_capacity(NUM_LAYERS);
        for l in 0..NUM_LAYERS {
            let slice = &table_bytes[l * 1024..(l + 1) * 1024];
            let mut db = DeviceBuf::alloc(1024)?;
            db.copy_from_host_async(slice, &gpu_guard.exec.stream)?;
            layer_bufs.push(db);
        }
        gpu_guard.exec.stream.sync()?;
        drop(gpu_guard);

        self.gpu.lock().overlay_dev_tables.insert(id, layer_bufs);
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
        gpu.exec.invalidate_graphs();
        Ok(())
    }

    /// Submits one token decode step to the decoupled Continuous Batching dispatcher task.
    /// Because the dispatcher runs on its own Tokio task (never borrowing a request task!),
    /// ALL `c` concurrent requests (up to `MAX_BATCH_DECODE = 16`) can enter `batch_queue`
    /// simultaneously and execute in ONE `B`-row CUDA Graph pass with zero straggler splits!
    #[allow(clippy::too_many_arguments)]
    async fn submit_batch_decode(
        self: &Arc<Self>,
        token: u32,
        pos: usize,
        micro_idx: usize,
        page_ids: Vec<u32>,
        res2_page_ids: Vec<u32>,
        page_encodings: Vec<u8>,
        temperature: f32,
        overlay_id: OverlayId,
        loop_mode: LoopScheduleMode,
    ) -> Result<u32> {
        let (reply_tx, reply_rx) = oneshot::channel();
        let item = PendingDecode {
            token,
            pos,
            micro_idx,
            page_ids,
            res2_page_ids,
            page_encodings,
            temperature,
            overlay_id,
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
                .load(Ordering::Relaxed)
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
        struct LeaderGuard<'a>(&'a KilnEngine);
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
            // 1. If sibling requests are actively prefilling on a burst arrival, let prefills
            //    finish cleanly (up to 120ms wait, waking immediately when prefilling_turns == 0)
            //    so burst arrivals drain TTFT fast AND lock-step into full B=16 decode!
            if self.prefilling_turns.load(Ordering::Relaxed) > 0 {
                let pf_deadline = tokio::time::Instant::now() + Duration::from_millis(120);
                while self.prefilling_turns.load(Ordering::Relaxed) > 0 {
                    let cur_len = self.batch_state.lock().queue.len();
                    if cur_len >= MAX_BATCH_DECODE {
                        break;
                    }
                    let now = tokio::time::Instant::now();
                    if now >= pf_deadline {
                        break;
                    }
                    let _ = tokio::time::timeout(
                        pf_deadline - now,
                        self.prefill_done_notify.notified(),
                    )
                    .await;
                }
            }

            let t_coal = Instant::now();
            // 2. Coalesce all active decoders into ONE B-row pass!
            //    Wakes IMMEDIATELY (<50 us) when `cur_len >= target`; 2ms cap handles EOS exits cleanly.
            let deadline = tokio::time::Instant::now() + Duration::from_micros(2000);
            loop {
                let target = self
                    .decoding_turns
                    .load(Ordering::Relaxed)
                    .clamp(1, MAX_BATCH_DECODE);
                let cur_len = self.batch_state.lock().queue.len();
                if cur_len >= target {
                    break;
                }
                let now = tokio::time::Instant::now();
                if now >= deadline {
                    break;
                }
                let _ = tokio::time::timeout(deadline - now, self.batch_notify.notified()).await;
            }
            let coal_us = t_coal.elapsed().as_micros();

            let batch = {
                let mut st = self.batch_state.lock();
                let Some(first) = st.queue.pop_front() else {
                    st.leader_active = false;
                    break;
                };
                let key_ov = first.overlay_id;
                let key_mode = first.loop_mode;
                let mut b = Vec::with_capacity(MAX_BATCH_DECODE);
                b.push(first);
                let mut i = 0usize;
                while b.len() < MAX_BATCH_DECODE && i < st.queue.len() {
                    if st.queue[i].overlay_id == key_ov && st.queue[i].loop_mode == key_mode {
                        b.push(st.queue.remove(i).unwrap());
                    } else {
                        i += 1;
                    }
                }
                b
            };

            let key_ov = batch[0].overlay_id;
            let key_mode = batch[0].loop_mode;
            let b_len = batch.len();

            static TRACE_BATCH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *TRACE_BATCH.get_or_init(|| std::env::var_os("KILN_TRACE_BATCH").is_some()) {
                eprintln!(
                    "[BATCH] b={} coal={}us active={} pf={} dec={}",
                    b_len,
                    coal_us,
                    self.active_turns.load(Ordering::Relaxed),
                    self.prefilling_turns.load(Ordering::Relaxed),
                    self.decoding_turns.load(Ordering::Relaxed),
                );
            }

            let res = tokio::task::block_in_place(|| {
                let mut gpu = self.gpu.lock();
                let GpuRuntime {
                    ref mut exec,
                    ref mut arena,
                    ref micro_tables,
                    ref overlay_dev_tables,
                    ref mut batch_stats,
                    ..
                } = *gpu;
                let ov_refs: Option<Vec<&DeviceBuf>> = overlay_dev_tables
                    .get(&key_ov)
                    .map(|v| v.iter().collect());
                let items: Vec<BatchDecodeItem<'_>> = batch
                    .iter()
                    .map(|p| BatchDecodeItem {
                        token: p.token,
                        pos: p.pos,
                        micro_idx: p.micro_idx,
                        page_ids: &p.page_ids,
                        res2_page_ids: &p.res2_page_ids,
                        page_encodings: &p.page_encodings,
                    })
                    .collect();
                let temps: Vec<f32> = batch.iter().map(|p| p.temperature).collect();
                let preds = exec.decode_batch_step(
                    &items,
                    &temps,
                    micro_tables,
                    arena,
                    ov_refs.as_deref(),
                    key_mode,
                );
                if preds.is_ok() {
                    batch_stats.steps += 1;
                    batch_stats.tokens += b_len as u64;
                    if b_len > batch_stats.max_batch {
                        batch_stats.max_batch = b_len;
                    }
                }
                preds
            });

            match res {
                Ok(preds) => {
                    for (item, pred) in batch.into_iter().zip(preds.into_iter()) {
                        let _ = item.reply.send(Ok(pred));
                    }
                }
                Err(e) => {
                    let msg = e.to_string();
                    for item in batch {
                        let _ = item.reply.send(Err(msg.clone()));
                    }
                }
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
    /// - Live RSI overlay routing (`X-Kiln-Overlay`)
    pub async fn run_chat_turn(
        self: &Arc<Self>,
        req: ChatTurnRequest,
        tx: mpsc::UnboundedSender<EngineEvent>,
    ) -> Result<()> {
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

        let overlay_handle = self.rsi.resolve_overlay(req.overlay_tag.as_deref())?;
        let overlay_id = overlay_handle.id();

        let rendered = self.tokenizer.render_chat(
            &req.messages,
            &req.tools,
            &ChatTemplateOptions {
                reasoning_effort: req.reasoning_effort.clone(),
                add_generation_prompt: true,
                preserve_thinking: false,
            },
        )?;
        let prompt_ids = self.tokenizer.encode(&rendered, true);
        let prompt_tokens = prompt_ids.len();

        // Check warm multi-turn session cache for exact prefix match (keeps BOTH paged full KV + SWA/conv rings!)
        let effective_sid = req.session_id.clone().unwrap_or_else(|| "__auto__".to_string());
        let mut cached_prompt_tokens = 0usize;
        let (slot_id, micro_idx, prefill_start) = {
            let mut gpu = self.gpu.lock();
            let mut reused = None;
            if let Some((cached_sid, cached)) = gpu.warm_session.take() {
                if cached_sid == effective_sid
                    && cached.overlay_id == overlay_id
                    && prompt_ids.len() > cached.tokens.len()
                    && prompt_ids.starts_with(&cached.tokens)
                {
                    cached_prompt_tokens = cached.tokens.len();
                    reused = Some((cached.slot_id, cached.micro_idx, cached.tokens.len()));
                } else {
                    let _ = self.kv.free_slot(cached.slot_id);
                }
            }
            if let Some(r) = reused {
                r
            } else {
                // Evict stale warm session whenever pool is near capacity or under concurrency
                if self.kv.telemetry().active_slots >= self.max_active_slots.saturating_sub(1)
                    || self.active_turns.load(Ordering::Relaxed) >= 2
                {
                    if let Some((_, old)) = gpu.warm_session.take() {
                        let _ = self.kv.free_slot(old.slot_id);
                    }
                }
                let slot = self.kv.alloc_slot(overlay_id.0 as u64)?;
                (slot.id(), slot.micro_state_id.as_u32() as usize, 0usize)
            }
        };

        // Keep track of whether we hand this slot back to `warm_session` or free it on exit
        let kv_cleanup = Arc::clone(&self.kv);
        struct SlotCleanup {
            kv: Arc<KvManager>,
            slot_id: u64,
            keep: bool,
        }
        impl Drop for SlotCleanup {
            fn drop(&mut self) {
                if !self.keep {
                    let _ = self.kv.free_slot(self.slot_id);
                }
            }
        }
        let mut cleanup = SlotCleanup {
            kv: kv_cleanup,
            slot_id,
            keep: false,
        };

        // Append only the new (uncached) prompt suffix to the slot's paged KV
        let new_prompt_slice = &prompt_ids[prefill_start..];
        let _ = self.kv.append_tokens(slot_id, new_prompt_slice)?;
        let (page_ids, page_encs) = self.kv.page_table_for_cuda(slot_id)?;

        // Prefill new prompt suffix on GPU
        let greedy = req.temperature <= 0.0;
        let mut next_ready_id: Option<u32> = None;
        let mut cur_logits: Option<Vec<f32>> = None;

        struct PrefillGuard<'a>(&'a KilnEngine);
        impl Drop for PrefillGuard<'_> {
            fn drop(&mut self) {
                if self.0.prefilling_turns.fetch_sub(1, Ordering::AcqRel) == 1 {
                    self.0.prefill_done_notify.notify_waiters();
                }
            }
        }
        self.prefilling_turns.fetch_add(1, Ordering::AcqRel);
        {
            let _pf_guard = PrefillGuard(self);
            tokio::task::block_in_place(|| -> Result<()> {
                let mut gpu = self.gpu.lock();
                let res2_ids = page_ids.clone();
                let is_single_stream = self.active_turns.load(Ordering::Relaxed) <= 1;
                let GpuRuntime {
                    ref mut exec,
                    ref mut arena,
                    ref mut micro_pool,
                    ref overlay_dev_tables,
                    ref mut dflash2,
                    ..
                } = *gpu;
                if prefill_start == 0 {
                    // All conv/SWA kernels guard `p_old >= 0` & `lo = max(0, p - window + 1)` —
                    // zeroing 100 MiB of micro-state VRAM per request is unnecessary!
                    if let Some(df) = dflash2.as_mut() {
                        df.reset_slot(micro_idx);
                    }
                }
                let ov_refs: Option<Vec<&DeviceBuf>> = overlay_dev_tables
                    .get(&overlay_id)
                    .map(|v| v.iter().collect());
                let df_arg = if is_single_stream {
                    dflash2.as_mut().map(|df| (df, micro_idx))
                } else {
                    None
                };
                let logits = exec
                    .forward_chunk(
                        new_prompt_slice,
                        prefill_start,
                        &mut micro_pool[micro_idx],
                        arena,
                        &page_ids,
                        &res2_ids,
                        &page_encs,
                        ov_refs.as_deref(),
                        req.loop_mode,
                        true,
                        df_arg,
                    )?
                    .unwrap();
                if greedy || self.active_turns.load(Ordering::Relaxed) >= 2 {
                    next_ready_id = Some(sample_token(&logits, req.temperature));
                } else {
                    cur_logits = Some(logits);
                }
                Ok(())
            })?;
        }

        if self.auto_residual_compact {
            let _ = self.compact_cold_pages_for_slot(slot_id);
        }

        let mut tir_fsm = TirSessionFsm::new(TirSessionConfig {
            mode: req.tir_mode,
            tier1_authorized: req.tier1_authorized,
            cwd: req.cwd.clone(),
            kv_rollback_enabled: true,
            kv_fold_enabled: true,
            ..TirSessionConfig::default()
        });
        let tier0 = Tier0Engine::new(rendered.clone());

        let thought_tok = self.tokenizer.special_token_id("<|content_thought|>");
        let text_tok = self.tokenizer.special_token_id("<|content_text|>");
        let end_msg_tok = self.tokenizer.special_token_id("<|end_message|>");
        let end_sample_tok = Some(self.tokenizer.eos_token_id);

        let mut in_thought = rendered.ends_with("<|content_thought|>");
        let mut seq_tokens = prompt_ids.clone();
        let mut completion_tokens = 0usize;
        let mut finish_reason = "length".to_string();

        // Only allocate a TIR rollback snapshot when TIR is enabled (avoids stealing micro-state slots for plain chat!)
        let mut active_snapshot = if req.tir_mode != TirMode::Off {
            self.kv.snapshot_slot(slot_id).ok()
        } else {
            None
        };
        if let Some(ref snap) = active_snapshot {
            let snap_micro = snap.micro_state_id.as_u32() as usize;
            let mut gpu = self.gpu.lock();
            let GpuRuntime {
                ref exec,
                ref mut micro_pool,
                ..
            } = *gpu;
            if snap_micro < micro_pool.len() && snap_micro != micro_idx {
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
        }
        let mut tokens_since_snapshot = 0usize;
        let t_decode = Instant::now();
        let max_steps = req.max_tokens.max(1);

        // Register this turn as actively decoding so the continuous-batch leader coalesces all active decoders!
        self.decoding_turns.fetch_add(1, Ordering::AcqRel);
        let _decoding_guard = AtomicCounterGuard(&self.decoding_turns);

        // Queue of already-verified speculative tokens ready to emit
        let mut pending_verified: std::collections::VecDeque<u32> = std::collections::VecDeque::new();

        while completion_tokens < max_steps {
            let next_id = if let Some(tid) = pending_verified.pop_front() {
                tid
            } else if let Some(tid) = next_ready_id.take() {
                tid
            } else {
                sample_token(cur_logits.as_deref().unwrap_or(&[]), req.temperature)
            };

            completion_tokens += 1;
            tokens_since_snapshot += 1;

            if Some(next_id) == end_sample_tok || Some(next_id) == end_msg_tok {
                finish_reason = "stop".to_string();
                break;
            }
            if Some(next_id) == thought_tok {
                in_thought = true;
            } else if Some(next_id) == text_tok {
                in_thought = false;
            } else {
                let piece = self.tokenizer.decode(&[next_id], false);
                if !piece.is_empty() {
                    let decisions = tir_fsm.feed_stream(&piece);
                    if decisions.is_empty() {
                        if in_thought {
                            let _ = tx.send(EngineEvent::ReasoningDelta(piece));
                        } else {
                            let _ = tx.send(EngineEvent::ContentDelta(piece));
                        }
                        if self.active_turns.load(Ordering::Relaxed) <= 1 {
                            tokio::task::yield_now().await;
                        }
                    } else {
                        pending_verified.clear();
                        let mut pass_outcomes = Vec::new();
                        let mut inject_text = String::new();
                        let mut passed_outer = false;

                        for dec in decisions {
                            match dec {
                                TirDispatchDecision::InterceptTier0 {
                                    tool_name,
                                    arguments,
                                    summary,
                                } => {
                                    let t0 = Instant::now();
                                    let res = tier0.execute(&tool_name, &arguments).await;
                                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                                    let marker = format_hop_marker(&tool_name, &summary, &res.output, ms, true);
                                    let _ = tx.send(EngineEvent::ReasoningDelta(marker));
                                    inject_text.push_str(&format_inkling2_tool_result(&tool_name, &res.output));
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
                                    let marker = format_hop_marker(&tool_name, &summary, &out, ms, false);
                                    let _ = tx.send(EngineEvent::ReasoningDelta(marker));
                                    inject_text.push_str(&format_inkling2_tool_result(&tool_name, &out));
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
                                    // True GPU CoW `fork_think`: fork paged KV + clone micro-state and decode each sub-branch!
                                    let branch_budget = fork_max_toks.clamp(16, 128);
                                    let mut summaries = Vec::new();
                                    for (ti, task) in tasks.iter().take(4).enumerate() {
                                        match self.run_cow_fork_branch(
                                            slot_id,
                                            micro_idx,
                                            &seq_tokens,
                                            overlay_id,
                                            task,
                                            branch_budget,
                                        ) {
                                            Ok(ans) => summaries.push(format!("[branch {ti}]: {ans}")),
                                            Err(e) => summaries.push(format!("[branch {ti} skipped]: {e}")),
                                        }
                                    }
                                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                                    let out = summaries.join("\n");
                                    let marker = format_hop_marker("fork_think", &summary, &out, ms, false);
                                    let _ = tx.send(EngineEvent::ReasoningDelta(marker));
                                    inject_text.push_str(&format_inkling2_tool_result("fork_think", &out));
                                    pass_outcomes.push(PassOutcome {
                                        tool_name: "fork_think".to_string(),
                                        summary,
                                        output: out,
                                        latency_ms: ms,
                                        is_tier0: false,
                                        is_error: false,
                                    });
                                }
                                TirDispatchDecision::InterceptTier1Calc {
                                    tool_name,
                                    code,
                                    summary,
                                } => {
                                    let t0 = Instant::now();
                                    let res = tier0.execute("python_calc", &serde_json::json!({"code": code})).await;
                                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                                    let marker = format_hop_marker(&tool_name, &summary, &res.output, ms, false);
                                    let _ = tx.send(EngineEvent::ReasoningDelta(marker));
                                    inject_text.push_str(&format_inkling2_tool_result(&tool_name, &res.output));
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
                                    let marker = format_hop_marker(&tool_name, "refused", &out, 0.1, false);
                                    let _ = tx.send(EngineEvent::ReasoningDelta(marker));
                                    inject_text.push_str(&format_inkling2_tool_result(&tool_name, &out));
                                    pass_outcomes.push(PassOutcome {
                                        tool_name,
                                        summary: "refused".to_string(),
                                        output: out,
                                        latency_ms: 0.1,
                                        is_tier0: false,
                                        is_error: true,
                                    });
                                }
                                TirDispatchDecision::PassThroughToOuter { call, .. } => {
                                    let _ = tx.send(EngineEvent::ToolCall(format_openai_tool_call(&call)));
                                    finish_reason = "tool_calls".to_string();
                                    passed_outer = true;
                                }
                            }
                        }

                        if passed_outer {
                            break;
                        }

                        if !pass_outcomes.is_empty() {
                            let kv_act = tir_fsm.record_pass(&pass_outcomes, tokens_since_snapshot);
                            match kv_act {
                                KvAction::Rollback {
                                    tombstone_block,
                                    telemetry_marker,
                                    ..
                                } => {
                                    if let Some(ref snap) = active_snapshot {
                                        if self.kv.rollback_slot(slot_id, snap).is_ok() {
                                            let snap_micro = snap.micro_state_id.as_u32() as usize;
                                            let mut gpu = self.gpu.lock();
                                            if snap_micro < gpu.micro_pool.len() && snap_micro != micro_idx {
                                                let stream = CudaStream::new()?;
                                                let (src, dst) = if snap_micro < micro_idx {
                                                    let (a, b) = gpu.micro_pool.split_at_mut(micro_idx);
                                                    (&a[snap_micro], &mut b[0])
                                                } else {
                                                    let (a, b) = gpu.micro_pool.split_at_mut(snap_micro);
                                                    (&b[0], &mut a[micro_idx])
                                                };
                                                src.copy_into(dst, &stream)?;
                                                stream.sync()?;
                                            }
                                            if let Some(df) = gpu.dflash2.as_mut() {
                                                df.truncate_hi(micro_idx, snap.seq_len);
                                            }
                                            seq_tokens.truncate(snap.seq_len);
                                            let _ = tx.send(EngineEvent::ReasoningDelta(telemetry_marker));
                                            inject_text = format!("{tombstone_block}\n");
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
                                let inj_ids = self.tokenizer.encode(&inject_text, true);
                                let pos0 = seq_tokens.len();
                                let _ = self.kv.append_tokens(slot_id, &inj_ids)?;
                                seq_tokens.extend_from_slice(&inj_ids);
                                let (pids, pencs) = self.kv.page_table_for_cuda(slot_id)?;
                                {
                                    let mut gpu = self.gpu.lock();
                                    let r2 = pids.clone();
                                    let GpuRuntime {
                                        ref mut exec,
                                        ref mut arena,
                                        ref mut micro_pool,
                                        ref overlay_dev_tables,
                                        ref mut dflash2,
                                        ..
                                    } = *gpu;
                                    let ov_refs: Option<Vec<&DeviceBuf>> = overlay_dev_tables
                                        .get(&overlay_id)
                                        .map(|v| v.iter().collect());
                                    let logits = exec
                                        .forward_chunk(
                                            &inj_ids,
                                            pos0,
                                            &mut micro_pool[micro_idx],
                                            arena,
                                            &pids,
                                            &r2,
                                            &pencs,
                                            ov_refs.as_deref(),
                                            req.loop_mode,
                                            true,
                                            dflash2.as_mut().map(|df| (df, micro_idx)),
                                        )?
                                        .unwrap();
                                    if greedy {
                                        next_ready_id = Some(sample_token(&logits, 0.0));
                                    } else {
                                        cur_logits = Some(logits);
                                    }
                                }
                                if let Some(old_snap) = active_snapshot.take() {
                                    let _ = self.kv.release_snapshot(old_snap);
                                }
                                active_snapshot = self.kv.snapshot_slot(slot_id).ok();
                                tokens_since_snapshot = 0;
                                continue;
                            }
                        }
                    }
                }
            }

            // If we still have pre-verified speculative tokens queued, keep emitting without extra GPU step!
            if !pending_verified.is_empty() {
                continue;
            }

            if completion_tokens >= max_steps {
                break;
            }

            // Advance GPU state!
            let pos = seq_tokens.len();
            let use_continuous_batch = self.active_turns.load(Ordering::Relaxed) >= 2
                && !matches!(req.loop_mode, LoopScheduleMode::Contrastive { .. });

            if use_continuous_batch {
                // Multi-user Continuous Batching (B = 2..=16 independent sequences in ONE CUDA Graph pass!)
                let _ = self.kv.append_tokens(slot_id, &[next_id])?;
                seq_tokens.push(next_id);
                let (pids, pencs) = self.kv.page_table_for_cuda(slot_id)?;
                let r2 = pids.clone();
                let pred = self
                    .submit_batch_decode(
                        next_id,
                        pos,
                        micro_idx,
                        pids,
                        r2,
                        pencs,
                        req.temperature,
                        overlay_id,
                        req.loop_mode,
                    )
                    .await?;
                next_ready_id = Some(pred);
            } else if greedy {
                let rem = max_steps.saturating_sub(completion_tokens + 1);
                // 1. Prefer real 5-layer GPU DFlash2 Block-8 drafter when single-stream, loaded & eligible!
                let (draft, is_dflash2) = if req.loop_mode == LoopScheduleMode::Exact && rem >= 2 {
                    let df_draft = tokio::task::block_in_place(|| -> Result<Vec<u32>> {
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
                    })?;
                    if !df_draft.is_empty() {
                        (df_draft, true)
                    } else if self.enable_ngram_spec {
                        let mut probe = seq_tokens.clone();
                        probe.push(next_id);
                        let mut d = self.gpu.lock().ngram.propose(&probe);
                        d.truncate(rem.min(6));
                        (d, false)
                    } else {
                        (Vec::new(), false)
                    }
                } else {
                    (Vec::new(), false)
                };

                if is_dflash2 || draft.len() >= 2 {
                    let mut window = Vec::with_capacity(1 + draft.len());
                    window.push(next_id);
                    window.extend_from_slice(&draft);
                    let (reserved, pids, pencs) = self.kv.begin_spec_verify(slot_id, window.len())?;

                    let verified = tokio::task::block_in_place(|| -> Result<Vec<u32>> {
                        let mut gpu = self.gpu.lock();
                        if is_dflash2 {
                            gpu.spec_stats.dflash2_blocks += 1;
                            gpu.spec_stats.dflash2_proposed_tokens += draft.len() as u64;
                        } else {
                            gpu.spec_stats.draft_proposals += 1;
                            gpu.spec_stats.draft_tokens_proposed += draft.len() as u64;
                        }
                        let r2 = pids.clone();
                        let GpuRuntime {
                            ref mut exec,
                            ref mut arena,
                            ref mut micro_pool,
                            ref overlay_dev_tables,
                            ref dflash2,
                            ..
                        } = *gpu;
                        let ov_refs: Option<Vec<&DeviceBuf>> = overlay_dev_tables
                            .get(&overlay_id)
                            .map(|v| v.iter().collect());
                        exec.verify_window_greedy(
                            &window,
                            pos,
                            &mut micro_pool[micro_idx],
                            arena,
                            &pids,
                            &r2,
                            &pencs,
                            ov_refs.as_deref(),
                            req.loop_mode,
                            dflash2.as_ref(),
                        )
                    })?;

                    // Commit anchor `next_id` + all matching draft tokens (exact greedy parity!)
                    let mut accepted = 0usize;
                    for (i, &d_tok) in draft.iter().enumerate() {
                        if verified[i] == d_tok {
                            pending_verified.push_back(d_tok);
                            accepted += 1;
                        } else {
                            break;
                        }
                    }
                    let accepted_slice = &window[..1 + accepted];
                    let _ = self.kv.commit_spec_verify(slot_id, accepted_slice, reserved)?;
                    seq_tokens.extend_from_slice(accepted_slice);

                    let bonus = verified[accepted];
                    next_ready_id = Some(bonus);
                    tokio::task::block_in_place(|| -> Result<()> {
                        let mut gpu = self.gpu.lock();
                        if is_dflash2 {
                            gpu.spec_stats.dflash2_accepted_tokens += accepted as u64;
                        } else {
                            gpu.spec_stats.draft_tokens_accepted += accepted as u64;
                        }
                        let GpuRuntime {
                            ref exec,
                            ref mut dflash2,
                            ..
                        } = *gpu;
                        if let Some(df) = dflash2.as_mut() {
                            df.commit_taps(micro_idx, exec.pos_dev(), 0, 1 + accepted, pos, &exec.stream)?;
                        }
                        Ok(())
                    })?;
                } else {
                    // Ultra-fast CUDA-Graph single-token greedy decode (1 cudaGraphLaunch + 4B D2H!)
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
                            ref overlay_dev_tables,
                            ref mut dflash2,
                            ..
                        } = *gpu;
                        let ov_refs: Option<Vec<&DeviceBuf>> = overlay_dev_tables
                            .get(&overlay_id)
                            .map(|v| v.iter().collect());
                        exec.decode_step_greedy_graph(
                            next_id,
                            pos,
                            &mut micro_pool[micro_idx],
                            arena,
                            &pids,
                            &r2,
                            &pencs,
                            ov_refs.as_deref(),
                            req.loop_mode,
                            dflash2.as_mut().map(|df| (df, micro_idx)),
                        )
                    })?;
                    next_ready_id = Some(pred);
                }
            } else {
                // Single-stream sampled decode (temperature > 0)
                let _ = self.kv.append_tokens(slot_id, &[next_id])?;
                seq_tokens.push(next_id);
                let (pids, pencs) = self.kv.page_table_for_cuda(slot_id)?;
                let logits = tokio::task::block_in_place(|| -> Result<Vec<f32>> {
                    let mut gpu = self.gpu.lock();
                    let r2 = pids.clone();
                    let GpuRuntime {
                        ref mut exec,
                        ref mut arena,
                        ref mut micro_pool,
                        ref overlay_dev_tables,
                        ref mut dflash2,
                        ..
                    } = *gpu;
                    let ov_refs: Option<Vec<&DeviceBuf>> = overlay_dev_tables
                        .get(&overlay_id)
                        .map(|v| v.iter().collect());
                    Ok(exec
                        .forward_chunk(
                            &[next_id],
                            pos,
                            &mut micro_pool[micro_idx],
                            arena,
                            &pids,
                            &r2,
                            &pencs,
                            ov_refs.as_deref(),
                            req.loop_mode,
                            true,
                            dflash2.as_mut().map(|df| (df, micro_idx)),
                        )?
                        .unwrap())
                })?;
                cur_logits = Some(logits);
            }

            if self.auto_residual_compact && (seq_tokens.len() % KILN_PAGE_TOKENS == 0) {
                let _ = self.compact_cold_pages_for_slot(slot_id);
            }
        }

        if let Some(snap) = active_snapshot.take() {
            let _ = self.kv.release_snapshot(snap);
        }

        // Preserve warm multi-turn session cache when single-stream or explicitly named (never starve c=16!)
        if (req.session_id.is_some() || seq_tokens.len() >= 128)
            && self.active_turns.load(Ordering::Relaxed) <= 1
        {
            let sid = effective_sid;
            let mut gpu = self.gpu.lock();
            if let Some((_, old)) = gpu.warm_session.take() {
                if old.slot_id != slot_id {
                    let _ = self.kv.free_slot(old.slot_id);
                }
            }
            gpu.warm_session = Some((
                sid,
                CachedSession {
                    slot_id,
                    micro_idx,
                    overlay_id,
                    tokens: seq_tokens,
                },
            ));
            cleanup.keep = true;
        }

        let elapsed_s = t_decode.elapsed().as_secs_f64().max(1e-6);
        let _ = tx.send(EngineEvent::Usage {
            prompt_tokens,
            completion_tokens,
            cached_prompt_tokens,
            decode_tps: completion_tokens as f64 / elapsed_s,
            tir_hops: tir_fsm.hops().len(),
            kv_rollbacks: tir_fsm.rollback_count(),
            kv_folds: tir_fsm.fold_count(),
        });
        let _ = tx.send(EngineEvent::Done { finish_reason });
        Ok(())
    }

    /// Runs a real CoW-forked child reasoning branch sharing 100% of parent's full-attention KV pages!
    fn run_cow_fork_branch(
        &self,
        parent_slot_id: u64,
        parent_micro_idx: usize,
        parent_tokens: &[u32],
        overlay_id: OverlayId,
        sub_task: &str,
        max_tokens: usize,
    ) -> Result<String> {
        let child = self.kv.fork_slot(parent_slot_id)?;
        let child_slot_id = child.id();
        let child_micro_idx = child.micro_state_id.as_u32() as usize;

        let res = (|| -> Result<String> {
            let prompt_suffix = format!(
                "\n<|message_user|><|content_text|>[fork_think sub-task]: {sub_task}<|end_message|><|message_model|><|content_text|>"
            );
            let suffix_ids = self.tokenizer.encode(&prompt_suffix, true);
            let _ = self.kv.append_tokens(child_slot_id, &suffix_ids)?;
            let (mut pids, mut pencs) = self.kv.page_table_for_cuda(child_slot_id)?;

            let mut cur_tok = {
                let mut gpu = self.gpu.lock();
                if child_micro_idx < gpu.micro_pool.len() && child_micro_idx != parent_micro_idx {
                    let stream = CudaStream::new()?;
                    let (src, dst) = if parent_micro_idx < child_micro_idx {
                        let (a, b) = gpu.micro_pool.split_at_mut(child_micro_idx);
                        (&a[parent_micro_idx], &mut b[0])
                    } else {
                        let (a, b) = gpu.micro_pool.split_at_mut(parent_micro_idx);
                        (&b[0], &mut a[child_micro_idx])
                    };
                    src.copy_into(dst, &stream)?;
                    stream.sync()?;
                }
                let r2 = pids.clone();
                let GpuRuntime {
                    ref mut exec,
                    ref mut arena,
                    ref mut micro_pool,
                    ref overlay_dev_tables,
                    ..
                } = *gpu;
                let ov_refs: Option<Vec<&DeviceBuf>> = overlay_dev_tables
                    .get(&overlay_id)
                    .map(|v| v.iter().collect());
                let logits = exec
                    .forward_chunk(
                        &suffix_ids,
                        parent_tokens.len(),
                        &mut micro_pool[child_micro_idx],
                        arena,
                        &pids,
                        &r2,
                        &pencs,
                        ov_refs.as_deref(),
                        LoopScheduleMode::Exact,
                        true,
                        None,
                    )?
                    .unwrap();
                sample_token(&logits, 0.0)
            };

            let end_msg = self.tokenizer.special_token_id("<|end_message|>");
            let eos = self.tokenizer.eos_token_id;
            let mut pos = parent_tokens.len() + suffix_ids.len();
            let mut out_ids = Vec::with_capacity(max_tokens);

            for _ in 0..max_tokens {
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
                    ref overlay_dev_tables,
                    ..
                } = *gpu;
                let ov_refs: Option<Vec<&DeviceBuf>> = overlay_dev_tables
                    .get(&overlay_id)
                    .map(|v| v.iter().collect());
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
        })();

        let _ = self.kv.free_slot(child_slot_id);
        res
    }

    fn compact_cold_pages_for_slot(&self, slot_id: u64) -> Result<usize> {
        let pages = self.kv.slot_pages(slot_id)?;
        if pages.len() <= self.hot_window_pages + 1 {
            return Ok(0);
        }
        let compact_end = pages.len() - self.hot_window_pages;
        let mut compacted = 0usize;
        let mut gpu = self.gpu.lock();
        for &pid in &pages[..compact_end] {
            if let Some(meta) = self.kv.page_meta(pid) {
                if meta.encoding == PageEncoding::Fp8Exact {
                    let phys = pid.as_u32();
                    let GpuRuntime {
                        ref exec,
                        ref mut arena,
                        ..
                    } = *gpu;
                    exec.compact_page_to_residual(arena, phys, phys)?;
                    let _ = self.kv.compact_page(pid, PageEncoding::LoopResidualInt2);
                    compacted += 1;
                }
            }
        }
        Ok(compacted)
    }
}

fn format_openai_tool_call(call: &ToolCall) -> Value {
    serde_json::json!({
        "id": format!("call_{}", &call.name),
        "type": "function",
        "function": {
            "name": call.name,
            "arguments": serde_json::to_string(&call.arguments).unwrap_or_else(|_| "{}".to_string()),
        }
    })
}

pub fn encoding_to_cuda(enc: PageEncoding) -> KilnKvEncoding {
    match enc {
        PageEncoding::Fp8Exact => KilnKvEncoding::Fp8Exact,
        PageEncoding::LoopResidualInt2 => KilnKvEncoding::LoopResidualInt2,
        PageEncoding::LoopAnchorShared => KilnKvEncoding::LoopAnchorShared,
    }
}
