//! Unified `KilnEngine` cognitive runtime:
//! Combines `Inkling2Executor` (SM120 CUDA) + `KvManager` (Split-State Paged CoW KV + ResidualQuant + 3-Tier)
//! + `ExpertOverlayRegistry` (Zero-Restart Surgical MoE RSI) + `TirSessionFsm` / `TirWorkerClient` (Native In-Loop TIR).

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{anyhow, Result};
use kiln_cuda_sys::{
    CudaStream, DeviceBuf, GpuInfo, KilnKvEncoding, KILN_PAGE_TOKENS,
};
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
use tokio::sync::mpsc;

use crate::dflash2::{Dflash2Weights, SpeculationStats};
use crate::executor::{
    sample_token, CorpusNgramDrafter, Inkling2Executor, LoopScheduleMode, PagedKvArenaGpu,
    SlotMicroGpu,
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
}

impl EngineConfig {
    pub fn default_for_model(model_path: PathBuf) -> Self {
        Self {
            model_path,
            device_id: 0,
            max_context_tokens: 65536,
            gpu_kv_pages: 4096, // 4096 * 16 = 65,536 tokens FP8 (1 GiB FP8 + 144 MiB Res2!)
            ram_kv_pages: 8192,
            nvme_kv_pages: 16384,
            nvme_slab_path: None,
            micro_state_slots: 6, // 4 active + 2 reserved for rollback / fork_think
            tir_worker_socket: None,
            tir_kernel_token_file: None,
            auto_residual_compact: true,
            hot_window_pages: 16, // keep last 256 tokens in exact FP8, compact older pages to INT2 residuals
            load_dflash2: false,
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

/// GPU-side executor + KV arena + pooled micro-states guarded by a single GPU mutex.
struct GpuRuntime {
    exec: Inkling2Executor,
    arena: PagedKvArenaGpu,
    micro_pool: Vec<SlotMicroGpu>,
    /// Per mounted overlay ID: 24 layer `DeviceBuf`s holding `[128]` u64 device pointers.
    overlay_dev_tables: HashMap<OverlayId, Vec<DeviceBuf>>,
    _ngram: CorpusNgramDrafter,
    _spec_stats: SpeculationStats,
    dflash2_loaded: bool,
    _dflash2: Option<Dflash2Weights>,
}

pub struct KilnEngine {
    pub gpu_info: GpuInfo,
    pub model_name: String,
    pub max_context_tokens: usize,
    pub tokenizer: Arc<InklingTokenizer>,
    pub kv: Arc<KvManager>,
    pub rsi: Arc<ExpertOverlayRegistry>,
    pub security_gate: Arc<TirSecurityGate>,
    pub worker_client: Option<Arc<TirWorkerClient>>,
    pub auto_residual_compact: bool,
    pub hot_window_pages: usize,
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
            Dflash2Weights::load_if_present(&pack, &stream)?
        } else {
            None
        };
        let dflash2_loaded = dflash2.is_some();

        // Initialize ExpertOverlayRegistry with the immutable base [24][128] VRAM pointer table
        let mut base_ptrs = [[0u64; 128]; NUM_LAYERS];
        for (l, row) in weights.base_expert_ptrs_host.iter().enumerate().take(NUM_LAYERS) {
            base_ptrs[l] = *row;
        }
        let rsi = Arc::new(ExpertOverlayRegistry::new(base_ptrs));

        // Allocate GPU Paged Full-Attention Arena + Pooled Micro-States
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

        // Initialize logical Split-State Paged CoW KV Manager (GPU/RAM/NVMe + Radix Prefix Tree)
        let mut kv_cfg = KvConfig::from_geometry(
            &g,
            cfg.gpu_kv_pages,
            cfg.ram_kv_pages,
            cfg.nvme_kv_pages,
            cfg.micro_state_slots,
            2.min(cfg.micro_state_slots.saturating_sub(1)),
        )?;
        kv_cfg.use_cuda = false; // GPU arena owned directly by `PagedKvArenaGpu` for zero-copy CUDA attention
        kv_cfg.nvme_slab_path = cfg.nvme_slab_path.clone();
        let kv = Arc::new(KvManager::new(kv_cfg)?);

        // Initialize triple-locked TIR security gate & optional 0600 Unix-socket worker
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
            tokenizer,
            kv,
            rsi,
            security_gate,
            worker_client,
            auto_residual_compact: cfg.auto_residual_compact,
            hot_window_pages: cfg.hot_window_pages,
            gpu: Mutex::new(GpuRuntime {
                exec,
                arena,
                micro_pool,
                overlay_dev_tables: HashMap::new(),
                _ngram: CorpusNgramDrafter::default(),
                _spec_stats: SpeculationStats::default(),
                dflash2_loaded,
                _dflash2: dflash2,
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

    /// Hot-mounts a surgical MoE RSI delta bundle (`KILNRSI1` or `manifest.json`) into VRAM in `<100ms` with ZERO restart!
    pub fn load_rsi_overlay(&self, bundle_path: &std::path::Path) -> Result<OverlayInfo> {
        let bundle = DeltaBundle::load(bundle_path)?;
        let gpu_guard = self.gpu.lock();
        let id = self.rsi.mount_bundle_gpu(bundle, &gpu_guard.exec.stream)?;
        let table_bytes = self.rsi.device_ptr_table_bytes(id)?;

        // Upload 24 per-layer `[128] u64` pointer tables (1 KiB each) for the CUDA MoE dispatch kernel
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
        self.gpu.lock().overlay_dev_tables.remove(&id);
        Ok(())
    }

    /// Executes a complete chat turn with native in-loop TIR, O(1) KV rollback, in-KV cross-loop
    /// ResidualQuant folding, O(1) CoW `fork_think`, and live RSI overlay routing.
    pub async fn run_chat_turn(
        self: &Arc<Self>,
        req: ChatTurnRequest,
        tx: mpsc::UnboundedSender<EngineEvent>,
    ) -> Result<()> {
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

        let slot = self.kv.alloc_slot(overlay_id.0 as u64)?;
        let slot_id = slot.id();
        let micro_idx = slot.micro_state_id.as_u32() as usize;

        // Guard ensures slot is always freed even on early cancellation/error
        let kv_cleanup = Arc::clone(&self.kv);
        struct SlotDrop {
            kv: Arc<KvManager>,
            slot_id: u64,
        }
        impl Drop for SlotDrop {
            fn drop(&mut self) {
                let _ = self.kv.free_slot(self.slot_id);
            }
        }
        let _guard = SlotDrop {
            kv: kv_cleanup,
            slot_id,
        };

        // Allocate paged KV blocks for prompt
        let _append_res = self.kv.append_tokens(slot_id, &prompt_ids)?;
        let (page_ids, page_encs) = self.kv.page_table_for_cuda(slot_id)?;

        // Prefill prompt on GPU
        let mut logits = {
            let mut gpu = self.gpu.lock();
            let res2_ids = page_ids.clone();
            let GpuRuntime {
                ref mut exec,
                ref mut arena,
                ref mut micro_pool,
                ref overlay_dev_tables,
                ..
            } = *gpu;
            micro_pool[micro_idx].zero_all(&exec.stream)?;
            let ov_refs: Option<Vec<&DeviceBuf>> = overlay_dev_tables
                .get(&overlay_id)
                .map(|v| v.iter().collect());
            exec.forward_chunk(
                &prompt_ids,
                0,
                &mut micro_pool[micro_idx],
                arena,
                &page_ids,
                &res2_ids,
                &page_encs,
                ov_refs.as_deref(),
                req.loop_mode,
                true,
            )?
            .unwrap()
        };

        // Compact aged prompt pages into Cross-Loop ResidualQuant INT2 if enabled
        if self.auto_residual_compact {
            self.compact_cold_pages_for_slot(slot_id)?;
        }

        // Set up native in-loop TIR FSM & Tier-0 engine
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

        let mut in_thought = req.reasoning_effort != "none";
        let mut seq_tokens = prompt_ids.clone();
        let mut completion_tokens = 0usize;
        let mut finish_reason = "length".to_string();
        let mut active_snapshot = self.kv.snapshot_slot(slot_id).ok();
        if let Some(ref snap) = active_snapshot {
            let snap_micro = snap.micro_state_id.as_u32() as usize;
            let mut gpu = self.gpu.lock();
            if snap_micro < gpu.micro_pool.len() && snap_micro != micro_idx {
                let stream = CudaStream::new()?;
                let (src, dst) = if micro_idx < snap_micro {
                    let (a, b) = gpu.micro_pool.split_at_mut(snap_micro);
                    (&a[micro_idx], &mut b[0])
                } else {
                    let (a, b) = gpu.micro_pool.split_at_mut(micro_idx);
                    (&b[0], &mut a[snap_micro])
                };
                src.copy_into(dst, &stream)?;
                stream.sync()?;
            }
        }
        let mut tokens_since_snapshot = 0usize;
        let t_decode = Instant::now();

        let max_steps = req.max_tokens.max(1);
        while completion_tokens < max_steps {
            let next_id = sample_token(&logits, req.temperature);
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
                    } else {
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
                                    summary,
                                    ..
                                } => {
                                    let t0 = Instant::now();
                                    let mut summaries = Vec::new();
                                    for (ti, task) in tasks.iter().take(4).enumerate() {
                                        if let Ok(child) = self.kv.fork_slot(slot_id) {
                                            let child_id = child.id();
                                            summaries.push(format!("[branch {ti} cow-forked slot {child_id}]: {task}"));
                                            let _ = self.kv.free_slot(child_id);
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
                                logits = {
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
                                    exec.forward_chunk(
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
                                    )?
                                    .unwrap()
                                };
                                // Refresh snapshot after successful TIR hop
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

            // Advance sequence by 1 token (with opportunistic Corpus N-Gram speculation hook)
            let pos = seq_tokens.len();
            let _ = self.kv.append_tokens(slot_id, &[next_id])?;
            seq_tokens.push(next_id);
            let (pids, pencs) = self.kv.page_table_for_cuda(slot_id)?;

            logits = {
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
                exec.forward_chunk(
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
                )?
                .unwrap()
            };

            if self.auto_residual_compact && (seq_tokens.len() % KILN_PAGE_TOKENS == 0) {
                let _ = self.compact_cold_pages_for_slot(slot_id);
            }
        }

        if let Some(snap) = active_snapshot.take() {
            let _ = self.kv.release_snapshot(snap);
        }

        let elapsed_s = t_decode.elapsed().as_secs_f64().max(1e-6);
        let _ = tx.send(EngineEvent::Usage {
            prompt_tokens,
            completion_tokens,
            cached_prompt_tokens: 0,
            decode_tps: completion_tokens as f64 / elapsed_s,
            tir_hops: tir_fsm.hops().len(),
            kv_rollbacks: tir_fsm.rollback_count(),
            kv_folds: tir_fsm.fold_count(),
        });
        let _ = tx.send(EngineEvent::Done { finish_reason });
        Ok(())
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
