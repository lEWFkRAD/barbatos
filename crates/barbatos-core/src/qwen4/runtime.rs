//! `Qwen4PeerRuntime`: model loading, slot pool ownership, RSI/DFlash2/TIR attach & telemetry.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::Result;
use barbatos_loader::{BasaltContainer, ModelPack, Qwen4Tokenizer};
use parking_lot::Mutex;

use crate::dual_motor::DualMotorCoordinator;
use crate::qwen4_weights::Qwen4Weights;

use super::prefix_pool::{PrefixCheckpoint, PrefixCheckpointPool};
use super::scheduler::Qwen4BatchQueue;
use super::slot::{KvQuant, Qwen4LoopFingerprint, ACTIVE_QWEN4_LOOP_FP};
use super::spec_trait::SpecMethod;
use super::vision::Qwen4VisionConfig;
use super::{Qwen4Executor, Qwen4SlotStateGpu};

const VISION_CACHE_MAX_ENTRIES: usize = 32;
const VISION_CACHE_MAX_BYTES: usize = 128 * 1024 * 1024;

#[derive(Clone)]
pub(super) struct CachedVisionEntry {
    pub(super) key: ([u8; 32], i64),
    pub(super) token_count: usize,
    pub(super) embeddings: Arc<Vec<f32>>,
    pub(super) bytes: usize,
}

#[derive(Default)]
pub(super) struct VisionEmbeddingCache {
    entries: std::collections::VecDeque<CachedVisionEntry>,
    total_bytes: usize,
}

impl VisionEmbeddingCache {
    pub(super) fn get(&mut self, key: ([u8; 32], i64)) -> Option<(usize, Arc<Vec<f32>>)> {
        let pos = self.entries.iter().position(|e| e.key == key)?;
        let entry = self.entries.remove(pos)?;
        let res = (entry.token_count, Arc::clone(&entry.embeddings));
        self.entries.push_back(entry);
        Some(res)
    }

    pub(super) fn insert(
        &mut self,
        key: ([u8; 32], i64),
        token_count: usize,
        embeddings: Arc<Vec<f32>>,
    ) {
        let bytes = embeddings.len().saturating_mul(std::mem::size_of::<f32>());
        if bytes > VISION_CACHE_MAX_BYTES {
            return;
        }
        if let Some(pos) = self.entries.iter().position(|e| e.key == key) {
            if let Some(old) = self.entries.remove(pos) {
                self.total_bytes = self.total_bytes.saturating_sub(old.bytes);
            }
        }
        while !self.entries.is_empty()
            && (self.entries.len() >= VISION_CACHE_MAX_ENTRIES
                || self.total_bytes + bytes > VISION_CACHE_MAX_BYTES)
        {
            if let Some(old) = self.entries.pop_front() {
                self.total_bytes = self.total_bytes.saturating_sub(old.bytes);
            }
        }
        self.total_bytes += bytes;
        self.entries.push_back(CachedVisionEntry {
            key,
            token_count,
            embeddings,
            bytes,
        });
    }
}

/// Live Motor B (Looped Qwen4-35B-A3B) Peer Runtime embedded inside Barbatos Twin-Reactor
/// or hosted standalone (`barbatos serve --model Qwen4-...basalt`).
/// Services `motor_consult`, `motor_delegate`, standalone `qwen4-35b-a3b`, and EVOI Byte-Trie fusion!
pub struct Qwen4PeerRuntime {
    pub model_name: String,
    pub max_ctx: usize,
    pub pack_sha256: String,
    pub ink_sha256: String,
    pub tokenizer: Arc<Qwen4Tokenizer>,
    pub coordinator: Arc<DualMotorCoordinator>,
    pub(super) exec: parking_lot::FairMutex<Qwen4Executor>,
    /// Multi-slot KV/recurrent pool (`BARBATOS_QWEN4_SLOTS`, default 5 dual / 12 standalone):
    /// concurrent Qwen4 chat lanes with independent GDN/QSA KV + true continuous batching!
    pub(super) slots: Vec<Mutex<Qwen4SlotStateGpu>>,
    pub(super) slot_pick_mu: Mutex<()>,
    pub(super) next_slot_rr: std::sync::atomic::AtomicUsize,
    pub(super) active_turns: std::sync::atomic::AtomicUsize,
    pub(super) interactive_turns: std::sync::atomic::AtomicUsize,
    pub(super) prefilling_turns: std::sync::atomic::AtomicUsize,
    pub(super) decoding_turns: std::sync::atomic::AtomicUsize,
    pub(super) batch_q: Arc<std::sync::Mutex<Qwen4BatchQueue>>,
    pub(super) batch_cv: Arc<std::sync::Condvar>,
    /// Lock-free mirrors of `batch_q.{queue,prefill_queue}.len()` so the dedicated batch driver
    /// can perform a brief lock-free coalescing spin between consecutive steps without contending
    /// on `batch_q` while returning workers race to re-enqueue step `N+1`.
    pub(super) queued_decode_len: Arc<std::sync::atomic::AtomicUsize>,
    pub(super) queued_prefill_len: Arc<std::sync::atomic::AtomicUsize>,
    /// Lock-free shutdown flag observed by the dedicated batch-driver thread on `Drop`.
    pub(super) batch_shutdown: Arc<std::sync::atomic::AtomicBool>,
    /// Optional dedicated background batch-driver thread handle (joined cleanly in `Drop`).
    pub(super) batch_driver: Mutex<Option<std::thread::JoinHandle<()>>>,
    pub(super) batch_steps: std::sync::atomic::AtomicU64,
    pub(super) batch_tokens: std::sync::atomic::AtomicU64,
    pub(super) piggyback_steps: std::sync::atomic::AtomicU64,
    pub(super) piggyback_prefill_tokens: std::sync::atomic::AtomicU64,
    /// Lock-free per-slot KV position hints updated on prefill/decode so live telemetry
    /// reports exact active lane occupancy without contending on busy slot mutexes.
    pub(super) slot_pos_hints: Vec<std::sync::atomic::AtomicUsize>,
    /// Cumulative lock-free token & throughput telemetry across all Qwen4 turns.
    pub(super) total_prompt_tokens: std::sync::atomic::AtomicU64,
    pub(super) total_cached_prompt_tokens: std::sync::atomic::AtomicU64,
    pub(super) total_prefill_eval_tokens: std::sync::atomic::AtomicU64,
    pub(super) total_generated_tokens: std::sync::atomic::AtomicU64,
    pub(super) total_completed_turns: std::sync::atomic::AtomicU64,
    pub(super) last_decode_tps_x10: std::sync::atomic::AtomicU64,
    pub(super) last_prefill_tps_x10: std::sync::atomic::AtomicU64,
    pub(super) started_at: std::time::Instant,
    /// Immutable physical slot UIDs in lane order `0..n_slots` for lock-free lane lookup.
    pub(super) slot_uids: Vec<u64>,
    /// Last live KV neural pulse timestamp in ms since `started_at` (throttled to ~5 Hz).
    pub(super) last_neural_sample_ms: std::sync::atomic::AtomicU64,
    /// Zero-PII live 10-layer × 16-band QSA KV codec activation snapshot straight from GPU VRAM.
    pub(super) neural_pulse: parking_lot::RwLock<Qwen4NeuralPulseState>,
    /// Cached `Qwen4Executor::df2_max_batch` (`BARBATOS_DF2_MAX_BATCH`) for lock-free batch policy lookup.
    pub(super) df2_max_batch: usize,
    /// Optional Level-3 GPU-resident Plato's Key Bridge (`2304 <-> 2048`, ~18 MiB BF16 VRAM)
    pub(super) platos_key: Mutex<Option<crate::coupling::PlatosKeyGpu>>,
    /// Optional isolated `0600` Unix-socket Tier-1 TIR worker client (`tir_worker.py`).
    pub(super) worker_client: Mutex<Option<Arc<barbatos_tir::TirWorkerClient>>>,
    /// Lock-free / non-blocking snapshot of DFlash2 & CUDA graph telemetry so `/v1/status`
    /// never stalls or drops counters on `exec.lock()` contention during continuous bursts.
    pub(super) dflash2_stats_cache: Mutex<Option<(u64, u64, u64, u64)>>,
    pub(super) dflash2_batch_stats_cache:
        Mutex<Option<crate::qwen4_dflash2::Qwen4Dflash2BatchStats>>,
    pub(super) exec_graph_caps_cache: std::sync::atomic::AtomicU64,
    pub(super) exec_graph_reps_cache: std::sync::atomic::AtomicU64,
    pub(super) total_graph_caps_hwm: std::sync::atomic::AtomicU64,
    pub(super) total_graph_reps_hwm: std::sync::atomic::AtomicU64,
    /// Cached active `SpecMethod` (`SpecMethod::to_u8`) so `/v1/status` reads lock-free.
    pub(super) spec_method_cache: std::sync::atomic::AtomicU8,
    /// Active default loop passes (`1..=3`) cached lock-free for slot picking & `/v1/status`.
    pub(super) default_passes: std::sync::atomic::AtomicUsize,
    /// Maximum loop passes (`1..=3`) that GPU slot & snapshot buffers were allocated for.
    pub(super) max_passes: usize,
    /// When true (Dual-Motor mode), reserves `slots[n-1]` (capped at 65K ctx) for inter-motor calls.
    /// When false (standalone Qwen4 mode), ALL `n` slots are full-context chat lanes!
    pub(super) reserve_peer_slot: bool,
    /// Live zero-restart `BARBRSI2` surgical MoE expert overlay registry for Qwen4-35B-A3B.
    pub(super) rsi_overlays: Arc<barbatos_rsi::DynamicOverlayRegistry>,
    /// Immutable vision tower geometry cached lock-free at load time.
    pub(super) vision_cfg: Option<Qwen4VisionConfig>,
    /// Immutable LM embedding dim & image pad token ID cached lock-free at load time.
    pub(super) n_embd: usize,
    pub(super) image_token_id: Option<u32>,
    /// Bounded content-hash LRU cache of post-merger vision embeddings (avoids re-decoding &
    /// re-running the 27-layer ViT tower across multi-turn chat history with images).
    pub(super) vision_cache: Mutex<VisionEmbeddingCache>,
    /// Lazily initialized first-byte-bucketed vocab index for grammar-constrained generation (MOD-301 Wave C).
    pub(super) grammar_vocab: std::sync::OnceLock<Arc<super::VocabGrammarIndex>>,
    /// Immutable lock-free-readable global prefix checkpoint pool (msg-0 `prefix_snap` + multi-turn
    /// `conv_snap`) with zero-copy 2 MiB VMM CoW chunk sharing.
    pub(super) prefix_pool: PrefixCheckpointPool,
    /// Uniform KV storage format across this runtime's slot pool (`Fp8` or `Nvfp4`), cached lock-free.
    pub(super) kv_quant: KvQuant,
    /// Initial loop-configuration fingerprint cached lock-free for `PrefixCheckpointPool` lookups.
    pub(super) init_loop_fp: Qwen4LoopFingerprint,
}

impl Qwen4PeerRuntime {
    /// Returns (and lazily initializes once) the vocabulary index for JSON/Schema grammar masking.
    pub fn vocab_grammar_index(&self) -> Arc<super::VocabGrammarIndex> {
        Arc::clone(self.grammar_vocab.get_or_init(|| {
            Arc::new(super::VocabGrammarIndex::from_qwen4_tokenizer(
                &self.tokenizer,
            ))
        }))
    }
    /// Whether the loaded pack's vision tower was uploaded at load
    /// time (Phase 6). Lock-free: immutable after load so HTTP request
    /// routing never stalls behind an active prefill/vision pass.
    pub fn has_vision_tower(&self) -> bool {
        self.vision_cfg.is_some()
    }

    pub fn load(
        pack_path: &Path,
        max_ctx: usize,
        ink_sha256: String,
        journal_path: Option<PathBuf>,
    ) -> Result<Arc<Self>> {
        Self::load_with_max_passes(pack_path, max_ctx, 3, ink_sha256, journal_path)
    }

    pub fn load_with_max_passes(
        pack_path: &Path,
        max_ctx: usize,
        max_passes: usize,
        ink_sha256: String,
        journal_path: Option<PathBuf>,
    ) -> Result<Arc<Self>> {
        Self::load_inner(
            pack_path,
            max_ctx,
            max_passes,
            ink_sha256,
            journal_path,
            true,
        )
    }

    /// Load standalone Qwen4-35B-A3B without Motor A (Inkling): allocates ALL `BARBATOS_QWEN4_SLOTS`
    /// (default 12 in standalone mode, up to 32) at full `max_ctx` with zero reserved peer tail slot.
    pub fn load_standalone_with_max_passes(
        pack_path: &Path,
        max_ctx: usize,
        max_passes: usize,
        journal_path: Option<PathBuf>,
    ) -> Result<Arc<Self>> {
        Self::load_inner(
            pack_path,
            max_ctx,
            max_passes,
            String::new(),
            journal_path,
            false,
        )
    }

    /// Standalone load with an explicit KV storage format for the slot pool.
    pub fn load_standalone_with_kv(
        pack_path: &Path,
        max_ctx: usize,
        max_passes: usize,
        journal_path: Option<PathBuf>,
        kv_quant: KvQuant,
    ) -> Result<Arc<Self>> {
        Self::load_inner_kv(
            pack_path,
            max_ctx,
            max_passes,
            String::new(),
            journal_path,
            false,
            kv_quant,
        )
    }

    fn load_inner(
        pack_path: &Path,
        max_ctx: usize,
        max_passes: usize,
        ink_sha256: String,
        journal_path: Option<PathBuf>,
        reserve_peer_slot: bool,
    ) -> Result<Arc<Self>> {
        Self::load_inner_kv(
            pack_path,
            max_ctx,
            max_passes,
            ink_sha256,
            journal_path,
            reserve_peer_slot,
            KvQuant::Fp8,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn load_inner_kv(
        pack_path: &Path,
        max_ctx: usize,
        max_passes: usize,
        ink_sha256: String,
        journal_path: Option<PathBuf>,
        reserve_peer_slot: bool,
        kv_quant: KvQuant,
    ) -> Result<Arc<Self>> {
        let max_passes = max_passes.clamp(1, 3);
        let pack = Arc::new(BasaltContainer::open(pack_path)?);
        let qwen_sha = pack
            .sections()
            .get("meta")
            .map(|s| s.sha256_hex())
            .unwrap_or_default();
        let tokenizer = Arc::new(Qwen4Tokenizer::from_assets(&pack.tokenizer_assets()?)?);
        let stream = barbatos_cuda_sys::CudaStream::new()?;
        let weights = Arc::new(Qwen4Weights::load(Arc::clone(&pack), &stream)?);
        let nvfp4_end = weights
            .layers
            .iter()
            .take_while(|l| l.experts_quant_type == 40)
            .count() as u16;
        let rsi_geom = barbatos_rsi::RsiGeometry {
            num_layers: weights.geometry.n_layers as u16,
            experts_per_layer: weights.geometry.n_expert as u16,
            n_embd: weights.geometry.n_embd as u32,
            n_ff_exp: weights.geometry.n_ff_exp as u32,
            nvfp4_layer_end: nvfp4_end,
        };
        let rsi_overlays = Arc::new(barbatos_rsi::DynamicOverlayRegistry::new(
            rsi_geom,
            weights.base_expert_ptrs.clone(),
        )?);
        let model_name = weights.geometry.model_name.clone();
        let caps = barbatos_cuda_sys::backend_caps();
        let default_slots = if caps.default_qwen4_slots <= 1 {
            1
        } else if reserve_peer_slot {
            5
        } else {
            caps.default_qwen4_slots
        };
        let n_slots = super::runtime_config::slots_override_from_env()
            .unwrap_or(default_slots)
            .clamp(1, super::qwen4_max_slots());
        if n_slots > super::QWEN4_MAX_SLOTS && !super::qwen4_gdn_state_fp16() {
            tracing::warn!(
                n_slots,
                "BARBATOS_QWEN4_SLOTS={n_slots} > {} without FP16 GDN state; set BARBATOS_QWEN4_GDN_STATE_FP16=1 to save ~1.9 GiB VRAM",
                super::QWEN4_MAX_SLOTS
            );
        }
        let mut slots = Vec::with_capacity(n_slots);
        let mut slot_uids = Vec::with_capacity(n_slots);
        let mut chat_max_ctx = max_ctx;
        for idx in 0..n_slots {
            // In Dual-Motor mode (reserve_peer_slot && n_slots >= 2), the last slot is dedicated
            // exclusively to `eval_topk_sync` (Dual-Barycenter); capping it at 65K saves ~4.75 GiB VRAM!
            let slot_ctx = if reserve_peer_slot && n_slots >= 2 && idx == n_slots - 1 {
                max_ctx.min(65536)
            } else {
                max_ctx
            };
            let s = Qwen4SlotStateGpu::alloc_for_passes_kv(
                &weights, slot_ctx, max_passes, &stream, kv_quant,
            )?;
            if idx == 0 {
                chat_max_ctx = s.max_ctx;
            }
            slot_uids.push(s.slot_uid);
            slots.push(Mutex::new(s));
        }
        {
            let mut tot_reserved = 0usize;
            let mut tot_physical = 0usize;
            let mut any_vmm = false;
            for sm in &slots {
                let s = sm.lock();
                any_vmm |= s.vmm_paged;
                tot_reserved += s.kv_reserved_bytes();
                tot_physical += s.kv_physical_bytes();
            }
            tracing::info!(
                n_slots,
                max_ctx = chat_max_ctx,
                kv_quant = kv_quant.as_str(),
                vmm_paged = any_vmm,
                kv_reserved_mib = tot_reserved / (1024 * 1024),
                kv_physical_mib = tot_physical / (1024 * 1024),
                "Qwen4 slot pool initialized"
            );
        }
        let mut exec = Qwen4Executor::new_with_max_passes(weights, max_passes)?;
        exec.set_kv_quant(kv_quant)?;
        let init_passes = exec.loop_cfg.passes.clamp(1, max_passes);
        let init_loop_fp = exec.loop_fingerprint();
        let init_spec_method = exec.spec_method.to_u8();
        let prefix_pool = PrefixCheckpointPool::from_env();
        tracing::info!(
            prefix_pool_max = prefix_pool.max_entries(),
            prefix_pool_enabled = prefix_pool.is_enabled(),
            "Qwen4 PrefixCheckpointPool initialized"
        );
        let df2_max_batch = exec.df2_max_batch;
        let vision_cfg = exec.weights.vision.as_ref().map(|t| t.cfg);
        let n_embd = exec.weights.geometry.n_embd;
        let image_token_id = exec.weights.geometry.image_token_id.map(|i| i as u32);
        // Match `ext_slots_b` and `callee_slots_b` to actual physical slots.
        let ext_slots_b = if !reserve_peer_slot || n_slots <= 1 {
            n_slots.max(1)
        } else {
            n_slots - 1
        };
        let callee_slots_b = 1;
        let coordinator = Arc::new(DualMotorCoordinator::new(
            10,
            2,
            ext_slots_b,
            callee_slots_b,
            ink_sha256.clone(),
            qwen_sha.clone(),
            journal_path,
        ));
        let rt = Arc::new(Self {
            model_name,
            max_ctx: chat_max_ctx,
            pack_sha256: qwen_sha,
            ink_sha256,
            tokenizer,
            coordinator,
            exec: parking_lot::FairMutex::new(exec),
            slots,
            slot_pick_mu: Mutex::new(()),
            next_slot_rr: std::sync::atomic::AtomicUsize::new(0),
            active_turns: std::sync::atomic::AtomicUsize::new(0),
            interactive_turns: std::sync::atomic::AtomicUsize::new(0),
            prefilling_turns: std::sync::atomic::AtomicUsize::new(0),
            decoding_turns: std::sync::atomic::AtomicUsize::new(0),
            batch_q: Arc::new(std::sync::Mutex::new(Qwen4BatchQueue::new())),
            batch_cv: Arc::new(std::sync::Condvar::new()),
            queued_decode_len: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            queued_prefill_len: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            batch_shutdown: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            batch_driver: Mutex::new(None),
            batch_steps: std::sync::atomic::AtomicU64::new(0),
            batch_tokens: std::sync::atomic::AtomicU64::new(0),
            piggyback_steps: std::sync::atomic::AtomicU64::new(0),
            piggyback_prefill_tokens: std::sync::atomic::AtomicU64::new(0),
            slot_pos_hints: (0..n_slots)
                .map(|_| std::sync::atomic::AtomicUsize::new(0))
                .collect(),
            total_prompt_tokens: std::sync::atomic::AtomicU64::new(0),
            total_cached_prompt_tokens: std::sync::atomic::AtomicU64::new(0),
            total_prefill_eval_tokens: std::sync::atomic::AtomicU64::new(0),
            total_generated_tokens: std::sync::atomic::AtomicU64::new(0),
            total_completed_turns: std::sync::atomic::AtomicU64::new(0),
            last_decode_tps_x10: std::sync::atomic::AtomicU64::new(0),
            last_prefill_tps_x10: std::sync::atomic::AtomicU64::new(0),
            started_at: std::time::Instant::now(),
            slot_uids,
            last_neural_sample_ms: std::sync::atomic::AtomicU64::new(0),
            neural_pulse: parking_lot::RwLock::new(Qwen4NeuralPulseState::default()),
            df2_max_batch,
            platos_key: Mutex::new(None),
            worker_client: Mutex::new(None),
            dflash2_stats_cache: Mutex::new(None),
            dflash2_batch_stats_cache: Mutex::new(None),
            exec_graph_caps_cache: std::sync::atomic::AtomicU64::new(0),
            exec_graph_reps_cache: std::sync::atomic::AtomicU64::new(0),
            total_graph_caps_hwm: std::sync::atomic::AtomicU64::new(0),
            total_graph_reps_hwm: std::sync::atomic::AtomicU64::new(0),
            spec_method_cache: std::sync::atomic::AtomicU8::new(init_spec_method),
            default_passes: std::sync::atomic::AtomicUsize::new(init_passes),
            max_passes,
            reserve_peer_slot,
            rsi_overlays,
            vision_cfg,
            n_embd,
            image_token_id,
            vision_cache: Mutex::new(VisionEmbeddingCache::default()),
            grammar_vocab: std::sync::OnceLock::new(),
            prefix_pool,
            kv_quant,
            init_loop_fp,
        });
        rt.start_batch_driver_if_enabled();
        Ok(rt)
    }

    /// List all mounted Qwen4 `BARBRSI2` surgical MoE expert overlays.
    pub fn list_rsi_overlays(&self) -> Vec<barbatos_rsi::OverlayInfo> {
        self.rsi_overlays.list_overlays()
    }

    /// Resolve the active overlay numeric ID for a request's optional overlay tag (`0` = base).
    pub fn resolve_rsi_overlay_id(&self, tag: Option<&str>) -> u32 {
        self.rsi_overlays
            .resolve_overlay(tag)
            .map(|h| h.uid() as u32)
            .unwrap_or(0)
    }

    /// Load and mount a live Qwen4 `BARBRSI2` bundle onto GPU without restarting Barbatos.
    pub fn load_rsi_overlay(&self, bundle_path: &Path) -> Result<barbatos_rsi::OverlayInfo> {
        let bundle = barbatos_rsi::DynamicDeltaBundle::load_binary(bundle_path)?;
        let stream = barbatos_cuda_sys::CudaStream::new()?;
        self.rsi_overlays.mount_bundle_gpu(bundle, &stream)
    }

    pub fn promote_rsi_overlay(&self, id: barbatos_rsi::OverlayId) -> Result<()> {
        self.rsi_overlays.promote(id)
    }

    pub fn rollback_rsi_to_base(&self) {
        self.rsi_overlays.rollback_to_base();
    }

    pub fn pin_rsi_overlay(&self, id: barbatos_rsi::OverlayId, holder: &str) -> Result<()> {
        self.rsi_overlays.pin(id, holder)
    }

    pub fn unpin_rsi_overlay(&self, id: barbatos_rsi::OverlayId, holder: &str) -> bool {
        self.rsi_overlays.unpin(id, holder)
    }

    pub fn unload_rsi_overlay(&self, id: barbatos_rsi::OverlayId) -> Result<()> {
        let removed = self.rsi_overlays.unload(id)?;
        if !removed {
            anyhow::bail!("unknown Qwen4 overlay id {}", id.0);
        }
        Ok(())
    }

    /// Load and attach `RadixArk/Qwen4-35B-A3B-Dflash2` GPU speculative drafter onto Motor B.
    pub fn attach_dflash2_dir(&self, dir: &Path) -> Result<u64> {
        let mut exec = self.exec.lock();
        let vram = exec.attach_dflash2(dir)?;
        *self.dflash2_stats_cache.lock() = Some((0, 0, 0, 0));
        *self.dflash2_batch_stats_cache.lock() =
            Some(crate::qwen4_dflash2::Qwen4Dflash2BatchStats::default());
        self.spec_method_cache.store(
            exec.spec_method.to_u8(),
            std::sync::atomic::Ordering::Relaxed,
        );
        if super::runtime_config::prewarm_graphs_from_env() {
            let prewarm_b = self
                .df2_max_batch
                .min(self.slots.len())
                .min(crate::qwen4::qwen4_batch_spec_max_b());
            if prewarm_b >= 2 {
                let mut guards: Vec<parking_lot::MutexGuard<'_, Qwen4SlotStateGpu>> = self
                    .slots
                    .iter()
                    .take(prewarm_b)
                    .map(|m| m.lock())
                    .collect();
                let mut refs: Vec<&mut Qwen4SlotStateGpu> =
                    guards.iter_mut().map(|g| &mut **g).collect();
                let _ = exec.prewarm_hot_cuda_graphs_refs(&mut refs);
            }
        }
        Ok(vram)
    }

    /// The speculative decoding method currently selected on the executor
    /// (`dflash2` after a drafter attach, unless explicitly overridden).
    pub fn spec_method(&self) -> SpecMethod {
        SpecMethod::from_u8(
            self.spec_method_cache
                .load(std::sync::atomic::Ordering::Relaxed),
        )
    }

    /// Latched process-wide Qwen4 speculative / wide-kernel flags for status reporting.
    pub fn spec_flags_snapshot(&self) -> super::SpecFlagsSnapshot {
        super::SpecFlagsSnapshot::current()
    }

    /// Apply an explicit speculative-method selection (see
    /// `Qwen4Executor::set_spec_method` — hard-fails if the requested
    /// drafter is not attached).
    pub fn set_spec_method(&self, method: SpecMethod) -> Result<()> {
        let mut exec = self.exec.lock();
        exec.set_spec_method(method)?;
        self.spec_method_cache.store(
            exec.spec_method.to_u8(),
            std::sync::atomic::Ordering::Relaxed,
        );
        Ok(())
    }

    pub fn dflash2_stats(&self) -> Option<(u64, u64, u64, u64)> {
        if let Some(exec) = self.exec.try_lock() {
            let fresh = exec.dflash2.as_ref().map(|d| {
                (
                    d.total_steps,
                    d.total_accepted_tokens,
                    d.graph_captures,
                    d.graph_replays,
                )
            });
            let fresh_by_batch = exec.dflash2.as_ref().map(|d| d.batch_stats);
            *self.dflash2_stats_cache.lock() = fresh;
            *self.dflash2_batch_stats_cache.lock() = fresh_by_batch;
            fresh
        } else {
            *self.dflash2_stats_cache.lock()
        }
    }

    pub fn dflash2_batch_stats(&self) -> Option<crate::qwen4_dflash2::Qwen4Dflash2BatchStats> {
        if let Some(exec) = self.exec.try_lock() {
            let fresh = exec.dflash2.as_ref().map(|d| d.batch_stats);
            let fresh_totals = exec.dflash2.as_ref().map(|d| {
                (
                    d.total_steps,
                    d.total_accepted_tokens,
                    d.graph_captures,
                    d.graph_replays,
                )
            });
            *self.dflash2_batch_stats_cache.lock() = fresh;
            *self.dflash2_stats_cache.lock() = fresh_totals;
            fresh
        } else {
            *self.dflash2_batch_stats_cache.lock()
        }
    }

    /// Load and upload a version-pinned `.pkey` Level-3 Plato's Key Bridge (`2304 <-> 2048`) to GPU.
    pub fn attach_platos_key_file(&self, pkey_path: &Path) -> Result<usize> {
        let bridge = crate::coupling::PlatosKeyBridge::load_file(
            pkey_path,
            Some(&self.ink_sha256),
            Some(&self.pack_sha256),
        )?;
        let exec = self.exec.lock();
        let gpu = crate::coupling::PlatosKeyGpu::upload(&bridge, &exec.stream)?;
        let vram = gpu.vram_bytes();
        *self.platos_key.lock() = Some(gpu);
        Ok(vram)
    }

    pub fn platos_key_loaded(&self) -> bool {
        self.platos_key.lock().is_some()
    }

    /// Attach an isolated `0600` Unix-socket Tier-1 TIR worker client (`tir_worker.py`) to Qwen4.
    pub fn attach_tir_worker(&self, client: Arc<barbatos_tir::TirWorkerClient>) {
        *self.worker_client.lock() = Some(client);
    }

    pub fn tir_worker_configured(&self) -> bool {
        self.worker_client.lock().is_some()
    }

    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    /// Return the default loop passes (`1..=max_passes`) active on Motor B when a request does not specify an override.
    pub fn default_loop_passes(&self) -> usize {
        self.default_passes
            .load(std::sync::atomic::Ordering::Relaxed)
            .clamp(1, self.max_passes)
    }

    /// Return the maximum loop passes (`1..=3`) supported by Motor B's allocated slot KV/GDN buffers.
    pub fn max_loop_passes(&self) -> usize {
        self.max_passes
    }

    /// Private diagnostic only. Never block the executor for status polling.
    /// Absence means disabled or busy, never a valid zero-valued sample.
    pub fn idle_graph_probe(&self) -> Option<serde_json::Value> {
        if self.active_turns_count() != 0 {
            return None;
        }
        let exec = self.exec.try_lock()?;
        let mut rows = exec.graph_probe.snapshot()?;
        if let Some(df) = exec.dflash2.as_ref() {
            rows.extend(df.graph_probe.snapshot()?);
        }
        drop(exec);
        if self.active_turns_count() != 0 {
            return None;
        }
        serde_json::to_value(rows).ok()
    }

    /// Publish executor-owned graph and DFlash2 counters while `exec` is already locked at the
    /// end of a step so `/v1/status` reads strictly fresh, monotonic telemetry without `try_lock()` misses.
    pub(super) fn publish_exec_telemetry(&self, exec: &Qwen4Executor) {
        use std::sync::atomic::Ordering::Relaxed;
        let mut caps = exec.batch_graph_captures;
        let mut reps = exec.batch_graph_replays;
        if let Some(ref df2) = exec.dflash2 {
            caps += df2.graph_captures;
            reps += df2.graph_replays;
            *self.dflash2_stats_cache.lock() = Some((
                df2.total_steps,
                df2.total_accepted_tokens,
                df2.graph_captures,
                df2.graph_replays,
            ));
            *self.dflash2_batch_stats_cache.lock() = Some(df2.batch_stats);
        }
        self.exec_graph_caps_cache.fetch_max(caps, Relaxed);
        self.exec_graph_reps_cache.fetch_max(reps, Relaxed);
    }

    pub fn graph_stats(&self) -> (u64, u64) {
        use std::sync::atomic::Ordering::Relaxed;
        let mut slot_caps = 0u64;
        let mut slot_reps = 0u64;
        for s in &self.slots {
            if let Some(g) = s.try_lock() {
                slot_caps += g.graph_captures;
                slot_reps += g.graph_replays;
            }
        }
        let (exec_caps, exec_reps) = if let Some(exec) = self.exec.try_lock() {
            self.publish_exec_telemetry(&exec);
            (
                self.exec_graph_caps_cache.load(Relaxed),
                self.exec_graph_reps_cache.load(Relaxed),
            )
        } else {
            (
                self.exec_graph_caps_cache.load(Relaxed),
                self.exec_graph_reps_cache.load(Relaxed),
            )
        };
        let caps = self
            .total_graph_caps_hwm
            .fetch_max(slot_caps.saturating_add(exec_caps), Relaxed)
            .max(slot_caps.saturating_add(exec_caps));
        let reps = self
            .total_graph_reps_hwm
            .fetch_max(slot_reps.saturating_add(exec_reps), Relaxed)
            .max(slot_reps.saturating_add(exec_reps));
        (caps, reps)
    }

    /// Number of Qwen4 turns currently in prefill (reading tokens).
    pub fn prefilling_turns_count(&self) -> usize {
        self.prefilling_turns
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Number of Qwen4 turns currently in decode (generating tokens).
    pub fn decoding_turns_count(&self) -> usize {
        self.decoding_turns
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Lock-free `PrefixCheckpointPool` telemetry `(entries, hits, saved_tokens)` for `/v1/status`.
    pub fn prefix_pool_stats(&self) -> (usize, u64, u64) {
        self.prefix_pool.stats_snapshot()
    }

    /// Resolve the active `Qwen4LoopFingerprint` for `passes` without locking `self.exec`.
    #[inline]
    pub(super) fn active_loop_fp_for_passes(&self, passes: usize) -> Qwen4LoopFingerprint {
        let mut fp = ACTIVE_QWEN4_LOOP_FP.lock().unwrap_or(self.init_loop_fp);
        fp.passes = passes;
        fp
    }

    /// Capture and publish `slot`'s current 4-aligned prefix (`prefix_snap` or `conv_snap`) into
    /// `self.prefix_pool` so concurrent requests can seed zero-copy even while `slot` is busy.
    ///
    /// Deduplicates by exact `(tokens, loop_fp, kv_quant)` BEFORE allocating any GPU buffers,
    /// enforces the 4 GiB free-VRAM reserve guard, and never fails the caller's active turn.
    pub(super) fn publish_slot_prefix_checkpoint(
        &self,
        slot: &mut Qwen4SlotStateGpu,
        tokens: &[u32],
        active_passes: usize,
        is_conv: bool,
        stream: &barbatos_cuda_sys::CudaStream,
    ) {
        if !self.prefix_pool.is_enabled() || tokens.is_empty() || (tokens.len() & 3) != 0 {
            return;
        }
        let mut fp = slot.last_loop_fp;
        fp.passes = active_passes;
        if self
            .prefix_pool
            .contains_exact_and_touch(tokens, fp, slot.kv_quant)
        {
            return;
        }
        match PrefixCheckpoint::capture_from_slot(slot, tokens, fp, is_conv, stream) {
            Ok(Some(cp)) => {
                let pos = cp.pos;
                let shared_chunks = cp.payload.shared_vmm_chunks_total;
                let priv_mib = cp.payload.private_vram_bytes / (1024 * 1024);
                if self.prefix_pool.insert(cp) {
                    tracing::debug!(
                        slot_uid = slot.slot_uid,
                        pos,
                        is_conv,
                        shared_chunks,
                        priv_mib,
                        pool_entries = self.prefix_pool.len(),
                        "published checkpoint to PrefixCheckpointPool"
                    );
                }
            }
            Ok(None) => {}
            Err(e) => {
                tracing::warn!(
                    slot_uid = slot.slot_uid,
                    pos = tokens.len(),
                    is_conv,
                    "failed to publish checkpoint to PrefixCheckpointPool: {e:#}"
                );
            }
        }
    }

    /// Lock-free aggregate token & throughput counters:
    /// `(prompt_read, prefill_eval, cached_read, generated, completed_turns, last_decode_tps, last_prefill_tps, uptime_secs)`.
    pub fn live_token_telemetry(&self) -> (u64, u64, u64, u64, u64, f64, f64, u64) {
        use std::sync::atomic::Ordering::Relaxed;
        (
            self.total_prompt_tokens.load(Relaxed),
            self.total_prefill_eval_tokens.load(Relaxed),
            self.total_cached_prompt_tokens.load(Relaxed),
            self.total_generated_tokens.load(Relaxed),
            self.total_completed_turns.load(Relaxed),
            (self.last_decode_tps_x10.load(Relaxed) as f64) / 10.0,
            (self.last_prefill_tps_x10.load(Relaxed) as f64) / 10.0,
            self.started_at.elapsed().as_secs(),
        )
    }

    /// Strictly numeric, zero-PII aggregate summary of all allocated Qwen4 chat lanes
    /// (safe for live telemetry dashboards — never includes prompt previews or session IDs).
    pub fn aggregate_slots_summary(&self) -> serde_json::Value {
        let chat_lanes = self.num_chat_lanes();
        let mut busy_lanes: usize = 0;
        let mut warm_lanes: usize = 0;
        let mut free_lanes: usize = 0;
        let mut used_kv_tokens: u64 = 0;
        let mut lanes: Vec<serde_json::Value> = Vec::with_capacity(chat_lanes);

        for idx in 0..chat_lanes {
            let (busy, pos) = match self.slots[idx].try_lock() {
                Some(s) => (false, s.pos),
                None => {
                    let hint = self
                        .slot_pos_hints
                        .get(idx)
                        .map(|h| h.load(std::sync::atomic::Ordering::Relaxed))
                        .unwrap_or(0);
                    (true, hint)
                }
            };
            let warm = !busy && pos > 0;
            if busy {
                busy_lanes += 1;
            } else if warm {
                warm_lanes += 1;
            } else {
                free_lanes += 1;
            }
            used_kv_tokens += pos as u64;
            lanes.push(serde_json::json!({
                "i": idx,
                "busy": busy,
                "warm": warm,
                "pos": pos,
            }));
        }

        let total_kv_capacity = (chat_lanes as u64).saturating_mul(self.max_ctx as u64);
        let free_kv_tokens = total_kv_capacity.saturating_sub(used_kv_tokens);

        serde_json::json!({
            "total_lanes": chat_lanes,
            "busy_lanes": busy_lanes,
            "warm_lanes": warm_lanes,
            "free_lanes": free_lanes,
            "max_ctx_per_lane": self.max_ctx,
            "total_kv_capacity": total_kv_capacity,
            "used_kv_tokens": used_kv_tokens,
            "free_kv_tokens": free_kv_tokens,
            "lanes": lanes,
        })
    }

    /// Inspect metadata for all allocated Qwen4 KV/GDN slots (non-blocking if a slot is busy).
    pub fn list_kv_slots(&self) -> Vec<Qwen4SlotSummary> {
        let mut out = Vec::with_capacity(self.slots.len());
        for (idx, m) in self.slots.iter().enumerate() {
            if let Some(s) = m.try_lock() {
                let preview = if !s.prefix_tokens.is_empty() {
                    let take = s.prefix_tokens.len().min(600);
                    let tail_start = s.prefix_tokens.len().saturating_sub(take);
                    let mut raw = Vec::with_capacity(take * 4);
                    for &tid in &s.prefix_tokens[tail_start..] {
                        raw.extend_from_slice(self.tokenizer.token_bytes(tid));
                    }
                    let txt = String::from_utf8_lossy(&raw).into_owned();
                    // Prefer the last <|im_start|>user snippet if present, else compact tail
                    let snip = if let Some(p) = txt.rfind("<|im_start|>user") {
                        let after = &txt[p + "<|im_start|>user".len()..];
                        let body = after.split("<|im_end|>").next().unwrap_or(after).trim();
                        body.chars().take(120).collect::<String>()
                    } else {
                        txt.trim()
                            .chars()
                            .rev()
                            .take(120)
                            .collect::<String>()
                            .chars()
                            .rev()
                            .collect()
                    };
                    snip.replace('\n', " ")
                } else {
                    String::new()
                };
                out.push(Qwen4SlotSummary {
                    slot_idx: idx,
                    slot_uid: s.slot_uid,
                    pos: s.pos,
                    max_ctx: s.max_ctx,
                    prefix_len: s.prefix_tokens.len(),
                    n_full_visits: s.qsa_k.len(),
                    n_lin_visits: s.gdn_ssm_len(),
                    busy: false,
                    is_background: s.is_background,
                    session_id: s.session_id.clone(),
                    last_used_unix: s.last_used_unix,
                    preview,
                });
            } else {
                out.push(Qwen4SlotSummary {
                    slot_idx: idx,
                    slot_uid: 0,
                    pos: 0,
                    max_ctx: self.max_ctx,
                    prefix_len: 0,
                    n_full_visits: 0,
                    n_lin_visits: 0,
                    busy: true,
                    is_background: false,
                    session_id: None,
                    last_used_unix: 0,
                    preview: String::new(),
                });
            }
        }
        out
    }

    /// Read-only binary snapshot of a live Qwen4 slot's FP8 QSA K/V cache (and optional GDN FP32 SSM states).
    ///
    /// Binary format (`BQKV1`):
    /// - 64-byte header (little-endian):
    ///   - `[0..8]`   magic `b"BQKV0001"`
    ///   - `[8..12]`  `slot_idx: u32`
    ///   - `[12..16]` `pos_dumped: u32` (number of token positions copied, `<= max_tokens`)
    ///   - `[16..20]` `total_pos: u32` (actual `slot.pos`)
    ///   - `[20..24]` `n_full: u32` (number of QSA full-attention visits)
    ///   - `[24..28]` `n_head_kv: u32` (2)
    ///   - `[28..32]` `head_dim: u32` (256)
    ///   - `[32..36]` `n_lin_dumped: u32` (0 unless `include_gdn`, else number of GDN SSM matrices)
    ///   - `[36..40]` `ssm_val_heads: u32` (32)
    ///   - `[40..44]` `ssm_head_dim: u32` (128)
    ///   - `[44..48]` `flags: u32` (bit 0 = FP8 E4M3 K/V)
    ///   - `[48..64]` reserved zeroes
    /// - Payload:
    ///   - `qsa_k`: `n_full` contiguous blocks of `pos_dumped * n_head_kv * head_dim` bytes (FP8 E4M3)
    ///   - `qsa_v`: `n_full` contiguous blocks of `pos_dumped * n_head_kv * head_dim` bytes (FP8 E4M3)
    ///   - optional `gdn_ssm`: `n_lin_dumped` contiguous blocks of `ssm_val_heads * ssm_head_dim * ssm_head_dim * 4` bytes (F32)
    pub fn dump_slot_kv_binary(
        &self,
        slot_idx: Option<usize>,
        max_tokens: usize,
        include_gdn: bool,
    ) -> Result<Vec<u8>> {
        let chosen_idx = match slot_idx {
            Some(i) => {
                if i >= self.slots.len() {
                    anyhow::bail!("slot_idx {i} out of range (0..{})", self.slots.len());
                }
                i
            }
            None => {
                let mut best: Option<(usize, usize)> = None;
                for (i, m) in self.slots.iter().enumerate() {
                    if let Some(s) = m.try_lock() {
                        if s.pos > 0 && best.is_none_or(|(_, bp)| s.pos > bp) {
                            best = Some((i, s.pos));
                        }
                    }
                }
                best.map(|(i, _)| i).ok_or_else(|| {
                    anyhow::anyhow!("no populated Qwen4 KV slot found (all slots empty or busy)")
                })?
            }
        };

        let slot = self.slots[chosen_idx].lock();
        if slot.kv_quant == KvQuant::Nvfp4 {
            anyhow::bail!(
                "BQKV1 dump is FP8-only; slot {chosen_idx} uses NVFP4 KV \
                 (packed layout would be mislabeled as FP8)"
            );
        }
        let total_pos = slot.pos;
        if total_pos == 0 {
            anyhow::bail!("slot {chosen_idx} has pos=0 (empty KV cache)");
        }
        let pos_dumped = total_pos.min(max_tokens.clamp(1, 32768));
        let n_full = slot.qsa_k.len();
        let kv_row_bytes = if n_full > 0 && slot.max_ctx > 0 {
            slot.qsa_k[0].bytes() / slot.max_ctx
        } else {
            512
        };
        let n_head_kv: u32 = 2;
        let head_dim: u32 = (kv_row_bytes / n_head_kv as usize).max(1) as u32;
        let per_layer_kv_bytes = pos_dumped * kv_row_bytes;

        let n_lin_dumped = if include_gdn { slot.gdn_ssm_len() } else { 0 };
        let ssm_bytes = if n_lin_dumped > 0 {
            slot.gdn_ssm_visit_bytes
        } else {
            0
        };
        let ssm_val_heads: u32 = 32;
        let ssm_head_dim: u32 = 128;

        let total_bytes = 64 + n_full * per_layer_kv_bytes * 2 + n_lin_dumped * ssm_bytes;
        let mut out = vec![0u8; total_bytes];

        out[0..8].copy_from_slice(b"BQKV0001");
        out[8..12].copy_from_slice(&(chosen_idx as u32).to_le_bytes());
        out[12..16].copy_from_slice(&(pos_dumped as u32).to_le_bytes());
        out[16..20].copy_from_slice(&(total_pos as u32).to_le_bytes());
        out[20..24].copy_from_slice(&(n_full as u32).to_le_bytes());
        out[24..28].copy_from_slice(&n_head_kv.to_le_bytes());
        out[28..32].copy_from_slice(&head_dim.to_le_bytes());
        out[32..36].copy_from_slice(&(n_lin_dumped as u32).to_le_bytes());
        out[36..40].copy_from_slice(&ssm_val_heads.to_le_bytes());
        out[40..44].copy_from_slice(&ssm_head_dim.to_le_bytes());
        out[44..48].copy_from_slice(&1u32.to_le_bytes());

        let stream = barbatos_cuda_sys::CudaStream::new()?;
        let mut off = 64usize;
        for buf in &slot.qsa_k {
            buf.copy_to_host_async(&mut out[off..off + per_layer_kv_bytes], &stream)?;
            off += per_layer_kv_bytes;
        }
        for buf in &slot.qsa_v {
            buf.copy_to_host_async(&mut out[off..off + per_layer_kv_bytes], &stream)?;
            off += per_layer_kv_bytes;
        }
        if include_gdn {
            let dump_bytes = n_lin_dumped * ssm_bytes;
            slot.gdn_ssm_slab
                .copy_to_host_async(&mut out[off..off + dump_bytes], &stream)?;
        }
        stream.sync()?;
        Ok(out)
    }
    /// Fast (~200 ms throttled, 1 ns fast-path) zero-PII GPU VRAM tap of live QSA KV codec activations.
    /// Reads only the latest token row across the 10 base QSA full-attention layers (`L03..L39`):
    /// - NVFP4 KV: 10 layers × 64 B × 2 (K & V per-16-dim `[min, scale]` envelopes) = 1,280 bytes total.
    /// - FP8 KV:   10 layers × 512 B × 2 = 10,240 bytes total.
    ///
    /// Reduces all activations across heads & 16-dim blocks into normalized `0..=100` / `-100..=100`
    /// neural energy/polarity bands (zero text, zero token IDs, zero reconstructible KV state).
    /// Single-lane (`C=1`) convenience wrapper for `maybe_sample_neural_pulse`.
    pub(super) fn maybe_sample_neural_pulse_single(
        &self,
        slot: &mut Qwen4SlotStateGpu,
        stream: &barbatos_cuda_sys::CudaStream,
    ) {
        let refs = [slot];
        self.maybe_sample_neural_pulse(&refs, stream);
    }

    pub(super) fn maybe_sample_neural_pulse(
        &self,
        slot_refs: &[&mut Qwen4SlotStateGpu],
        stream: &barbatos_cuda_sys::CudaStream,
    ) {
        if slot_refs.is_empty() {
            return;
        }
        let now_ms = self.started_at.elapsed().as_millis() as u64;
        let prev_ms = self
            .last_neural_sample_ms
            .load(std::sync::atomic::Ordering::Relaxed);
        if prev_ms != 0 && now_ms.saturating_sub(prev_ms) < 200 {
            return;
        }
        if self
            .last_neural_sample_ms
            .compare_exchange(
                prev_ms,
                now_ms.max(1),
                std::sync::atomic::Ordering::Relaxed,
                std::sync::atomic::Ordering::Relaxed,
            )
            .is_err()
        {
            return;
        }

        // Round-robin across active batch slots so concurrent sessions all paint the live cortex.
        let pick_start = ((now_ms / 200) as usize) % slot_refs.len();
        let mut chosen_opt: Option<&Qwen4SlotStateGpu> = None;
        for step in 0..slot_refs.len() {
            let cand = &*slot_refs[(pick_start + step) % slot_refs.len()];
            if cand.pos > 0 && !cand.qsa_k.is_empty() {
                chosen_opt = Some(cand);
                break;
            }
        }
        let Some(slot) = chosen_opt else {
            return;
        };

        let row = slot.pos.saturating_sub(1);
        if row >= slot.max_ctx {
            return;
        }
        let n_layers = slot.qsa_k.len().min(10);
        if n_layers == 0 {
            return;
        }

        let mut amp = [[0u8; 16]; 10];
        let mut signed = [[0i8; 16]; 10];
        let mut layers = [0.0f32; 10];

        if slot.kv_quant == KvQuant::Nvfp4
            && slot.qsa_k_scl.len() >= n_layers
            && slot.qsa_v_scl.len() >= n_layers
        {
            let mut k_scl_buf = [0u8; 10 * 64];
            let mut v_scl_buf = [0u8; 10 * 64];
            let row_off = row.saturating_mul(64);
            let mut ok = true;
            for l in 0..n_layers {
                let dst_k = &mut k_scl_buf[l * 64..(l + 1) * 64];
                let dst_v = &mut v_scl_buf[l * 64..(l + 1) * 64];
                if slot.qsa_k_scl[l]
                    .copy_range_to_host_async(row_off, dst_k, stream)
                    .is_err()
                    || slot.qsa_v_scl[l]
                        .copy_range_to_host_async(row_off, dst_v, stream)
                        .is_err()
                {
                    ok = false;
                    break;
                }
            }
            if !ok || stream.sync().is_err() {
                return;
            }
            reduce_nvfp4_kv_scales_to_bands(
                n_layers,
                &k_scl_buf,
                &v_scl_buf,
                &mut amp,
                &mut signed,
                &mut layers,
            );
        } else {
            let mut k_buf = vec![0u8; n_layers * 512];
            let mut v_buf = vec![0u8; n_layers * 512];
            let row_off = row.saturating_mul(512);
            let mut ok = true;
            for l in 0..n_layers {
                let dst_k = &mut k_buf[l * 512..(l + 1) * 512];
                let dst_v = &mut v_buf[l * 512..(l + 1) * 512];
                if slot.qsa_k[l]
                    .copy_range_to_host_async(row_off, dst_k, stream)
                    .is_err()
                    || slot.qsa_v[l]
                        .copy_range_to_host_async(row_off, dst_v, stream)
                        .is_err()
                {
                    ok = false;
                    break;
                }
            }
            if !ok || stream.sync().is_err() {
                return;
            }
            reduce_fp8_kv_row_to_bands(
                n_layers,
                &k_buf,
                &v_buf,
                &mut amp,
                &mut signed,
                &mut layers,
            );
        }

        let slot_idx = self
            .slot_uids
            .iter()
            .position(|&u| u == slot.slot_uid)
            .unwrap_or(0);
        let mut st = self.neural_pulse.write();
        let flux = if st.pulse.seq > 0 {
            let mut diff_sum = 0.0f32;
            for l in 0..10 {
                for b in 0..16 {
                    let ds = (signed[l][b] as f32 - st.pulse.signed[l][b] as f32).abs() / 100.0;
                    let da = (amp[l][b] as f32 - st.pulse.amp[l][b] as f32).abs() / 100.0;
                    diff_sum += 0.65 * ds + 0.35 * da;
                }
            }
            (((diff_sum / 160.0) * 2.2).clamp(0.0, 1.0) * 1000.0).round() / 1000.0
        } else {
            0.25
        };
        st.pulse = Qwen4NeuralPulse {
            seq: st.pulse.seq.saturating_add(1),
            age_ms: 0,
            slot_idx,
            pos: slot.pos,
            batch_size: slot_refs.len(),
            kv_quant: slot.kv_quant.as_str(),
            flux,
            layers,
            amp,
            signed,
        };
        st.sample_ms = now_ms;
    }

    /// Lock-free / non-stalling read of the latest live Qwen4 GPU KV codec neural pulse.
    pub fn neural_pulse_snapshot(&self) -> Qwen4NeuralPulse {
        let now_ms = self.started_at.elapsed().as_millis() as u64;
        let st = self.neural_pulse.read();
        let mut out = st.pulse.clone();
        if out.seq > 0 {
            out.age_ms = now_ms.saturating_sub(st.sample_ms);
        }
        out
    }
}

impl Drop for Qwen4PeerRuntime {
    fn drop(&mut self) {
        self.stop_batch_driver();
    }
}

#[inline]
pub(super) fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0x0f) as i32;
    let man = (b & 0x07) as f32;
    if exp == 15 && (b & 0x07) == 7 {
        0.0
    } else if exp == 0 {
        sign * (man / 8.0) * (1.0f32 / 64.0f32)
    } else {
        sign * (1.0 + man / 8.0) * 2.0f32.powi(exp - 7)
    }
}

pub(super) fn reduce_nvfp4_kv_scales_to_bands(
    n_layers: usize,
    k_scl_buf: &[u8],
    v_scl_buf: &[u8],
    amp: &mut [[u8; 16]; 10],
    signed: &mut [[i8; 16]; 10],
    layers: &mut [f32; 10],
) {
    let lim = n_layers.min(10);
    for l in 0..lim {
        let kb = &k_scl_buf[l * 64..(l + 1) * 64];
        let vb = &v_scl_buf[l * 64..(l + 1) * 64];
        let mut layer_acc = 0.0f32;
        for b in 0..16 {
            let mut span_sum = 0.0f32;
            let mut mid_sum = 0.0f32;
            for hk in 0..2 {
                let off = hk * 32 + b * 2;
                let k_mn = fp8_e4m3_to_f32(kb[off]);
                let k_sc = fp8_e4m3_to_f32(kb[off + 1]).max(0.0);
                let v_mn = fp8_e4m3_to_f32(vb[off]);
                let v_sc = fp8_e4m3_to_f32(vb[off + 1]).max(0.0);
                // Weighted blend: Key provides positional/routing structure, Value carries semantic energy
                let k_span = 15.0 * k_sc;
                let v_span = 15.0 * v_sc;
                span_sum += 0.45 * k_span + 0.55 * v_span;
                mid_sum += 0.45 * (k_mn + 7.5 * k_sc) + 0.55 * (v_mn + 7.5 * v_sc);
            }
            let avg_span = span_sum * 0.5;
            let avg_mid = mid_sum * 0.5;
            let a_norm = (avg_span * 0.28).tanh().clamp(0.0, 1.0);
            let s_norm = (avg_mid * 0.72).tanh().clamp(-1.0, 1.0);
            amp[l][b] = (a_norm * 100.0).round().clamp(0.0, 100.0) as u8;
            signed[l][b] = (s_norm * 100.0).round().clamp(-100.0, 100.0) as i8;
            layer_acc += a_norm;
        }
        layers[l] = ((layer_acc / 16.0) * 1000.0).round() / 1000.0;
    }
}

pub(super) fn reduce_fp8_kv_row_to_bands(
    n_layers: usize,
    k_buf: &[u8],
    v_buf: &[u8],
    amp: &mut [[u8; 16]; 10],
    signed: &mut [[i8; 16]; 10],
    layers: &mut [f32; 10],
) {
    let lim = n_layers.min(10);
    for l in 0..lim {
        let kb = &k_buf[l * 512..(l + 1) * 512];
        let vb = &v_buf[l * 512..(l + 1) * 512];
        let mut layer_acc = 0.0f32;
        for b in 0..16 {
            let mut abs_sum = 0.0f32;
            let mut sgn_sum = 0.0f32;
            for hk in 0..2 {
                let base = hk * 256 + b * 16;
                for d in 0..16 {
                    let kv = fp8_e4m3_to_f32(kb[base + d]);
                    let vv = fp8_e4m3_to_f32(vb[base + d]);
                    abs_sum += 0.45 * kv.abs() + 0.55 * vv.abs();
                    sgn_sum += 0.45 * kv + 0.55 * vv;
                }
            }
            let a_norm = ((abs_sum / 32.0) * 0.65).tanh().clamp(0.0, 1.0);
            let s_norm = ((sgn_sum / 32.0) * 1.15).tanh().clamp(-1.0, 1.0);
            amp[l][b] = (a_norm * 100.0).round().clamp(0.0, 100.0) as u8;
            signed[l][b] = (s_norm * 100.0).round().clamp(-100.0, 100.0) as i8;
            layer_acc += a_norm;
        }
        layers[l] = ((layer_acc / 16.0) * 1000.0).round() / 1000.0;
    }
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct Qwen4NeuralPulse {
    pub seq: u64,
    pub age_ms: u64,
    pub slot_idx: usize,
    pub pos: usize,
    pub batch_size: usize,
    pub kv_quant: &'static str,
    pub flux: f32,
    pub layers: [f32; 10],
    pub amp: [[u8; 16]; 10],
    pub signed: [[i8; 16]; 10],
}

impl Default for Qwen4NeuralPulse {
    fn default() -> Self {
        Self {
            seq: 0,
            age_ms: 0,
            slot_idx: 0,
            pos: 0,
            batch_size: 0,
            kv_quant: "nvfp4",
            flux: 0.0,
            layers: [0.0; 10],
            amp: [[0; 16]; 10],
            signed: [[0; 16]; 10],
        }
    }
}

#[derive(Debug, Clone, Default)]
pub(super) struct Qwen4NeuralPulseState {
    pub(super) pulse: Qwen4NeuralPulse,
    pub(super) sample_ms: u64,
}

#[cfg(test)]
mod neural_pulse_tests {
    use super::*;

    #[test]
    fn fp8_e4m3_decode_matches_spec() {
        assert_eq!(fp8_e4m3_to_f32(0x00), 0.0);
        assert!((fp8_e4m3_to_f32(0x38) - 1.0).abs() < 1e-6); // exp=7, man=0 -> 1.0
        assert!((fp8_e4m3_to_f32(0xB8) + 1.0).abs() < 1e-6); // -1.0
        assert_eq!(fp8_e4m3_to_f32(0x7F), 0.0); // NaN sentinel -> 0
    }

    #[test]
    fn nvfp4_scale_reduction_produces_bounded_bands() {
        let mut k = [0u8; 10 * 64];
        let mut v = [0u8; 10 * 64];
        // Layer 0, band 0, head 0: min=-1.0 (0xB8), scale=0.25 (exp=5 -> 0x28)
        k[0] = 0xB8;
        k[1] = 0x28;
        v[0] = 0x38; // +1.0
        v[1] = 0x30; // 0.5
        let mut amp = [[0u8; 16]; 10];
        let mut signed = [[0i8; 16]; 10];
        let mut layers = [0.0f32; 10];
        reduce_nvfp4_kv_scales_to_bands(10, &k, &v, &mut amp, &mut signed, &mut layers);
        assert!(amp[0][0] > 20 && amp[0][0] <= 100);
        assert!(signed[0][0] > 0 && signed[0][0] <= 100);
        assert!(layers[0] > 0.0 && layers[0] <= 1.0);
    }
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct Qwen4SlotSummary {
    pub slot_idx: usize,
    pub slot_uid: u64,
    pub pos: usize,
    pub max_ctx: usize,
    pub prefix_len: usize,
    pub n_full_visits: usize,
    pub n_lin_visits: usize,
    pub busy: bool,
    pub is_background: bool,
    pub session_id: Option<String>,
    pub last_used_unix: u64,
    pub preview: String,
}
