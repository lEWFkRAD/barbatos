//! `Qwen4PeerRuntime`: model loading, slot pool ownership, RSI/DFlash2/LoopV4/TIR attach & telemetry.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::Result;
use barbatos_loader::{BasaltContainer, ModelPack, Qwen4Tokenizer};
use parking_lot::Mutex;

use crate::dual_motor::DualMotorCoordinator;
use crate::qwen4_weights::Qwen4Weights;

use super::scheduler::Qwen4BatchQueue;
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

    pub(super) fn insert(&mut self, key: ([u8; 32], i64), token_count: usize, embeddings: Arc<Vec<f32>>) {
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
    pub(super) batch_q: std::sync::Mutex<Qwen4BatchQueue>,
    pub(super) batch_cv: std::sync::Condvar,
    pub(super) batch_steps: std::sync::atomic::AtomicU64,
    pub(super) batch_tokens: std::sync::atomic::AtomicU64,
    /// Cached `Qwen4Executor::df2_max_batch` (`BARBATOS_DF2_MAX_BATCH`) for lock-free batch policy lookup.
    pub(super) df2_max_batch: usize,
    /// Optional Level-3 GPU-resident Plato's Key Bridge (`2304 <-> 2048`, ~18 MiB BF16 VRAM)
    pub(super) platos_key: Mutex<Option<crate::coupling::PlatosKeyGpu>>,
    /// Optional isolated `0600` Unix-socket Tier-1 TIR worker client (`tir_worker.py`).
    pub(super) worker_client: Mutex<Option<Arc<barbatos_tir::TirWorkerClient>>>,
    /// Lock-free / non-blocking snapshot of DFlash2 telemetry so `/v1/status` never stalls on `exec.lock()`.
    pub(super) dflash2_stats_cache: Mutex<Option<(u64, u64, u64, u64)>>,
    /// Lock-free / non-blocking snapshot of MTP telemetry `(steps, accepted_tokens)` for `/v1/status`.
    pub(super) mtp_stats_cache: Mutex<Option<(u64, u64)>>,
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
}

impl Qwen4PeerRuntime {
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
        Self::load_inner(pack_path, max_ctx, max_passes, ink_sha256, journal_path, true)
    }

    /// Load standalone Qwen4-35B-A3B without Motor A (Inkling): allocates ALL `BARBATOS_QWEN4_SLOTS`
    /// (default 12 in standalone mode, up to 32) at full `max_ctx` with zero reserved peer tail slot.
    pub fn load_standalone_with_max_passes(
        pack_path: &Path,
        max_ctx: usize,
        max_passes: usize,
        journal_path: Option<PathBuf>,
    ) -> Result<Arc<Self>> {
        Self::load_inner(pack_path, max_ctx, max_passes, String::new(), journal_path, false)
    }

    fn load_inner(
        pack_path: &Path,
        max_ctx: usize,
        max_passes: usize,
        ink_sha256: String,
        journal_path: Option<PathBuf>,
        reserve_peer_slot: bool,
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
        let n_slots = std::env::var("BARBATOS_QWEN4_SLOTS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(default_slots)
            .clamp(1, 32);
        let mut slots = Vec::with_capacity(n_slots);
        let mut chat_max_ctx = max_ctx;
        for idx in 0..n_slots {
            // In Dual-Motor mode (reserve_peer_slot && n_slots >= 2), the last slot is dedicated
            // exclusively to `eval_topk_sync` (Dual-Barycenter); capping it at 65K saves ~4.75 GiB VRAM!
            let slot_ctx = if reserve_peer_slot && n_slots >= 2 && idx == n_slots - 1 {
                max_ctx.min(65536)
            } else {
                max_ctx
            };
            let s = Qwen4SlotStateGpu::alloc_for_passes(&weights, slot_ctx, max_passes, &stream)?;
            if idx == 0 {
                chat_max_ctx = s.max_ctx;
            }
            slots.push(Mutex::new(s));
        }
        let exec = Qwen4Executor::new_with_max_passes(weights, max_passes)?;
        let init_passes = exec.loop_cfg.passes.clamp(1, max_passes);
        let init_spec_method = exec.spec_method.to_u8();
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
        Ok(Arc::new(Self {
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
            batch_q: std::sync::Mutex::new(Qwen4BatchQueue {
                leader_active: false,
                queue: std::collections::VecDeque::with_capacity(16),
            }),
            batch_cv: std::sync::Condvar::new(),
            batch_steps: std::sync::atomic::AtomicU64::new(0),
            batch_tokens: std::sync::atomic::AtomicU64::new(0),
            df2_max_batch,
            platos_key: Mutex::new(None),
            worker_client: Mutex::new(None),
            dflash2_stats_cache: Mutex::new(None),
            mtp_stats_cache: Mutex::new(None),
            spec_method_cache: std::sync::atomic::AtomicU8::new(init_spec_method),
            default_passes: std::sync::atomic::AtomicUsize::new(init_passes),
            max_passes,
            reserve_peer_slot,
            rsi_overlays,
            vision_cfg,
            n_embd,
            image_token_id,
            vision_cache: Mutex::new(VisionEmbeddingCache::default()),
        }))
    }

    /// List all mounted Qwen4 `BARBRSI2` surgical MoE expert overlays.
    pub fn list_rsi_overlays(&self) -> Vec<barbatos_rsi::OverlayInfo> {
        self.rsi_overlays.list_overlays()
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

    /// Load and upload an Open-Channel `v4` pure-recurrence loop adapter (`Looped-Qwen4-35B-A3B`).
    pub fn attach_loop_v4_file(&self, adapter_dir: &Path) -> Result<usize> {
        if self.max_passes <= 1 {
            anyhow::bail!(
                "cannot attach v4 loop adapter when Qwen4PeerRuntime was allocated with max_passes=1"
            );
        }
        let mut exec = self.exec.lock();
        let adp = Arc::new(crate::qwen4_loop_v4::Qwen4LoopAdapterV4::load(
            adapter_dir,
            &exec.stream,
        )?);
        let vram = adp.total_vram_bytes;
        exec.set_loop_v4_adapter(adp)?;
        self.default_passes.store(
            exec.loop_cfg.passes.clamp(1, 3),
            std::sync::atomic::Ordering::Relaxed,
        );
        Ok(vram)
    }

    /// Load and attach `RadixArk/Qwen4-35B-A3B-Dflash2` GPU speculative drafter onto Motor B.
    pub fn attach_dflash2_dir(&self, dir: &Path) -> Result<u64> {
        let mut exec = self.exec.lock();
        let vram = exec.attach_dflash2(dir)?;
        *self.dflash2_stats_cache.lock() = Some((0, 0, 0, 0));
        self.spec_method_cache.store(
            exec.spec_method.to_u8(),
            std::sync::atomic::Ordering::Relaxed,
        );
        Ok(vram)
    }

    /// Load and attach the pack's own NextN/MTP head as the speculative
    /// drafter (Phase 2). Bails if the pack carries no complete MTP head.
    /// Sets the executor's spec method to `SpecMethod::Mtp` on success.
    pub fn attach_mtp(&self) -> Result<u64> {
        let mut exec = self.exec.lock();
        let vram = exec.attach_mtp()?;
        *self.mtp_stats_cache.lock() = Some((0, 0));
        self.spec_method_cache.store(
            exec.spec_method.to_u8(),
            std::sync::atomic::Ordering::Relaxed,
        );
        Ok(vram)
    }

    /// Whether the MTP runtime is attached on the executor.
    pub fn mtp_loaded(&self) -> bool {
        self.mtp_stats().is_some()
    }

    /// Non-blocking snapshot of MTP telemetry `(total_steps, total_accepted_tokens)`.
    pub fn mtp_stats(&self) -> Option<(u64, u64)> {
        if let Some(exec) = self.exec.try_lock() {
            let fresh = exec
                .mtp
                .as_ref()
                .map(|m| (m.total_steps, m.total_accepted_tokens));
            *self.mtp_stats_cache.lock() = fresh;
            fresh
        } else {
            *self.mtp_stats_cache.lock()
        }
    }

    /// The speculative decoding method currently selected on the executor
    /// (`dflash2` or `mtp` after a drafter attach, unless explicitly overridden).
    pub fn spec_method(&self) -> SpecMethod {
        SpecMethod::from_u8(
            self.spec_method_cache
                .load(std::sync::atomic::Ordering::Relaxed),
        )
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
            *self.dflash2_stats_cache.lock() = fresh;
            fresh
        } else {
            *self.dflash2_stats_cache.lock()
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

    pub fn graph_stats(&self) -> (u64, u64) {
        let mut caps = 0u64;
        let mut reps = 0u64;
        for s in &self.slots {
            if let Some(g) = s.try_lock() {
                caps += g.graph_captures;
                reps += g.graph_replays;
            }
        }
        (caps, reps)
    }
}
