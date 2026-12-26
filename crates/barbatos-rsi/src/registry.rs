//! Zero-Restart Surgical MoE Expert Delta Overlay Registry.
//!
//! Maintains an immutable `[24][128]` base pointer table of GPU `u64` device addresses and
//! mounts up to [`MAX_ACTIVE_OVERLAYS`] (16) live overlays on top via copy-on-write
//! `Arc<OverlayTable>` snapshots:
//!
//! - Readers (`resolve_overlay`, `resolve_default`) acquire a snapshot `Arc<OverlayHandle>`
//!   without ever blocking on PCIe H2D uploads or holding locks across GPU execution.
//! - Each `OverlayHandle` refcounts the underlying `DeviceBuf` (or mock) allocations, so
//!   `unload(id)` immediately removes the overlay from future routing while guaranteeing
//!   VRAM is **never** freed until every in-flight decode slot drops its handle.
//! - `promote(id)` and `rollback_to_base()` perform atomic pointer-table swaps with zero
//!   process restart and zero `.basalt` repatching.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use anyhow::{bail, ensure, Result};
use barbatos_cuda_sys::{CudaStream, DeviceBuf};
use barbatos_loader::ModelPack;
use parking_lot::{Mutex, RwLock};
use serde::{Deserialize, Serialize};
use tracing::{info, warn};

use crate::bundle::{DeltaBundle, ExpertPatch};
use crate::quant::{
    EXPERTS_PER_LAYER, NUM_LAYERS, NVFP4_EXPERT_BLOB_BYTES, NVFP4_LAYER_END, N_EMBD, N_FF_EXP,
    Q8_0_EXPERT_BLOB_BYTES,
};

/// Maximum number of simultaneously mounted non-base overlays.
pub const MAX_ACTIVE_OVERLAYS: usize = 16;

/// Reserved identifier for the immutable base model pointer table.
pub const BASE_OVERLAY_ID: OverlayId = OverlayId(0);

/// Exact byte length of a flat `[24][128]` `u64` GPU pointer table (`24,576` bytes).
pub const EXPERT_PTR_TABLE_BYTES: usize =
    NUM_LAYERS * EXPERTS_PER_LAYER * std::mem::size_of::<u64>();

/// Unique overlay identifier (`OverlayId(0)` is always the immutable base model).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct OverlayId(pub u32);

/// Public metadata snapshot returned by [`ExpertOverlayRegistry::list_overlays`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OverlayInfo {
    pub id: OverlayId,
    pub tag: String,
    pub patched_experts: usize,
    pub active_default: bool,
    #[serde(default)]
    pub vram_bytes: usize,
    /// Number of live external `Arc<OverlayHandle>` references (e.g. in-flight decode slots).
    #[serde(default)]
    pub active_refs: usize,
    /// Job/operator pin holders protecting this overlay from unload (e.g. `["job:<uuid>"]`).
    #[serde(default)]
    pub pinned_by: Vec<String>,
}

/// Type-erased owner of an uploaded expert weight allocation (e.g. `barbatos_cuda_sys::DeviceBuf`
/// or a mock host allocation guard in unit tests).
pub trait ExpertAllocation: Send + Sync + 'static {}
impl<T: Send + Sync + 'static> ExpertAllocation for T {}

/// Result returned by an upload callback passed to [`ExpertOverlayRegistry::mount_prequantized_overlay`].
pub struct UploadedExpert {
    /// GPU device virtual address (or mock address in unit tests) of the uploaded expert blob.
    pub device_addr: u64,
    /// Byte length of the uploaded blob.
    pub bytes: usize,
    /// RAII allocation handle dropped only when the overlay is unloaded and all handles drop.
    pub backing: Box<dyn ExpertAllocation>,
}

impl UploadedExpert {
    /// Wrap a real CUDA [`DeviceBuf`] allocation.
    pub fn from_device_buf(buf: DeviceBuf) -> Self {
        let device_addr = buf.device_addr();
        let bytes = buf.bytes();
        Self {
            device_addr,
            bytes,
            backing: Box::new(buf),
        }
    }

    /// Construct from a custom mock address and RAII guard (for host-side unit tests).
    pub fn from_mock<T: Send + Sync + 'static>(device_addr: u64, bytes: usize, backing: T) -> Self {
        Self {
            device_addr,
            bytes,
            backing: Box::new(backing),
        }
    }
}

/// Immutable, reference-counted handle to a resolved expert pointer table and its
/// backing VRAM allocations.
///
/// Holding an `Arc<OverlayHandle>` for the duration of a decode slot or request guarantees
/// that patched expert VRAM cannot be freed out from under active CUDA kernels even if
/// the overlay is concurrently rolled back or unloaded.
pub struct OverlayHandle {
    id: OverlayId,
    tag: String,
    ptrs: Box<[[u64; EXPERTS_PER_LAYER]; NUM_LAYERS]>,
    patched_experts: Vec<(u16, u16)>,
    vram_bytes: usize,
    _allocations: Vec<Box<dyn ExpertAllocation>>,
}

impl std::fmt::Debug for OverlayHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OverlayHandle")
            .field("id", &self.id)
            .field("tag", &self.tag)
            .field("patched_experts", &self.patched_experts.len())
            .field("vram_bytes", &self.vram_bytes)
            .finish()
    }
}

impl OverlayHandle {
    pub fn id(&self) -> OverlayId {
        self.id
    }

    pub fn tag(&self) -> &str {
        &self.tag
    }

    /// Full `[24][128]` GPU device pointer table for this overlay.
    pub fn ptr_table(&self) -> &[[u64; EXPERTS_PER_LAYER]; NUM_LAYERS] {
        &self.ptrs
    }

    /// Look up the GPU device address for `(layer, expert)`, returning `None` if out of bounds.
    #[inline]
    pub fn try_expert_ptr(&self, layer: usize, expert: usize) -> Option<u64> {
        self.ptrs.get(layer)?.get(expert).copied()
    }

    /// Look up the GPU device address for `(layer, expert)` (returns `0` if out of bounds).
    #[inline]
    pub fn expert_ptr(&self, layer: usize, expert: usize) -> u64 {
        self.try_expert_ptr(layer, expert).unwrap_or(0)
    }

    /// List of `(layer, expert)` pairs overridden relative to the base model.
    pub fn patched_experts(&self) -> &[(u16, u16)] {
        &self.patched_experts
    }

    /// Total GPU VRAM bytes owned exclusively by this overlay's delta experts.
    pub fn vram_bytes(&self) -> usize {
        self.vram_bytes
    }

    /// Serialize the exact `[24][128]` `u64` pointer table (`24,576` little-endian bytes)
    /// ready to upload directly to GPU `slot_expert_ptrs`.
    pub fn device_ptr_table_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(EXPERT_PTR_TABLE_BYTES);
        for layer_ptrs in &self.ptrs {
            for &ptr in layer_ptrs {
                out.extend_from_slice(&ptr.to_le_bytes());
            }
        }
        debug_assert_eq!(out.len(), EXPERT_PTR_TABLE_BYTES);
        out
    }

    /// Write the `[24][128]` `u64` pointer table into a caller-provided slice (e.g. a pinned buffer).
    pub fn write_ptr_table_bytes(&self, dst: &mut [u8]) -> Result<()> {
        ensure!(
            dst.len() == EXPERT_PTR_TABLE_BYTES,
            "destination buffer must be {EXPERT_PTR_TABLE_BYTES} bytes, got {}",
            dst.len()
        );
        let mut off = 0;
        for layer_ptrs in &self.ptrs {
            for &ptr in layer_ptrs {
                dst[off..off + 8].copy_from_slice(&ptr.to_le_bytes());
                off += 8;
            }
        }
        Ok(())
    }
}

/// Immutable point-in-time snapshot of all mounted overlays and the active default.
#[derive(Debug, Clone)]
pub struct OverlayTable {
    active_default: OverlayId,
    base: Arc<OverlayHandle>,
    overlays: Vec<Arc<OverlayHandle>>,
}

impl OverlayTable {
    /// Active default overlay ID (`OverlayId(0)` when serving the base model).
    pub fn active_default_id(&self) -> OverlayId {
        self.active_default
    }

    /// Immutable handle for `OverlayId(0)` (base model).
    pub fn base_handle(&self) -> Arc<OverlayHandle> {
        Arc::clone(&self.base)
    }

    /// Resolve the current active default overlay handle (infallible).
    pub fn default_handle(&self) -> Arc<OverlayHandle> {
        if self.active_default == BASE_OVERLAY_ID {
            return Arc::clone(&self.base);
        }
        self.overlays
            .iter()
            .find(|h| h.id == self.active_default)
            .map(Arc::clone)
            .unwrap_or_else(|| Arc::clone(&self.base))
    }

    /// Look up an overlay handle by ID (`OverlayId(0)` returns base).
    pub fn get_by_id(&self, id: OverlayId) -> Option<Arc<OverlayHandle>> {
        if id == BASE_OVERLAY_ID {
            return Some(Arc::clone(&self.base));
        }
        self.overlays.iter().find(|h| h.id == id).map(Arc::clone)
    }

    /// Look up an overlay handle by tag (`"base"` returns base).
    pub fn get_by_tag(&self, tag: &str) -> Option<Arc<OverlayHandle>> {
        if tag == "base" {
            return Some(Arc::clone(&self.base));
        }
        self.overlays.iter().find(|h| h.tag == tag).map(Arc::clone)
    }

    /// Resolve either the active default (`None` / `Some("")`) or a requested A/B shadow tag.
    pub fn resolve(&self, header_tag: Option<&str>) -> Result<Arc<OverlayHandle>> {
        match header_tag {
            None | Some("") => Ok(self.default_handle()),
            Some(tag) => self
                .get_by_tag(tag)
                .ok_or_else(|| anyhow::anyhow!("unknown overlay tag '{tag}'")),
        }
    }

    /// Number of currently mounted non-base overlays (`0..=MAX_ACTIVE_OVERLAYS`).
    pub fn mounted_count(&self) -> usize {
        self.overlays.len()
    }
}

/// Thread-safe, zero-restart MoE Expert Delta Overlay Registry.
pub struct ExpertOverlayRegistry {
    base_ptrs: Box<[[u64; EXPERTS_PER_LAYER]; NUM_LAYERS]>,
    table: RwLock<Arc<OverlayTable>>,
    /// Serializes mutating control-plane operations without blocking hot-path readers
    /// during PCIe H2D uploads.
    write_mu: Mutex<()>,
    next_id: AtomicU32,
    /// Active pin holders per overlay ID (e.g. long-running Modesty jobs pinning
    /// an overlay across zero-restart promotions).
    pins: Mutex<HashMap<OverlayId, HashSet<String>>>,
}

impl ExpertOverlayRegistry {
    /// Create a new registry seeded with the immutable base model `[24][128]` GPU address table.
    pub fn new(base_ptrs: [[u64; EXPERTS_PER_LAYER]; NUM_LAYERS]) -> Self {
        let base_box = Box::new(base_ptrs);
        let base_handle = Arc::new(OverlayHandle {
            id: BASE_OVERLAY_ID,
            tag: "base".to_string(),
            ptrs: base_box.clone(),
            patched_experts: Vec::new(),
            vram_bytes: 0,
            _allocations: Vec::new(),
        });
        let table = Arc::new(OverlayTable {
            active_default: BASE_OVERLAY_ID,
            base: base_handle,
            overlays: Vec::with_capacity(MAX_ACTIVE_OVERLAYS),
        });
        Self {
            base_ptrs: base_box,
            table: RwLock::new(table),
            write_mu: Mutex::new(()),
            next_id: AtomicU32::new(1),
            pins: Mutex::new(HashMap::new()),
        }
    }

    /// Access the immutable base `[24][128]` GPU device pointer table.
    pub fn base_ptrs(&self) -> &[[u64; EXPERTS_PER_LAYER]; NUM_LAYERS] {
        &self.base_ptrs
    }

    /// Grab an immutable `Arc<OverlayTable>` snapshot without holding any lock afterward.
    #[inline]
    pub fn snapshot(&self) -> Arc<OverlayTable> {
        Arc::clone(&self.table.read())
    }

    /// Mount a pre-quantized overlay into the registry using a caller-supplied upload function.
    ///
    /// - The newly mounted overlay starts in **shadow** mode (not promoted to default until
    ///   [`Self::promote`] is called), allowing safe A/B evaluation via `resolve_overlay(Some(tag))`.
    /// - Supports both real GPU uploads (`DeviceBuf` + `CudaStream`) and mock host-address
    ///   uploads in unit tests.
    /// - If `upload_fn` fails partway through, all previously uploaded allocations in this
    ///   mount call are dropped cleanly and the registry state is unchanged.
    pub fn mount_prequantized_overlay<F>(
        &self,
        tag: impl Into<String>,
        blobs: Vec<ExpertPatch>,
        upload_fn: F,
    ) -> Result<OverlayId>
    where
        F: FnMut(&ExpertPatch) -> Result<UploadedExpert>,
    {
        self.mount_prequantized_overlay_with_stream(tag.into(), &blobs, None, upload_fn)
    }

    fn mount_prequantized_overlay_with_stream<F>(
        &self,
        tag: String,
        blobs: &[ExpertPatch],
        sync_stream: Option<&CudaStream>,
        mut upload_fn: F,
    ) -> Result<OverlayId>
    where
        F: FnMut(&ExpertPatch) -> Result<UploadedExpert>,
    {
        struct StreamSyncOnDrop<'a> {
            stream: &'a CudaStream,
            armed: bool,
        }
        impl Drop for StreamSyncOnDrop<'_> {
            fn drop(&mut self) {
                if self.armed {
                    let _ = self.stream.sync();
                }
            }
        }

        ensure!(!tag.trim().is_empty(), "overlay tag must not be empty");
        ensure!(
            tag != "base",
            "overlay tag 'base' is reserved for OverlayId(0)"
        );
        ensure!(
            !blobs.is_empty(),
            "overlay '{tag}' must contain at least one expert patch"
        );

        // Validate patches before acquiring the control-plane mutex or allocating VRAM.
        let mut seen = HashSet::with_capacity(blobs.len());
        for p in blobs {
            p.validate(false)?;
            ensure!(
                p.format != crate::bundle::ExpertFormat::F32,
                "mount_prequantized_overlay requires pre-quantized NVFP4/Q8_0 patches, got F32 at L{}E{}",
                p.layer,
                p.expert
            );
            if !seen.insert((p.layer, p.expert)) {
                bail!(
                    "duplicate expert patch (layer={}, expert={})",
                    p.layer,
                    p.expert
                );
            }
        }

        // Serialize control-plane mutations while keeping hot-path readers lock-free during upload.
        let _guard = self.write_mu.lock();

        {
            let cur = self.snapshot();
            ensure!(
                cur.overlays.len() < MAX_ACTIVE_OVERLAYS,
                "cannot mount overlay '{tag}': max active overlays ({MAX_ACTIVE_OVERLAYS}) reached"
            );
            ensure!(
                cur.get_by_tag(&tag).is_none(),
                "overlay with tag '{tag}' is already mounted"
            );
        }

        // Build the new [24][128] pointer table starting from the immutable base pointers.
        let mut ptrs = self.base_ptrs.clone();
        let mut patched_experts = Vec::with_capacity(blobs.len());
        let mut allocations: Vec<Box<dyn ExpertAllocation>> = Vec::with_capacity(blobs.len());
        let mut vram_bytes = 0usize;

        // Declared AFTER `allocations` so on any early error/panic it drops FIRST and
        // synchronizes in-flight async H2D DMAs BEFORE `allocations` (DeviceBufs) or
        // the caller's `blobs` (host buffers) are freed!
        let mut sync_guard = sync_stream.map(|stream| StreamSyncOnDrop {
            stream,
            armed: false,
        });

        for patch in blobs {
            if let Some(g) = sync_guard.as_mut() {
                g.armed = true;
            }
            let uploaded = upload_fn(patch)?;
            ensure!(
                uploaded.device_addr != 0,
                "upload_fn returned null device address for L{}E{}",
                patch.layer,
                patch.expert
            );
            ptrs[patch.layer as usize][patch.expert as usize] = uploaded.device_addr;
            patched_experts.push((patch.layer, patch.expert));
            vram_bytes = vram_bytes.saturating_add(uploaded.bytes);
            allocations.push(uploaded.backing);
        }

        // Synchronize stream once all H2D copies are enqueued and disarm the error guard.
        if let Some(mut g) = sync_guard.take() {
            let sync_res = g.stream.sync();
            g.armed = false;
            sync_res?;
        }

        // Atomic copy-on-write publish with wraparound/collision-safe non-zero ID allocation.
        let mut w = self.table.write();
        let id = loop {
            let raw = self.next_id.fetch_add(1, Ordering::Relaxed);
            if raw == BASE_OVERLAY_ID.0 {
                continue;
            }
            let candidate = OverlayId(raw);
            if w.get_by_id(candidate).is_none() {
                break candidate;
            }
        };
        let handle = Arc::new(OverlayHandle {
            id,
            tag: tag.clone(),
            ptrs,
            patched_experts,
            vram_bytes,
            _allocations: allocations,
        });

        let mut next_table = (**w).clone();
        next_table.overlays.push(handle);
        *w = Arc::new(next_table);

        info!(
            overlay_id = id.0,
            tag = %tag,
            patched_experts = blobs.len(),
            vram_bytes,
            "mounted surgical MoE expert overlay"
        );
        Ok(id)
    }

    /// Upload pre-quantized Inkling 2 expert blobs directly into CUDA VRAM on `stream`,
    /// synchronizing `stream` before publishing the overlay so no kernel can observe
    /// in-flight H2D transfers.
    pub fn mount_prequantized_overlay_gpu(
        &self,
        tag: impl Into<String>,
        blobs: Vec<ExpertPatch>,
        stream: &CudaStream,
    ) -> Result<OverlayId> {
        for p in &blobs {
            p.validate(true)?;
        }
        self.mount_prequantized_overlay_gpu_inner(tag, blobs, stream)
    }

    /// Internal GPU mount helper that validates non-empty blobs, uploads each via `DeviceBuf`
    /// H2D copy, and guarantees `stream.sync()` runs before dropping host/device buffers on error
    /// and before publishing on success.
    fn mount_prequantized_overlay_gpu_inner(
        &self,
        tag: impl Into<String>,
        blobs: Vec<ExpertPatch>,
        stream: &CudaStream,
    ) -> Result<OverlayId> {
        // Keep `blobs` alive in this outer frame until `mount_prequantized_overlay_with_stream`
        // (and its `StreamSyncOnDrop` guard) has completed.
        self.mount_prequantized_overlay_with_stream(tag.into(), &blobs, Some(stream), |patch| {
            let mut dev = DeviceBuf::alloc(patch.data.len())?;
            dev.copy_from_host_async(&patch.data, stream)?;
            Ok(UploadedExpert::from_device_buf(dev))
        })
    }

    /// Quantize (if FP32) and mount a [`DeltaBundle`] using a custom upload function.
    pub fn mount_bundle<F>(&self, bundle: DeltaBundle, upload_fn: F) -> Result<OverlayId>
    where
        F: FnMut(&ExpertPatch) -> Result<UploadedExpert>,
    {
        let tag = bundle.tag.clone();
        let patches = bundle.into_prequantized_patches()?;
        self.mount_prequantized_overlay(tag, patches, upload_fn)
    }

    /// Quantize (if FP32), upload to CUDA VRAM on `stream`, synchronize, and mount a [`DeltaBundle`].
    pub fn mount_bundle_gpu(&self, bundle: DeltaBundle, stream: &CudaStream) -> Result<OverlayId> {
        let tag = bundle.tag.clone();
        let patches = bundle.into_prequantized_patches()?;
        self.mount_prequantized_overlay_gpu(tag, patches, stream)
    }

    /// Resolve either the active default overlay (`header_tag = None` / `Some("")`) or a
    /// specific A/B shadow overlay (`header_tag = Some("rsi-v8-math")` or `Some("base")`).
    ///
    /// Returns an `Arc<OverlayHandle>` whose lifetime pins the overlay's VRAM allocations
    /// for the full duration of the request/decode slot.
    pub fn resolve_overlay(&self, header_tag: Option<&str>) -> Result<Arc<OverlayHandle>> {
        self.snapshot().resolve(header_tag)
    }

    /// Infallible hot-path resolution of the current active default overlay.
    #[inline]
    pub fn resolve_default(&self) -> Arc<OverlayHandle> {
        self.snapshot().default_handle()
    }

    /// Look up an overlay handle by its [`OverlayId`].
    pub fn resolve_by_id(&self, id: OverlayId) -> Option<Arc<OverlayHandle>> {
        self.snapshot().get_by_id(id)
    }

    /// Atomically promote a mounted overlay (or `OverlayId(0)` = base) to become the active default.
    pub fn promote(&self, id: OverlayId) -> Result<()> {
        let _guard = self.write_mu.lock();
        let mut w = self.table.write();
        ensure!(
            w.get_by_id(id).is_some(),
            "cannot promote unknown overlay id {}",
            id.0
        );
        let mut next_table = (**w).clone();
        next_table.active_default = id;
        *w = Arc::new(next_table);
        info!(
            overlay_id = id.0,
            "promoted expert overlay as active default"
        );
        Ok(())
    }

    /// Atomically roll the active default back to the immutable base model (`OverlayId(0)`).
    pub fn rollback_to_base(&self) {
        let _guard = self.write_mu.lock();
        let mut w = self.table.write();
        if w.active_default != BASE_OVERLAY_ID {
            let prev = w.active_default;
            let mut next_table = (**w).clone();
            next_table.active_default = BASE_OVERLAY_ID;
            *w = Arc::new(next_table);
            info!(
                previous_overlay_id = prev.0,
                "rolled back active default to base model"
            );
        }
    }

    /// Pin an overlay so `unload` refuses to remove it while `holder` (e.g. an
    /// in-flight Modesty durable job) relies on `X-Barbatos-Overlay` routing to it.
    pub fn pin_overlay(&self, id: OverlayId, holder: &str) -> Result<()> {
        ensure!(
            id != BASE_OVERLAY_ID,
            "cannot pin immutable base overlay (OverlayId(0))"
        );
        let holder = holder.trim();
        ensure!(!holder.is_empty(), "pin holder id must not be empty");
        let _guard = self.write_mu.lock();
        let snap = self.snapshot();
        ensure!(
            snap.get_by_id(id).is_some(),
            "cannot pin unknown overlay id {}",
            id.0
        );
        self.pins
            .lock()
            .entry(id)
            .or_default()
            .insert(holder.to_string());
        Ok(())
    }

    /// Release a previously registered pin held by `holder` on `id`.
    pub fn unpin_overlay(&self, id: OverlayId, holder: &str) -> bool {
        let _guard = self.write_mu.lock();
        let mut pins = self.pins.lock();
        if let Some(set) = pins.get_mut(&id) {
            let removed = set.remove(holder.trim());
            if set.is_empty() {
                pins.remove(&id);
            }
            removed
        } else {
            false
        }
    }

    /// Unload a mounted overlay from the registry.
    ///
    /// - Refuses to unload `OverlayId(0)` (immutable base model).
    /// - Refuses to unload an overlay currently pinned via [`Self::pin_overlay`].
    /// - If `id` is currently the active default, atomically rolls the active default back
    ///   to `OverlayId(0)` before removing `id`.
    /// - Any in-flight decode slots holding an `Arc<OverlayHandle>` continue executing safely;
    ///   VRAM is reclaimed automatically when the final `Arc<OverlayHandle>` drops.
    pub fn unload(&self, id: OverlayId) -> Result<()> {
        ensure!(
            id != BASE_OVERLAY_ID,
            "cannot unload immutable base overlay (OverlayId(0))"
        );
        let _guard = self.write_mu.lock();
        if let Some(holders) = self.pins.lock().get(&id) {
            if !holders.is_empty() {
                let mut sorted: Vec<&str> = holders.iter().map(String::as_str).collect();
                sorted.sort();
                bail!("cannot unload overlay {}: pinned by {:?}", id.0, sorted);
            }
        }
        let mut w = self.table.write();
        let pos = w
            .overlays
            .iter()
            .position(|h| h.id == id)
            .ok_or_else(|| anyhow::anyhow!("cannot unload unknown overlay id {}", id.0))?;

        let mut next_table = (**w).clone();
        let removed = next_table.overlays.remove(pos);
        if next_table.active_default == id {
            warn!(
                overlay_id = id.0,
                tag = %removed.tag,
                "unloading currently active default overlay; rolling back default to base"
            );
            next_table.active_default = BASE_OVERLAY_ID;
        }
        *w = Arc::new(next_table);
        drop(w); // release write lock before potentially dropping VRAM backing

        let external_refs = Arc::strong_count(&removed).saturating_sub(1);
        info!(
            overlay_id = id.0,
            tag = %removed.tag,
            in_flight_refs = external_refs,
            "unloaded expert overlay from registry"
        );
        drop(removed);
        Ok(())
    }

    /// List `OverlayId(0)` (base) plus all currently mounted overlays.
    pub fn list_overlays(&self) -> Vec<OverlayInfo> {
        let snap = self.snapshot();
        let pins = self.pins.lock();
        let mut out = Vec::with_capacity(1 + snap.overlays.len());

        let pinned_for = |id: OverlayId| -> Vec<String> {
            let mut v: Vec<String> = pins
                .get(&id)
                .map(|s| s.iter().cloned().collect())
                .unwrap_or_default();
            v.sort();
            v
        };

        // Strong count minus 1 (for the table snapshot's own Arc). Note if another snapshot
        // exists concurrently, external_refs reflects all other live references.
        let base_refs = Arc::strong_count(&snap.base).saturating_sub(1);
        out.push(OverlayInfo {
            id: snap.base.id,
            tag: snap.base.tag.clone(),
            patched_experts: 0,
            active_default: snap.active_default == BASE_OVERLAY_ID,
            vram_bytes: 0,
            active_refs: base_refs,
            pinned_by: pinned_for(BASE_OVERLAY_ID),
        });

        for h in &snap.overlays {
            out.push(OverlayInfo {
                id: h.id,
                tag: h.tag.clone(),
                patched_experts: h.patched_experts.len(),
                active_default: snap.active_default == h.id,
                vram_bytes: h.vram_bytes,
                active_refs: Arc::strong_count(h).saturating_sub(1),
                pinned_by: pinned_for(h.id),
            });
        }
        out
    }

    /// Return the exact `[24][128]` `u64` GPU pointer table bytes (`24,576` bytes, little-endian)
    /// for `id`, ready to H2D copy into GPU `slot_expert_ptrs`.
    pub fn device_ptr_table_bytes(&self, id: OverlayId) -> Result<Vec<u8>> {
        let handle = self
            .resolve_by_id(id)
            .ok_or_else(|| anyhow::anyhow!("unknown overlay id {}", id.0))?;
        Ok(handle.device_ptr_table_bytes())
    }
}

/// Verify that a loaded [`ModelPack`] matches the Inkling 2 MoE expert geometry and
/// per-layer blob byte sizes (`4,478,992` NVFP4 for layers 0..=19, `8,460,288` Q8_0 for
/// layers 20..=23) required by [`ExpertOverlayRegistry`].
pub fn verify_model_pack_compatibility(pack: &dyn ModelPack) -> Result<()> {
    let g = pack.geometry();
    ensure!(
        g.n_layers == NUM_LAYERS,
        "expected {NUM_LAYERS} physical layers, got {}",
        g.n_layers
    );
    ensure!(
        g.n_expert == EXPERTS_PER_LAYER,
        "expected {EXPERTS_PER_LAYER} experts/layer, got {}",
        g.n_expert
    );
    ensure!(
        g.n_embd == N_EMBD && g.n_ff_exp == N_FF_EXP,
        "expected expert dims (n_embd={N_EMBD}, n_ff_exp={N_FF_EXP}), got ({}, {})",
        g.n_embd,
        g.n_ff_exp
    );
    for layer in 0..NUM_LAYERS {
        let spec = pack
            .expert_layer(layer)
            .ok_or_else(|| anyhow::anyhow!("missing expert_layer metadata for layer {layer}"))?;
        let expected_bytes = if layer < NVFP4_LAYER_END {
            NVFP4_EXPERT_BLOB_BYTES as u64
        } else {
            Q8_0_EXPERT_BLOB_BYTES as u64
        };
        ensure!(
            spec.blob_bytes == expected_bytes,
            "layer {layer} blob_bytes {} != expected {expected_bytes}",
            spec.blob_bytes
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bundle::ExpertFormat;
    use crate::quant::{NVFP4_EXPERT_BLOB_BYTES, Q8_0_EXPERT_BLOB_BYTES};
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize};
    use std::thread;

    fn make_base_ptrs() -> [[u64; EXPERTS_PER_LAYER]; NUM_LAYERS] {
        let mut table = [[0u64; EXPERTS_PER_LAYER]; NUM_LAYERS];
        for (l, row) in table.iter_mut().enumerate() {
            for (e, cell) in row.iter_mut().enumerate() {
                // Distinct deterministic non-zero base addresses.
                *cell = 0x1000_0000_0000 + ((l as u64) << 24) + ((e as u64) << 12);
            }
        }
        table
    }

    struct DropFlag(Arc<AtomicBool>);
    impl Drop for DropFlag {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    #[test]
    fn mount_promote_shadow_rollback_unload_and_vram_refcount_safety() {
        let base = make_base_ptrs();
        let reg = ExpertOverlayRegistry::new(base);

        // Initially default is base.
        let h0 = reg.resolve_overlay(None).unwrap();
        assert_eq!(h0.id(), BASE_OVERLAY_ID);
        assert_eq!(h0.tag(), "base");
        assert_eq!(h0.expert_ptr(4, 73), base[4][73]);

        let dropped = Arc::new(AtomicBool::new(false));
        let drop_flag = Arc::clone(&dropped);
        let patch_addr = 0xDEAD_BEEF_0000u64;

        let patches = vec![ExpertPatch::new(
            4,
            73,
            ExpertFormat::Nvfp4,
            vec![1, 2, 3, 4],
        )];
        let id = reg
            .mount_prequantized_overlay("shadow-v8", patches, move |p| {
                Ok(UploadedExpert::from_mock(
                    patch_addr,
                    p.data.len(),
                    DropFlag(Arc::clone(&drop_flag)),
                ))
            })
            .expect("mount shadow");

        // Before promote: default is still base, but header tag resolves shadow.
        assert_eq!(reg.resolve_overlay(None).unwrap().id(), BASE_OVERLAY_ID);
        let shadow = reg.resolve_overlay(Some("shadow-v8")).unwrap();
        assert_eq!(shadow.id(), id);
        assert_eq!(shadow.expert_ptr(4, 73), patch_addr);
        assert_eq!(shadow.expert_ptr(4, 74), base[4][74]);
        assert_eq!(shadow.expert_ptr(0, 0), base[0][0]);

        // Verify device_ptr_table_bytes exact layout (24,576 bytes).
        let bytes = reg.device_ptr_table_bytes(id).unwrap();
        assert_eq!(bytes.len(), 24 * 128 * 8);
        let off = (4 * 128 + 73) * 8;
        let got_ptr = u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
        assert_eq!(got_ptr, patch_addr);
        let other_off = (4 * 128 + 74) * 8;
        let other_ptr = u64::from_le_bytes(bytes[other_off..other_off + 8].try_into().unwrap());
        assert_eq!(other_ptr, base[4][74]);

        // Promote shadow -> now default resolves shadow, while "base" still resolves base.
        reg.promote(id).unwrap();
        assert_eq!(reg.resolve_overlay(None).unwrap().id(), id);
        assert_eq!(
            reg.resolve_overlay(Some("base")).unwrap().id(),
            BASE_OVERLAY_ID
        );

        // Simulate an in-flight decode slot holding `shadow` across rollback + unload!
        reg.rollback_to_base();
        assert_eq!(reg.resolve_overlay(None).unwrap().id(), BASE_OVERLAY_ID);
        reg.unload(id).unwrap();

        // New requests can no longer resolve the unloaded tag.
        assert!(reg.resolve_overlay(Some("shadow-v8")).is_err());
        // CRITICAL: VRAM backing must NOT have been freed while `shadow` is still held!
        assert!(
            !dropped.load(Ordering::SeqCst),
            "backing VRAM was freed while an in-flight OverlayHandle still existed!"
        );

        // Once the last in-flight handle drops, VRAM is immediately reclaimed.
        drop(shadow);
        assert!(
            dropped.load(Ordering::SeqCst),
            "backing VRAM was not freed after final OverlayHandle dropped"
        );
    }

    #[test]
    fn max_16_active_overlays_enforced_and_reusable_after_unload() {
        let reg = ExpertOverlayRegistry::new(make_base_ptrs());
        let mut ids = Vec::new();
        for i in 0..MAX_ACTIVE_OVERLAYS {
            let p = vec![ExpertPatch::new(
                0,
                i as u16,
                ExpertFormat::Nvfp4,
                vec![i as u8; 16],
            )];
            let id = reg
                .mount_prequantized_overlay(format!("ov-{i}"), p, |patch| {
                    Ok(UploadedExpert::from_mock(
                        0x5000_0000 + (i as u64) * 0x1000,
                        patch.data.len(),
                        (),
                    ))
                })
                .unwrap();
            ids.push(id);
        }
        assert_eq!(reg.list_overlays().len(), 1 + MAX_ACTIVE_OVERLAYS);

        // 17th overlay must fail.
        let overflow = reg.mount_prequantized_overlay(
            "ov-overflow",
            vec![ExpertPatch::new(0, 100, ExpertFormat::Nvfp4, vec![1; 16])],
            |patch| Ok(UploadedExpert::from_mock(0x9000_0000, patch.data.len(), ())),
        );
        assert!(overflow.is_err());

        // Cannot unload base.
        assert!(reg.unload(BASE_OVERLAY_ID).is_err());

        // Unloading one frees a slot for a new mount.
        reg.unload(ids[0]).unwrap();
        let replacement = reg
            .mount_prequantized_overlay(
                "ov-replacement",
                vec![ExpertPatch::new(1, 5, ExpertFormat::Nvfp4, vec![9; 16])],
                |patch| Ok(UploadedExpert::from_mock(0x9100_0000, patch.data.len(), ())),
            )
            .unwrap();
        assert!(reg.resolve_by_id(replacement).is_some());
    }

    #[test]
    fn concurrent_readers_with_live_promote_rollback_unload_stress() {
        let base = make_base_ptrs();
        let reg = Arc::new(ExpertOverlayRegistry::new(base));
        let stop = Arc::new(AtomicBool::new(false));
        let reads_done = Arc::new(AtomicUsize::new(0));
        let next_addr = Arc::new(AtomicU64::new(0x8000_0000_0000));

        // Track live allocation counters to guarantee zero premature frees or leaks.
        let live_allocs = Arc::new(AtomicUsize::new(0));
        struct LiveGuard(Arc<AtomicUsize>);
        impl Drop for LiveGuard {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::SeqCst);
            }
        }

        // Spawn 8 concurrent reader threads simulating decode slots grabbing handles.
        let mut readers = Vec::new();
        for tid in 0..8usize {
            let reg_r = Arc::clone(&reg);
            let stop_r = Arc::clone(&stop);
            let reads_r = Arc::clone(&reads_done);
            readers.push(thread::spawn(move || {
                let mut local = 0usize;
                while !stop_r.load(Ordering::Relaxed) {
                    let h = reg_r.resolve_default();
                    let ptr = h.expert_ptr(2, 10);
                    // Must either be base pointer or a valid patched pointer >= 0x8000_0000_0000.
                    assert!(
                        ptr == base[2][10] || ptr >= 0x8000_0000_0000,
                        "thread {tid} observed corrupt pointer 0x{ptr:x}"
                    );
                    // Unpatched expert must always match base.
                    assert_eq!(h.expert_ptr(19, 127), base[19][127]);
                    // Also test A/B header tag lookup (may succeed or return Err if concurrently unloaded).
                    let _ = reg_r.resolve_overlay(Some("base")).unwrap();
                    let _ = reg_r.resolve_overlay(Some("stress-ov"));
                    local += 1;
                }
                reads_r.fetch_add(local, Ordering::Relaxed);
            }));
        }

        // Writer thread performs 80 live mount -> promote -> rollback -> unload cycles.
        for iter in 0..80usize {
            let tag = format!("stress-ov-{}", iter % 4);
            let addr = next_addr.fetch_add(0x1000, Ordering::Relaxed);
            let live_c = Arc::clone(&live_allocs);
            let id = reg
                .mount_prequantized_overlay(
                    tag,
                    vec![ExpertPatch::new(2, 10, ExpertFormat::Nvfp4, vec![0xAA; 32])],
                    move |patch| {
                        live_c.fetch_add(1, Ordering::SeqCst);
                        Ok(UploadedExpert::from_mock(
                            addr,
                            patch.data.len(),
                            LiveGuard(Arc::clone(&live_c)),
                        ))
                    },
                )
                .unwrap();

            reg.promote(id).unwrap();
            if iter % 2 == 0 {
                reg.rollback_to_base();
            }
            // Note: on odd iterations we unload WHILE promoted, exercising atomic auto-rollback.
            reg.unload(id).unwrap();
            // Give reader threads time to observe the live overlay.
            std::thread::sleep(std::time::Duration::from_millis(2));
        }

        stop.store(true, Ordering::SeqCst);
        for t in readers {
            t.join().unwrap();
        }

        assert!(reads_done.load(Ordering::Relaxed) > 100);
        assert_eq!(reg.resolve_default().id(), BASE_OVERLAY_ID);
        assert_eq!(
            live_allocs.load(Ordering::SeqCst),
            0,
            "all overlay allocations must be reclaimed once unloaded and readers finish"
        );
    }

    #[test]
    fn real_gpu_device_buf_upload_and_pointer_table_on_device_0() {
        let count = barbatos_cuda_sys::device_count().unwrap_or(0);
        if count == 0 {
            return;
        }
        let _gpu = barbatos_cuda_sys::init_device(0).expect("init CUDA device 0");
        let stream = CudaStream::new().expect("create CUDA stream");

        let reg = ExpertOverlayRegistry::new(make_base_ptrs());

        // Real Inkling 2 sized blobs: 1 NVFP4 (layer 5, expert 17) + 1 Q8_0 (layer 22, expert 3).
        let nv_bytes: Vec<u8> = (0..NVFP4_EXPERT_BLOB_BYTES)
            .map(|i| ((i * 7 + 3) & 0xFF) as u8)
            .collect();
        let q8_bytes: Vec<u8> = (0..Q8_0_EXPERT_BLOB_BYTES)
            .map(|i| ((i * 13 + 9) & 0xFF) as u8)
            .collect();

        let patches = vec![
            ExpertPatch::new(5, 17, ExpertFormat::Nvfp4, nv_bytes.clone()),
            ExpertPatch::new(22, 3, ExpertFormat::Q8_0, q8_bytes.clone()),
        ];

        let id = reg
            .mount_prequantized_overlay_gpu("gpu-smoke-v1", patches, &stream)
            .expect("mount GPU overlay");

        let handle = reg.resolve_overlay(Some("gpu-smoke-v1")).unwrap();
        assert_eq!(
            handle.vram_bytes(),
            NVFP4_EXPERT_BLOB_BYTES + Q8_0_EXPERT_BLOB_BYTES
        );

        let nv_dev_addr = handle.expert_ptr(5, 17);
        let q8_dev_addr = handle.expert_ptr(22, 3);
        assert_ne!(nv_dev_addr, 0);
        assert_ne!(q8_dev_addr, 0);
        assert_ne!(nv_dev_addr, reg.base_ptrs()[5][17]);
        assert_ne!(q8_dev_addr, reg.base_ptrs()[22][3]);

        // Verify the uploaded GPU bytes match byte-for-byte via cudaMemcpy D2H.
        let mut nv_readback = vec![0u8; NVFP4_EXPERT_BLOB_BYTES];
        barbatos_cuda_sys::check(unsafe {
            barbatos_cuda_sys::ffi::barbatos_cuda_memcpy_d2h_async(
                nv_readback.as_mut_ptr() as *mut std::ffi::c_void,
                nv_dev_addr as *const std::ffi::c_void,
                nv_readback.len(),
                stream.raw(),
            )
        })
        .expect("D2H readback NVFP4");

        let mut q8_readback = vec![0u8; Q8_0_EXPERT_BLOB_BYTES];
        barbatos_cuda_sys::check(unsafe {
            barbatos_cuda_sys::ffi::barbatos_cuda_memcpy_d2h_async(
                q8_readback.as_mut_ptr() as *mut std::ffi::c_void,
                q8_dev_addr as *const std::ffi::c_void,
                q8_readback.len(),
                stream.raw(),
            )
        })
        .expect("D2H readback Q8_0");

        // Also upload the [24][128] pointer table itself to a DeviceBuf and verify round-trip.
        let ptr_table_bytes = reg.device_ptr_table_bytes(id).unwrap();
        assert_eq!(ptr_table_bytes.len(), EXPERT_PTR_TABLE_BYTES);
        let mut slot_expert_ptrs = DeviceBuf::alloc(EXPERT_PTR_TABLE_BYTES).unwrap();
        slot_expert_ptrs
            .copy_from_host_async(&ptr_table_bytes, &stream)
            .unwrap();
        let mut table_readback = vec![0u8; EXPERT_PTR_TABLE_BYTES];
        slot_expert_ptrs
            .copy_to_host_async(&mut table_readback, &stream)
            .unwrap();
        stream.sync().unwrap();

        assert_eq!(nv_readback, nv_bytes);
        assert_eq!(q8_readback, q8_bytes);
        assert_eq!(table_readback, ptr_table_bytes);

        // Promote, rollback, unload, and drop handle cleanly (releasing GPU DeviceBufs).
        reg.promote(id).unwrap();
        assert_eq!(reg.resolve_default().id(), id);
        reg.rollback_to_base();
        reg.unload(id).unwrap();
        drop(handle);
    }

    #[test]
    fn overlay_pin_blocks_unload_until_unpinned() {
        let reg = ExpertOverlayRegistry::new(make_base_ptrs());
        let p = vec![ExpertPatch::new(0, 1, ExpertFormat::Nvfp4, vec![7u8; 16])];
        let id = reg
            .mount_prequantized_overlay("rsi-job-pin", p, |patch| {
                Ok(UploadedExpert::from_mock(0xdead_0000, patch.data.len(), ()))
            })
            .unwrap();
        reg.pin_overlay(id, "job:abc-123").unwrap();
        let listed = reg.list_overlays();
        let info = listed.iter().find(|o| o.id == id).unwrap();
        assert_eq!(info.pinned_by, vec!["job:abc-123".to_string()]);
        // Unload must be refused while pinned.
        let err = reg.unload(id).unwrap_err();
        assert!(err.to_string().contains("pinned"), "{err}");
        // Unpinning allows unload.
        assert!(reg.unpin_overlay(id, "job:abc-123"));
        reg.unload(id).unwrap();
    }

    #[test]
    fn registry_guards_empty_blobs_base_pin_oob_ptr_and_id_wraparound() {
        let reg = ExpertOverlayRegistry::new(make_base_ptrs());

        // Empty blobs rejected.
        assert!(reg
            .mount_prequantized_overlay("empty", vec![], |_| unreachable!())
            .is_err());

        // Pinning BASE_OVERLAY_ID(0) rejected.
        assert!(reg.pin_overlay(BASE_OVERLAY_ID, "job:1").is_err());

        // OOB expert_ptr returns 0 safely without panicking.
        let base = reg.resolve_default();
        assert_eq!(base.try_expert_ptr(999, 0), None);
        assert_eq!(base.expert_ptr(999, 0), 0);
        assert_eq!(base.expert_ptr(0, 999), 0);

        // next_id wraparound skips 0 (BASE_OVERLAY_ID) and avoids colliding with active IDs.
        let first_id = reg
            .mount_prequantized_overlay(
                "ov-1",
                vec![ExpertPatch::new(0, 0, ExpertFormat::Nvfp4, vec![1; 16])],
                |p| Ok(UploadedExpert::from_mock(0xabc0_0000, p.data.len(), ())),
            )
            .unwrap();
        assert_eq!(first_id, OverlayId(1));

        reg.next_id.store(u32::MAX, Ordering::Relaxed);
        let wrap1 = reg
            .mount_prequantized_overlay(
                "ov-max",
                vec![ExpertPatch::new(0, 1, ExpertFormat::Nvfp4, vec![1; 16])],
                |p| Ok(UploadedExpert::from_mock(0xabc1_0000, p.data.len(), ())),
            )
            .unwrap();
        assert_eq!(wrap1, OverlayId(u32::MAX));

        // Next fetch_add wraps to 0 (skipped!) then 1 (occupied by ov-1, skipped!) -> yields 2!
        let wrap2 = reg
            .mount_prequantized_overlay(
                "ov-after-wrap",
                vec![ExpertPatch::new(0, 2, ExpertFormat::Nvfp4, vec![1; 16])],
                |p| Ok(UploadedExpert::from_mock(0xabc2_0000, p.data.len(), ())),
            )
            .unwrap();
        assert_eq!(wrap2, OverlayId(2));
    }
}
