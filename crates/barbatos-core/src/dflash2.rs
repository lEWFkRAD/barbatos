//! Real 5-Layer GPU DFlash2 Block-8 Speculative Drafter (SM 12.0 Blackwell).
//!
//! Architecture:
//! - Captures 4 target hidden-state taps (visits 5, 23, 41 inputs + final normed state at visit 48)
//! - Projects `[4 * 2304] -> 2304` via `dflash2.fc` and commits per-layer NeoX-RoPE FP16 KV rings
//! - Runs a 5-layer non-causal sliding-window block-8 diffusion drafter (anchor + 7 masked slots)
//!   with 2-tap group-16 dynamic causal convolutions, 16-byte-aligned SoA `Q8_0` 8-row weight-reuse
//!   GEMMs, fused SwiGLU, and register-only FlashAttention -> Q8_1
//! - Scores the 7 draft rows against a 32,768-token BF16 shortlist head (or full vocab fallback),
//!   extracts Top-16 + calibrated tail LSE, and runs the exact rank-256 bilinear candidate selector
//! - Captures the ENTIRE 5-layer forward + attention + head + selector into ONE CUDA Graph!

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{anyhow, ensure, Context, Result};
use barbatos_cuda_sys::{
    check, ffi, CudaGraphExec, CudaStream, DeviceBuf, PinnedBuf, StreamCaptureGuard,
};
use barbatos_loader::{Dflash2Geometry, ModelPack};

use crate::executor::MAX_EXEC_ROWS;
use crate::weights::Inkling2Weights;

pub const DF2_WIDTH: usize = 2304;
pub const DF2_BLOCK: usize = 8;
pub const DF2_MAX_BATCH: usize = 4;
pub const DF2_MAX_DRAFTS: usize = 7;
pub const DF2_HEADS: usize = 32;
pub const DF2_KV_HEADS: usize = 8;
pub const DF2_HEAD_DIM: usize = 128;
pub const DF2_DYN: usize = 576;
pub const DF2_RANK: usize = 256;
pub const DF2_TOPK: usize = 16;
pub const DF2_TOP_CHUNK: usize = 4096;
pub const DF2_RING_CAP: usize = 4096; // Power-of-2 > window(2048) + block(8) for 1-cycle bitmask indexing!

pub struct Dflash2LayerWeights {
    pub wq: DeviceBuf,        // SoA Q8_0 [4096, 2304]
    pub wk: DeviceBuf,        // SoA Q8_0 [1024, 2304]
    pub wv: DeviceBuf,        // SoA Q8_0 [1024, 2304]
    pub wo: DeviceBuf,        // SoA Q8_0 [2304, 4096]
    pub gate: DeviceBuf,      // SoA Q8_0 [n_ff, 2304]
    pub up: DeviceBuf,        // SoA Q8_0 [n_ff, 2304]
    pub down: DeviceBuf,      // SoA Q8_0 [2304, n_ff]
    pub conv_a: DeviceBuf,    // SoA Q8_0 [576, 2304]
    pub conv_f: DeviceBuf,    // SoA Q8_0 [576, 2304]
    pub base_a: DeviceBuf,    // F32 [4 * 2304]
    pub base_f: DeviceBuf,    // F32 [4 * 2304]
    pub attn_norm: DeviceBuf, // F32 [2304]
    pub post_norm: DeviceBuf, // F32 [2304]
    pub q_norm: DeviceBuf,    // F32 [128]
    pub k_norm: DeviceBuf,    // F32 [128]
}

pub struct Dflash2Weights {
    pub geo: Dflash2Geometry,
    pub n_vocab: usize,
    pub target_eps: f32,
    pub total_vram_bytes: u64,
    pub load_elapsed_ms: u64,

    pub fc: DeviceBuf,              // SoA Q8_0 [2304, 9216]
    pub hidden_norm: DeviceBuf,     // F32 [2304]
    pub norm: DeviceBuf,            // F32 [2304]
    pub mask_vec: DeviceBuf,        // F32 [2304] precomputed normed mask embedding
    pub selector_hidden: DeviceBuf, // BF16 [256, 2304]
    pub selector_pred: DeviceBuf,   // BF16 [unpadded_vocab, 256]
    pub selector_succ: DeviceBuf,   // BF16 [unpadded_vocab, 256]
    pub layers: Vec<Dflash2LayerWeights>,

    /// Optional gathered shortlist SoA Q8_0 LM head `[shortlist_len, 2304]` (~79 MiB, 2x faster than BF16!)
    pub shortlist_head_q8_soa: Option<DeviceBuf>,
    pub shortlist_ids_dev: Option<DeviceBuf>,
    pub head_cols: usize,
}

fn upload_raw(
    pack: &dyn ModelPack,
    name: &str,
    staging: &mut PinnedBuf,
    stream: &CudaStream,
    total_vram: &mut u64,
) -> Result<DeviceBuf> {
    let spec = pack
        .tensor_meta(name)
        .ok_or_else(|| anyhow!("missing dflash2 tensor '{name}'"))?;
    let bytes = spec.bytes as usize;
    let mut dev =
        DeviceBuf::alloc(bytes).with_context(|| format!("alloc VRAM for {name} ({bytes} B)"))?;
    *total_vram += bytes as u64;
    if bytes <= staging.bytes() {
        pack.read_tensor_into(name, &mut staging.as_mut_slice()[..bytes])?;
        dev.copy_from_host_async(&staging.as_slice()[..bytes], stream)?;
        stream.sync()?;
    } else {
        let mut host = vec![0u8; bytes];
        pack.read_tensor_into(name, &mut host)?;
        let chunk = staging.bytes();
        let mut off = 0usize;
        while off < bytes {
            let take = (bytes - off).min(chunk);
            staging.as_mut_slice()[..take].copy_from_slice(&host[off..off + take]);
            dev.copy_range_h2d_async(off, &staging.as_slice()[..take], stream)?;
            stream.sync()?;
            off += take;
        }
    }
    Ok(dev)
}

fn upload_q8_soa(
    pack: &dyn ModelPack,
    name: &str,
    staging: &mut PinnedBuf,
    stream: &CudaStream,
    total_vram: &mut u64,
) -> Result<DeviceBuf> {
    let spec = pack
        .tensor_meta(name)
        .ok_or_else(|| anyhow!("missing dflash2 Q8_0 tensor '{name}'"))?;
    let bytes = spec.bytes as usize;
    ensure!(
        bytes.is_multiple_of(34),
        "dflash2 Q8_0 tensor '{name}' byte length {bytes} is not a multiple of 34"
    );
    let mut raw = vec![0u8; bytes];
    pack.read_tensor_into(name, &mut raw)?;
    let n_blocks = bytes / 34;
    let qs_total = n_blocks * 32;
    let mut soa = vec![0u8; bytes];
    let (qs_dst, ds_dst) = soa.split_at_mut(qs_total);
    for b in 0..n_blocks {
        let s = &raw[b * 34..(b + 1) * 34];
        ds_dst[b * 2] = s[0];
        ds_dst[b * 2 + 1] = s[1];
        qs_dst[b * 32..(b + 1) * 32].copy_from_slice(&s[2..34]);
    }

    let mut dev = DeviceBuf::alloc(bytes)
        .with_context(|| format!("alloc VRAM for SoA {name} ({bytes} B)"))?;
    *total_vram += bytes as u64;
    let chunk = staging.bytes();
    let mut off = 0usize;
    while off < bytes {
        let take = (bytes - off).min(chunk);
        staging.as_mut_slice()[..take].copy_from_slice(&soa[off..off + take]);
        dev.copy_range_h2d_async(off, &staging.as_slice()[..take], stream)?;
        stream.sync()?;
        off += take;
    }
    Ok(dev)
}

fn find_draft_vocab_path(pack_dir: Option<&Path>) -> Option<PathBuf> {
    for env_key in ["BARBATOS_DFLASH2_VOCAB", "BARBATOS_DRAFT_VOCAB"] {
        if let Ok(env_p) = std::env::var(env_key) {
            if env_p == "none" {
                return None;
            }
            let p = PathBuf::from(env_p);
            if p.exists() {
                return Some(p);
            }
        }
    }
    let mut candidates = Vec::new();
    if let Some(dir) = pack_dir {
        candidates.push(dir.join("inkling2-dflash2.txt"));
        candidates.push(dir.join("draft-vocab/inkling2-dflash2.txt"));
        candidates.push(dir.join("data/draft-vocab/inkling2-dflash2.txt"));
        if let Some(parent) = dir.parent() {
            candidates.push(parent.join("data/draft-vocab/inkling2-dflash2.txt"));
        }
    }
    candidates.push(PathBuf::from("data/draft-vocab/inkling2-dflash2.txt"));
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            candidates.push(exe_dir.join("data/draft-vocab/inkling2-dflash2.txt"));
            if let Some(root) = exe_dir.parent().and_then(|p| p.parent()) {
                candidates.push(root.join("data/draft-vocab/inkling2-dflash2.txt"));
            }
        }
    }
    candidates.into_iter().find(|p| p.exists())
}

fn parse_draft_vocab(path: &Path, n_vocab: usize) -> Result<Vec<i32>> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("reading draft vocab {}", path.display()))?;
    let mut ids = Vec::with_capacity(32768);
    let mut seen = vec![false; n_vocab];
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        for tok in line.split_whitespace() {
            let id: usize = tok
                .parse()
                .with_context(|| format!("invalid token id '{tok}' in {}", path.display()))?;
            if id < n_vocab && !seen[id] {
                seen[id] = true;
                ids.push(id as i32);
            }
        }
    }
    Ok(ids)
}

impl Dflash2Weights {
    /// Loads ALL 5-layer DFlash2 weights, repacks every Q8_0 matrix to 16-byte-aligned SoA,
    /// precomputes the normed mask vector, and builds the 32,768-token BF16 shortlist head.
    pub fn load_if_present(
        pack: &dyn ModelPack,
        target_weights: &Inkling2Weights,
        stream: &CudaStream,
    ) -> Result<Option<Self>> {
        Self::load_if_present_with_dir(pack, None, target_weights, stream)
    }

    /// Same as [`Dflash2Weights::load_if_present`], also searching relative to `pack_dir` for the
    /// optional draft shortlist vocabulary file.
    pub fn load_if_present_with_dir(
        pack: &dyn ModelPack,
        pack_dir: Option<&Path>,
        target_weights: &Inkling2Weights,
        stream: &CudaStream,
    ) -> Result<Option<Self>> {
        let Some(geo) = pack.dflash2_geometry().cloned() else {
            return Ok(None);
        };
        if pack.tensor_meta("dflash2.fc.weight").is_none()
            || pack.tensor_meta("dflash2.blk.0.attn_q.weight").is_none()
        {
            return Ok(None);
        }

        ensure!(
            target_weights.geo.n_embd == DF2_WIDTH,
            "DFlash2 requires target n_embd == {DF2_WIDTH}, got {}",
            target_weights.geo.n_embd
        );
        ensure!(
            DF2_RING_CAP.is_power_of_two() && geo.sliding_window + DF2_BLOCK < DF2_RING_CAP,
            "DFlash2 sliding_window ({}) + block ({DF2_BLOCK}) must be < DF2_RING_CAP ({DF2_RING_CAP})",
            geo.sliding_window
        );
        ensure!(
            geo.target_layers.len() >= 3,
            "DFlash2 requires at least 3 target_layers, got {}",
            geo.target_layers.len()
        );
        ensure!(
            (1..=8).contains(&geo.block_count),
            "DFlash2 block_count ({}) must be in 1..=8",
            geo.block_count
        );
        ensure!(
            geo.block_size == DF2_BLOCK,
            "DFlash2 requires block_size == {DF2_BLOCK}, got {}",
            geo.block_size
        );
        ensure!(
            geo.head_count == DF2_HEADS
                && geo.head_count_kv == DF2_KV_HEADS
                && geo.head_dim == DF2_HEAD_DIM,
            "DFlash2 head geometry mismatch: expected {DF2_HEADS}/{DF2_KV_HEADS}/{DF2_HEAD_DIM}, got {}/{}/{}",
            geo.head_count,
            geo.head_count_kv,
            geo.head_dim
        );
        ensure!(
            geo.feed_forward_length > 0 && geo.feed_forward_length % 32 == 0,
            "DFlash2 feed_forward_length ({}) must be a positive multiple of 32",
            geo.feed_forward_length
        );
        ensure!(
            (geo.mask_token_id as usize) < target_weights.geo.unpadded_vocab,
            "DFlash2 mask_token_id ({}) out of range for vocab ({})",
            geo.mask_token_id,
            target_weights.geo.unpadded_vocab
        );

        let t0 = Instant::now();
        let n_vocab = target_weights.geo.unpadded_vocab;
        let target_eps = target_weights.geo.rms_eps;
        let mut staging = PinnedBuf::alloc(64 * 1024 * 1024)?;
        let mut total_vram = 0u64;

        let fc = upload_q8_soa(
            pack,
            "dflash2.fc.weight",
            &mut staging,
            stream,
            &mut total_vram,
        )?;
        let hidden_norm = upload_raw(
            pack,
            "dflash2.hidden_norm.weight",
            &mut staging,
            stream,
            &mut total_vram,
        )?;
        let norm = upload_raw(
            pack,
            "dflash2.norm.weight",
            &mut staging,
            stream,
            &mut total_vram,
        )?;
        let selector_hidden = upload_raw(
            pack,
            "dflash2.selector.hidden.weight",
            &mut staging,
            stream,
            &mut total_vram,
        )?;
        let selector_pred = upload_raw(
            pack,
            "dflash2.selector.pred",
            &mut staging,
            stream,
            &mut total_vram,
        )?;
        let selector_succ = upload_raw(
            pack,
            "dflash2.selector.succ",
            &mut staging,
            stream,
            &mut total_vram,
        )?;

        let mut layers = Vec::with_capacity(geo.block_count);
        for l in 0..geo.block_count {
            let b = format!("dflash2.blk.{l}");
            layers.push(Dflash2LayerWeights {
                wq: upload_q8_soa(
                    pack,
                    &format!("{b}.attn_q.weight"),
                    &mut staging,
                    stream,
                    &mut total_vram,
                )?,
                wk: upload_q8_soa(
                    pack,
                    &format!("{b}.attn_k.weight"),
                    &mut staging,
                    stream,
                    &mut total_vram,
                )?,
                wv: upload_q8_soa(
                    pack,
                    &format!("{b}.attn_v.weight"),
                    &mut staging,
                    stream,
                    &mut total_vram,
                )?,
                wo: upload_q8_soa(
                    pack,
                    &format!("{b}.attn_output.weight"),
                    &mut staging,
                    stream,
                    &mut total_vram,
                )?,
                gate: upload_q8_soa(
                    pack,
                    &format!("{b}.ffn_gate.weight"),
                    &mut staging,
                    stream,
                    &mut total_vram,
                )?,
                up: upload_q8_soa(
                    pack,
                    &format!("{b}.ffn_up.weight"),
                    &mut staging,
                    stream,
                    &mut total_vram,
                )?,
                down: upload_q8_soa(
                    pack,
                    &format!("{b}.ffn_down.weight"),
                    &mut staging,
                    stream,
                    &mut total_vram,
                )?,
                conv_a: upload_q8_soa(
                    pack,
                    &format!("{b}.attn_conv.weight"),
                    &mut staging,
                    stream,
                    &mut total_vram,
                )?,
                conv_f: upload_q8_soa(
                    pack,
                    &format!("{b}.ffn_conv.weight"),
                    &mut staging,
                    stream,
                    &mut total_vram,
                )?,
                base_a: upload_raw(
                    pack,
                    &format!("{b}.attn_conv.base"),
                    &mut staging,
                    stream,
                    &mut total_vram,
                )?,
                base_f: upload_raw(
                    pack,
                    &format!("{b}.ffn_conv.base"),
                    &mut staging,
                    stream,
                    &mut total_vram,
                )?,
                attn_norm: upload_raw(
                    pack,
                    &format!("{b}.attn_norm.weight"),
                    &mut staging,
                    stream,
                    &mut total_vram,
                )?,
                post_norm: upload_raw(
                    pack,
                    &format!("{b}.post_attention_norm.weight"),
                    &mut staging,
                    stream,
                    &mut total_vram,
                )?,
                q_norm: upload_raw(
                    pack,
                    &format!("{b}.attn_q_norm.weight"),
                    &mut staging,
                    stream,
                    &mut total_vram,
                )?,
                k_norm: upload_raw(
                    pack,
                    &format!("{b}.attn_k_norm.weight"),
                    &mut staging,
                    stream,
                    &mut total_vram,
                )?,
            });
        }

        // Precompute normed mask embedding vector [2304]
        let mut mask_vec = DeviceBuf::alloc(DF2_WIDTH * 4)?;
        total_vram += (DF2_WIDTH * 4) as u64;
        check(unsafe {
            ffi::barbatos_dflash2_make_mask(
                target_weights.token_embd.as_ptr() as *const u16,
                geo.mask_token_id as i32,
                target_weights.token_embd_norm.as_ptr() as *const f32,
                target_eps,
                mask_vec.as_mut_ptr() as *mut f32,
                stream.raw(),
            )
        })?;

        // Build optional 32,768-token SoA Q8_0 shortlist head (~79 MiB, 11.7x smaller than full BF16 head!)
        let (shortlist_head_q8_soa, shortlist_ids_dev, head_cols) =
            if let Some(vp) = find_draft_vocab_path(pack_dir) {
                let ids = parse_draft_vocab(&vp, n_vocab)?;
                if ids.len() >= 1024 && ids.len() < n_vocab {
                    let n_short = ids.len();
                    let ids_bytes = n_short * 4;
                    let mut ids_dev = DeviceBuf::alloc(ids_bytes)?;
                    let raw_ids =
                        unsafe { std::slice::from_raw_parts(ids.as_ptr() as *const u8, ids_bytes) };
                    ids_dev.copy_from_host_async(raw_ids, stream)?;

                    let head_bytes = n_short * (DF2_WIDTH / 32) * 34;
                    let mut head_dev = DeviceBuf::alloc(head_bytes)?;
                    total_vram += (ids_bytes + head_bytes) as u64;
                    check(unsafe {
                        ffi::barbatos_dflash2_gather_q8_soa_rows(
                            target_weights.output_weight.as_ptr() as *const u16,
                            ids_dev.as_ptr() as *const i32,
                            head_dev.as_mut_ptr(),
                            n_short as i32,
                            DF2_WIDTH as i32,
                            stream.raw(),
                        )
                    })?;
                    (Some(head_dev), Some(ids_dev), n_short)
                } else {
                    (None, None, n_vocab)
                }
            } else {
                (None, None, n_vocab)
            };

        stream.sync()?;
        let load_elapsed_ms = t0.elapsed().as_millis() as u64;

        Ok(Some(Self {
            geo,
            n_vocab,
            target_eps,
            total_vram_bytes: total_vram,
            load_elapsed_ms,
            fc,
            hidden_norm,
            norm,
            mask_vec,
            selector_hidden,
            selector_pred,
            selector_succ,
            layers,
            shortlist_head_q8_soa,
            shortlist_ids_dev,
            head_cols,
        }))
    }
}

/// Per-session DFlash2 5-layer FP16 sliding-window KV ring buffer (~80 MiB).
pub struct Dflash2SlotState {
    pub cap: usize,
    pub k_ring: Vec<DeviceBuf>,
    pub v_ring: Vec<DeviceBuf>,
    pub lo: i64,
    pub hi: i64,
}

impl Dflash2SlotState {
    pub fn alloc(n_layers: usize, stream: &CudaStream) -> Result<Self> {
        let cap = DF2_RING_CAP;
        let ring_bytes = cap * DF2_KV_HEADS * DF2_HEAD_DIM * 2;
        let mut k_ring = Vec::with_capacity(n_layers);
        let mut v_ring = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            let mut k = DeviceBuf::alloc(ring_bytes)?;
            let mut v = DeviceBuf::alloc(ring_bytes)?;
            k.zero_async(stream)?;
            v.zero_async(stream)?;
            k_ring.push(k);
            v_ring.push(v);
        }
        stream.sync()?;
        Ok(Self {
            cap,
            k_ring,
            v_ring,
            lo: 0,
            hi: 0,
        })
    }

    pub fn identity_key(&self) -> u64 {
        self.k_ring.first().map(|b| b.device_addr()).unwrap_or(0)
    }

    pub fn reset(&mut self) {
        self.lo = 0;
        self.hi = 0;
    }

    pub fn note(&mut self, pos0: usize, rows: usize) {
        if rows == 0 {
            return;
        }
        let cap = self.cap as i64;
        let p0 = pos0 as i64;
        let end = p0 + rows as i64;
        let start = if rows as i64 > cap { end - cap } else { p0 };
        if p0 == 0 || start > self.hi || end < self.lo {
            self.lo = start;
        } else {
            self.lo = self.lo.min(start).max(end - cap);
        }
        self.hi = end;
    }

    pub fn truncate_hi(&mut self, new_hi: usize) {
        let nh = new_hi as i64;
        if nh < self.hi {
            self.hi = nh;
            if self.lo > self.hi {
                self.lo = self.hi;
            }
        }
    }

    pub fn can_draft(&self, pos: usize) -> bool {
        let p = pos as i64;
        let has_ctx = self.lo == 0 || (self.hi - self.lo) >= 64;
        has_ctx && p >= 1 && p - 1 < self.hi && p > self.lo
    }
}

/// Shared GPU scratch + CUDA-Graphed DFlash2 execution engine (per-slot KV rings!).
pub struct Dflash2Runtime {
    pub weights: Dflash2Weights,
    /// Per-micro-slot DFlash2 KV rings (lazy-allocated on demand so concurrency never clobbers rings!).
    slots: Vec<Option<Dflash2SlotState>>,

    // Target tap capture buffer: [4, MAX_EXEC_ROWS, 2304] FP32 (~1.1 MiB)
    pub tap_buf: DeviceBuf,

    // Context commit scratch
    tap_q8: DeviceBuf, // [MAX_EXEC_ROWS, 288] SmemQ8_1
    c_raw: DeviceBuf,  // [MAX_EXEC_ROWS, 2304] F32

    // Batched Block-8 draft scratch (supports up to DF2_MAX_BATCH = 4 concurrent slots in ONE graph!)
    x: DeviceBuf,        // [DF2_MAX_BATCH * 8, 2304] F32
    xn: DeviceBuf,       // [DF2_MAX_BATCH * 8, 2304] F32
    z: DeviceBuf,        // [DF2_MAX_BATCH * 8, 2304] F32
    dyn_buf: DeviceBuf,  // [DF2_MAX_BATCH * 8, 576] F32
    q: DeviceBuf,        // [DF2_MAX_BATCH * 8, 4096] F32
    q_rot: DeviceBuf,    // [DF2_MAX_BATCH * 8, 4096] F32
    kb: DeviceBuf,       // [MAX_EXEC_ROWS, 1024] F32
    vb: DeviceBuf,       // [MAX_EXEC_ROWS, 1024] F32
    mlp_h: DeviceBuf,    // [DF2_MAX_BATCH * 8, n_ff] F32
    act_q8: DeviceBuf,   // [MAX_EXEC_ROWS, max_q8_blocks] SmemQ8_1
    hd: DeviceBuf,       // [DF2_MAX_BATCH * 7, 2304] F32
    g: DeviceBuf,        // [DF2_MAX_BATCH * 7, 256] F32
    logits: DeviceBuf,   // [DF2_MAX_BATCH * 7, head_cols] F32
    top_scr: DeviceBuf,  // [DF2_MAX_BATCH * 7, chunks, 17] float2
    cand: DeviceBuf,     // [DF2_MAX_BATCH * 7, 32] i32
    tail_lse: DeviceBuf, // [DF2_MAX_BATCH * 7, 2] f32

    // Device/pinned control & output I/O
    meta_dev: DeviceBuf, // [DF2_MAX_BATCH * 3] i32: {anchor_id, pos0, lo} per slot
    ring_ptrs_dev: DeviceBuf, // [n_layers * 2 * DF2_MAX_BATCH] u64: per-layer K/V ring addresses
    ids_dev: DeviceBuf,  // [DF2_MAX_BATCH * 7] i32
    conf_dev: DeviceBuf, // [DF2_MAX_BATCH * 7] f32
    pinned_io: PinnedBuf,

    // Slot-agnostic full-block CUDA Graphs keyed ONLY by (batch, n_drafts) — zero recaptures across slot rotations!
    draft_graphs: HashMap<(usize, usize), CudaGraphExec>,
    pub graph_captures: u64,
    pub graph_replays: u64,
}

impl Dflash2Runtime {
    pub fn new(weights: Dflash2Weights, stream: &CudaStream) -> Result<Self> {
        let n_layers = weights.geo.block_count;
        let n_ff = weights.geo.feed_forward_length;
        let head_cols = weights.head_cols;
        let chunks = head_cols.div_ceil(DF2_TOP_CHUNK);
        let max_q8_blocks = (n_ff / 32).max(4096 / 32).max(DF2_WIDTH / 32);

        let slot0 = Dflash2SlotState::alloc(n_layers, stream)?;
        let slots = vec![Some(slot0)];
        let tap_buf = DeviceBuf::alloc(4 * MAX_EXEC_ROWS * DF2_WIDTH * 4)?;
        let tap_q8 = DeviceBuf::alloc(MAX_EXEC_ROWS * (4 * DF2_WIDTH / 32) * 48)?;
        let c_raw = DeviceBuf::alloc(MAX_EXEC_ROWS * DF2_WIDTH * 4)?;

        let max_blk_rows = DF2_MAX_BATCH * DF2_BLOCK;
        let max_draft_rows = DF2_MAX_BATCH * DF2_MAX_DRAFTS;
        let exec_rows = MAX_EXEC_ROWS.max(max_blk_rows);
        let x = DeviceBuf::alloc(max_blk_rows * DF2_WIDTH * 4)?;
        let xn = DeviceBuf::alloc(max_blk_rows * DF2_WIDTH * 4)?;
        let z = DeviceBuf::alloc(max_blk_rows * DF2_WIDTH * 4)?;
        let dyn_buf = DeviceBuf::alloc(max_blk_rows * DF2_DYN * 4)?;
        let q = DeviceBuf::alloc(max_blk_rows * (DF2_HEADS * DF2_HEAD_DIM) * 4)?;
        let q_rot = DeviceBuf::alloc(max_blk_rows * (DF2_HEADS * DF2_HEAD_DIM) * 4)?;
        let kb = DeviceBuf::alloc(exec_rows * (DF2_KV_HEADS * DF2_HEAD_DIM) * 4)?;
        let vb = DeviceBuf::alloc(exec_rows * (DF2_KV_HEADS * DF2_HEAD_DIM) * 4)?;
        let mlp_h = DeviceBuf::alloc(max_blk_rows * n_ff * 4)?;
        let act_q8 = DeviceBuf::alloc(exec_rows * max_q8_blocks * 48)?;
        let hd = DeviceBuf::alloc(max_draft_rows * DF2_WIDTH * 4)?;
        let g = DeviceBuf::alloc(max_draft_rows * DF2_RANK * 4)?;
        let logits = DeviceBuf::alloc(max_draft_rows * head_cols * 4)?;
        let top_scr = DeviceBuf::alloc(max_draft_rows * chunks * (DF2_TOPK + 1) * 8)?;
        let cand = DeviceBuf::alloc(max_draft_rows * 2 * DF2_TOPK * 4)?;
        let tail_lse = DeviceBuf::alloc(max_draft_rows * 2 * 4)?;

        let meta_dev = DeviceBuf::alloc(DF2_MAX_BATCH * 3 * 4)?;
        let ring_ptrs_dev = DeviceBuf::alloc(n_layers * 2 * DF2_MAX_BATCH * 8)?;
        let ids_dev = DeviceBuf::alloc(max_draft_rows * 4)?;
        let conf_dev = DeviceBuf::alloc(max_draft_rows * 4)?;
        let pinned_io = PinnedBuf::alloc(4096)?;

        Ok(Self {
            weights,
            slots,
            tap_buf,
            tap_q8,
            c_raw,
            x,
            xn,
            z,
            dyn_buf,
            q,
            q_rot,
            kb,
            vb,
            mlp_h,
            act_q8,
            hd,
            g,
            logits,
            top_scr,
            cand,
            tail_lse,
            meta_dev,
            ring_ptrs_dev,
            ids_dev,
            conf_dev,
            pinned_io,
            draft_graphs: HashMap::new(),
            graph_captures: 0,
            graph_replays: 0,
        })
    }

    pub fn target_layers(&self) -> &[usize] {
        &self.weights.geo.target_layers
    }

    fn ensure_slot(&mut self, slot_idx: usize, stream: &CudaStream) -> Result<()> {
        if self.slots.len() <= slot_idx {
            self.slots.resize_with(slot_idx + 1, || None);
        }
        if self.slots[slot_idx].is_none() {
            let n_layers = self.weights.geo.block_count;
            self.slots[slot_idx] = Some(Dflash2SlotState::alloc(n_layers, stream)?);
        }
        Ok(())
    }

    pub fn reset_slot(&mut self, slot_idx: usize) {
        if let Some(Some(s)) = self.slots.get_mut(slot_idx) {
            s.reset();
        }
    }

    pub fn truncate_hi(&mut self, slot_idx: usize, new_hi: usize) {
        if let Some(Some(s)) = self.slots.get_mut(slot_idx) {
            s.truncate_hi(new_hi);
        }
    }

    pub fn copy_slot(&mut self, src_idx: usize, dst_idx: usize, stream: &CudaStream) -> Result<()> {
        if src_idx == dst_idx {
            return Ok(());
        }
        let has_src = self.slots.get(src_idx).and_then(|s| s.as_ref()).is_some();
        if !has_src {
            self.reset_slot(dst_idx);
            return Ok(());
        }
        self.ensure_slot(dst_idx, stream)?;
        let (src, dst) = if src_idx < dst_idx {
            let (a, b) = self.slots.split_at_mut(dst_idx);
            (a[src_idx].as_ref().unwrap(), b[0].as_mut().unwrap())
        } else {
            let (a, b) = self.slots.split_at_mut(src_idx);
            (b[0].as_ref().unwrap(), a[dst_idx].as_mut().unwrap())
        };
        for (sk, dk) in src.k_ring.iter().zip(dst.k_ring.iter_mut()) {
            dk.copy_from_device_async(sk, stream)?;
        }
        for (sv, dv) in src.v_ring.iter().zip(dst.v_ring.iter_mut()) {
            dv.copy_from_device_async(sv, stream)?;
        }
        dst.lo = src.lo;
        dst.hi = src.hi;
        Ok(())
    }

    pub fn can_draft(&self, slot_idx: usize, pos: usize) -> bool {
        self.slots
            .get(slot_idx)
            .and_then(|s| s.as_ref())
            .map(|s| s.can_draft(pos))
            .unwrap_or(false)
    }

    /// Commits `rows` accepted target feature taps (at `row0..row0+rows` inside `self.tap_buf`,
    /// corresponding to sequence positions `pos_dev[row0..row0+rows]`, starting at `pos0`)
    /// into DFlash2's 5-layer FP16 KV rings for `slot_idx`!
    pub fn commit_taps(
        &mut self,
        slot_idx: usize,
        pos_dev: &DeviceBuf,
        row0: usize,
        rows: usize,
        pos0: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        ensure!(
            row0.checked_add(rows)
                .is_some_and(|end| end <= MAX_EXEC_ROWS),
            "DFlash2 commit_taps row range {row0}..{} exceeds MAX_EXEC_ROWS ({MAX_EXEC_ROWS})",
            row0.saturating_add(rows)
        );
        self.ensure_slot(slot_idx, stream)?;
        let st = stream.raw();
        let d = &self.weights.geo;

        // 1. Pack [4, MAX_EXEC_ROWS, 2304] taps for rows [row0..row0+rows] -> SmemQ8_1 [rows, 288]
        check(unsafe {
            ffi::barbatos_dflash2_pack_taps_q8_1(
                self.tap_buf.as_ptr() as *const f32,
                MAX_EXEC_ROWS as i32,
                row0 as i32,
                rows as i32,
                self.tap_q8.as_mut_ptr(),
                st,
            )
        })?;

        // 2. fc: [2304, 9216] SoA Q8_0 -> c_raw[rows, 2304]
        check(unsafe {
            ffi::barbatos_q8_0_soa_gemm_preq_f32(
                self.weights.fc.as_ptr(),
                self.tap_q8.as_ptr(),
                self.c_raw.as_mut_ptr() as *mut f32,
                rows as i32,
                DF2_WIDTH as i32,
                (4 * DF2_WIDTH) as i32,
                st,
            )
        })?;

        // 3. Fused hidden_norm + Q8_1 quantization -> act_q8[rows, 72]
        check(unsafe {
            ffi::barbatos_rmsnorm_multi_f32(
                self.c_raw.as_ptr() as *const f32,
                self.weights.hidden_norm.as_ptr() as *const f32,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
                self.act_q8.as_mut_ptr(),
                1,
                rows as i32,
                DF2_WIDTH as i32,
                d.rms_eps,
                st,
            )
        })?;

        // 4. Per-layer fused wk+wv + NeoX-RoPE FP16 ring commit
        let pos_ptr = unsafe { (pos_dev.as_ptr() as *const i32).add(row0) };
        for l in 0..d.block_count {
            let lw = &self.weights.layers[l];
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_q6_preq_f32(
                    lw.wk.as_ptr(),
                    self.kb.as_mut_ptr() as *mut f32,
                    (DF2_KV_HEADS * DF2_HEAD_DIM) as i32,
                    lw.wv.as_ptr(),
                    self.vb.as_mut_ptr() as *mut f32,
                    (DF2_KV_HEADS * DF2_HEAD_DIM) as i32,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    self.act_q8.as_ptr(),
                    rows as i32,
                    DF2_WIDTH as i32,
                    st,
                )
            })?;

            let slot = self.slots[slot_idx].as_mut().unwrap();
            check(unsafe {
                ffi::barbatos_dflash2_kv_commit(
                    self.kb.as_ptr() as *const f32,
                    self.vb.as_ptr() as *const f32,
                    lw.k_norm.as_ptr() as *const f32,
                    d.rms_eps,
                    d.rope_base,
                    pos_ptr,
                    rows as i32,
                    slot.k_ring[l].as_mut_ptr() as *mut u16,
                    slot.v_ring[l].as_mut_ptr() as *mut u16,
                    slot.cap as i32,
                    st,
                )
            })?;
        }

        self.slots[slot_idx].as_mut().unwrap().note(pos0, rows);
        Ok(())
    }

    /// Pure device-only slot-agnostic batched 5-layer DFlash2 block-8 draft kernel sequence (B = 1..=4 slots).
    fn launch_draft_kernels(
        &mut self,
        batch: usize,
        n_drafts: usize,
        target_weights: &Inkling2Weights,
        stream: &CudaStream,
    ) -> Result<()> {
        ensure!(
            (1..=DF2_MAX_BATCH).contains(&batch),
            "DFlash2 launch_draft_kernels batch {batch} must be in 1..={DF2_MAX_BATCH}"
        );
        ensure!(
            (1..=DF2_MAX_DRAFTS).contains(&n_drafts),
            "DFlash2 launch_draft_kernels n_drafts {n_drafts} must be in 1..={DF2_MAX_DRAFTS}"
        );
        let st = stream.raw();
        let d = &self.weights.geo;
        let n_ff = d.feed_forward_length as i32;
        let q_dim = (DF2_HEADS * DF2_HEAD_DIM) as i32;
        let kv_dim = (DF2_KV_HEADS * DF2_HEAD_DIM) as i32;
        let batch_i32 = batch as i32;
        let total_rows = (batch * DF2_BLOCK) as i32;
        let total_drafts = (batch * n_drafts) as i32;
        let ring_cap = DF2_RING_CAP as i32;

        // 0. Block inputs (row b*8+0 = anchor embed, rows b*8+1..7 = mask_vec) + fused L0 attn_norm + Q8_1
        check(unsafe {
            ffi::barbatos_dflash2_block_inputs_norm_q8(
                target_weights.token_embd.as_ptr() as *const u16,
                self.meta_dev.as_ptr() as *const i32,
                target_weights.token_embd_norm.as_ptr() as *const f32,
                self.weights.target_eps,
                self.weights.mask_vec.as_ptr() as *const f32,
                self.weights.layers[0].attn_norm.as_ptr() as *const f32,
                d.rms_eps,
                batch_i32,
                self.x.as_mut_ptr() as *mut f32,
                self.xn.as_mut_ptr() as *mut f32,
                self.act_q8.as_mut_ptr(),
                st,
            )
        })?;

        for l in 0..d.block_count {
            let lw = &self.weights.layers[l];

            // 1. Attention dynamic pre-conv: dyn = conv_a @ xn -> conv2_pre_q8(xn, dyn, base_a) -> act_q8
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    lw.conv_a.as_ptr(),
                    self.act_q8.as_ptr(),
                    self.dyn_buf.as_mut_ptr() as *mut f32,
                    total_rows,
                    DF2_DYN as i32,
                    DF2_WIDTH as i32,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_dflash2_conv2_pre_q8(
                    self.xn.as_ptr() as *const f32,
                    self.dyn_buf.as_ptr() as *const f32,
                    lw.base_a.as_ptr() as *const f32,
                    batch_i32,
                    self.act_q8.as_mut_ptr(),
                    st,
                )
            })?;

            // 2. Fused 3-way Q+K+V SoA Q8_0 (tile-8 / MMA weight reuse across all B*8 rows!)
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_q6_preq_f32(
                    lw.wq.as_ptr(),
                    self.q.as_mut_ptr() as *mut f32,
                    q_dim,
                    lw.wk.as_ptr(),
                    self.kb.as_mut_ptr() as *mut f32,
                    kv_dim,
                    lw.wv.as_ptr(),
                    self.vb.as_mut_ptr() as *mut f32,
                    kv_dim,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    self.act_q8.as_ptr(),
                    total_rows,
                    DF2_WIDTH as i32,
                    st,
                )
            })?;

            // 3. Per-head QK RMSNorm + NeoX RoPE + per-slot ring KV write via slot-agnostic device pointer table
            let ring_base = self.ring_ptrs_dev.as_ptr() as *const u64;
            let k_rings_dev = unsafe { ring_base.add(l * 2 * DF2_MAX_BATCH) };
            let v_rings_dev = unsafe { ring_base.add((l * 2 + 1) * DF2_MAX_BATCH) };
            check(unsafe {
                ffi::barbatos_dflash2_block_qk_prep(
                    self.q.as_ptr() as *const f32,
                    self.kb.as_ptr() as *const f32,
                    self.vb.as_ptr() as *const f32,
                    lw.q_norm.as_ptr() as *const f32,
                    lw.k_norm.as_ptr() as *const f32,
                    d.rms_eps,
                    d.rope_base,
                    self.meta_dev.as_ptr() as *const i32,
                    batch_i32,
                    self.q_rot.as_mut_ptr() as *mut f32,
                    k_rings_dev,
                    v_rings_dev,
                    ring_cap,
                    st,
                )
            })?;

            // 4. Batched non-causal sliding-window attention + fused in-register Q8_1 quantization!
            check(unsafe {
                ffi::barbatos_dflash2_block_attn_q8(
                    self.q_rot.as_ptr() as *const f32,
                    k_rings_dev,
                    v_rings_dev,
                    self.meta_dev.as_ptr() as *const i32,
                    batch_i32,
                    ring_cap,
                    d.sliding_window as i32,
                    self.act_q8.as_mut_ptr(),
                    st,
                )
            })?;

            // 5. O projection (SoA Q8_0 tile-8 / MMA) -> z[B*8, 2304]
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    lw.wo.as_ptr(),
                    self.act_q8.as_ptr(),
                    self.z.as_mut_ptr() as *mut f32,
                    total_rows,
                    DF2_WIDTH as i32,
                    q_dim,
                    st,
                )
            })?;

            // 6. Post-attn conv2 + residual add + fused post_attention_norm + Q8_1
            check(unsafe {
                ffi::barbatos_dflash2_conv2_post_add_norm_q8(
                    self.z.as_ptr() as *const f32,
                    self.dyn_buf.as_ptr() as *const f32,
                    lw.base_a.as_ptr() as *const f32,
                    self.x.as_mut_ptr() as *mut f32,
                    lw.post_norm.as_ptr() as *const f32,
                    d.rms_eps,
                    batch_i32,
                    self.xn.as_mut_ptr() as *mut f32,
                    self.act_q8.as_mut_ptr(),
                    st,
                )
            })?;

            // 7. FFN dynamic pre-conv: dyn = conv_f @ xn -> conv2_pre_q8(xn, dyn, base_f) -> act_q8
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    lw.conv_f.as_ptr(),
                    self.act_q8.as_ptr(),
                    self.dyn_buf.as_mut_ptr() as *mut f32,
                    total_rows,
                    DF2_DYN as i32,
                    DF2_WIDTH as i32,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_dflash2_conv2_pre_q8(
                    self.xn.as_ptr() as *const f32,
                    self.dyn_buf.as_ptr() as *const f32,
                    lw.base_f.as_ptr() as *const f32,
                    batch_i32,
                    self.act_q8.as_mut_ptr(),
                    st,
                )
            })?;

            // 8. Fused SwiGLU MLP: gate + up + silu(g)*u (tile-8 / INT8 MMA) -> quantize -> down
            check(unsafe {
                ffi::barbatos_q8_0_soa_swiglu_preq_f32(
                    lw.gate.as_ptr(),
                    lw.up.as_ptr(),
                    self.act_q8.as_ptr(),
                    self.mlp_h.as_mut_ptr() as *mut f32,
                    total_rows,
                    n_ff,
                    DF2_WIDTH as i32,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_quantize_q8_1_f32(
                    self.mlp_h.as_ptr() as *const f32,
                    self.act_q8.as_mut_ptr(),
                    total_rows,
                    n_ff,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    lw.down.as_ptr(),
                    self.act_q8.as_ptr(),
                    self.z.as_mut_ptr() as *mut f32,
                    total_rows,
                    DF2_WIDTH as i32,
                    n_ff,
                    st,
                )
            })?;

            // 9. Post-FFN conv2 + residual add (+ fused next layer attn_norm + Q8_1 if l + 1 < n_layers)
            let next_norm = if l + 1 < d.block_count {
                self.weights.layers[l + 1].attn_norm.as_ptr() as *const f32
            } else {
                std::ptr::null()
            };
            check(unsafe {
                ffi::barbatos_dflash2_conv2_post_add_norm_q8(
                    self.z.as_ptr() as *const f32,
                    self.dyn_buf.as_ptr() as *const f32,
                    lw.base_f.as_ptr() as *const f32,
                    self.x.as_mut_ptr() as *mut f32,
                    next_norm,
                    d.rms_eps,
                    batch_i32,
                    self.xn.as_mut_ptr() as *mut f32,
                    self.act_q8.as_mut_ptr(),
                    st,
                )
            })?;
        }

        // 10. Norm draft rows x[b*8 + 1..n_drafts] -> hd[B * n_drafts, 2304] (+ fused Q8_1 into act_q8)
        let use_q8_shortlist = self.weights.shortlist_head_q8_soa.is_some();
        check(unsafe {
            ffi::barbatos_dflash2_norm_draft_rows(
                self.x.as_ptr() as *const f32,
                self.weights.norm.as_ptr() as *const f32,
                d.rms_eps,
                batch_i32,
                n_drafts as i32,
                self.hd.as_mut_ptr() as *mut f32,
                if use_q8_shortlist {
                    self.act_q8.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                },
                st,
            )
        })?;

        // 11. Shortlist SoA Q8_0 (32,768 rows, 79 MiB, read ONCE for all B slots!) or full BF16 LM head fallback
        let col_map_ptr = match (
            self.weights.shortlist_head_q8_soa.as_ref(),
            self.weights.shortlist_ids_dev.as_ref(),
        ) {
            (Some(hq8), Some(m)) => {
                check(unsafe {
                    ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        hq8.as_ptr(),
                        self.act_q8.as_ptr(),
                        self.logits.as_mut_ptr() as *mut f32,
                        total_drafts,
                        self.weights.head_cols as i32,
                        DF2_WIDTH as i32,
                        st,
                    )
                })?;
                m.as_ptr() as *const i32
            }
            _ => {
                check(unsafe {
                    ffi::barbatos_bf16_gemm_f32(
                        target_weights.output_weight.as_ptr() as *const u16,
                        self.hd.as_ptr() as *const f32,
                        self.logits.as_mut_ptr() as *mut f32,
                        total_drafts,
                        self.weights.head_cols as i32,
                        DF2_WIDTH as i32,
                        st,
                    )
                })?;
                std::ptr::null()
            }
        };

        // 12. Rank-256 selector hidden projection: g = selector_hidden @ hd
        check(unsafe {
            ffi::barbatos_bf16_gemm_f32(
                self.weights.selector_hidden.as_ptr() as *const u16,
                self.hd.as_ptr() as *const f32,
                self.g.as_mut_ptr() as *mut f32,
                total_drafts,
                DF2_RANK as i32,
                DF2_WIDTH as i32,
                st,
            )
        })?;

        // 13. Top-16 + softcapped tail LSE extraction across all B * n_drafts rows
        check(unsafe {
            ffi::barbatos_dflash2_top16(
                self.logits.as_ptr() as *const f32,
                total_drafts,
                self.weights.n_vocab as i32,
                self.weights.head_cols as i32,
                col_map_ptr,
                d.logit_softcap,
                self.top_scr.as_mut_ptr(),
                self.cand.as_mut_ptr() as *mut i32,
                self.tail_lse.as_mut_ptr() as *mut f32,
                st,
            )
        })?;

        // 14. Exact batched 16-warp rank-256 bilinear candidate selector (B parallel CTAs!)
        check(unsafe {
            ffi::barbatos_dflash2_select(
                self.meta_dev.as_ptr() as *const i32,
                self.cand.as_ptr() as *const i32,
                self.tail_lse.as_ptr() as *const f32,
                self.g.as_ptr() as *const f32,
                self.weights.selector_pred.as_ptr() as *const u16,
                self.weights.selector_succ.as_ptr() as *const u16,
                batch_i32,
                n_drafts as i32,
                d.logit_softcap,
                self.ids_dev.as_mut_ptr() as *mut i32,
                self.conf_dev.as_mut_ptr() as *mut f32,
                st,
            )
        })?;

        Ok(())
    }

    /// Proposes up to `n_drafts` (`1..=7`) speculative next tokens after `anchor` at position `pos`
    /// for `slot_idx` in ONE single CUDA Graph launch!
    pub fn draft_block(
        &mut self,
        slot_idx: usize,
        anchor: u32,
        pos: usize,
        n_drafts: usize,
        target_weights: &Inkling2Weights,
        stream: &CudaStream,
    ) -> Result<Vec<u32>> {
        let n = n_drafts.min(DF2_MAX_DRAFTS);
        if n == 0 || !self.can_draft(slot_idx, pos) {
            return Ok(Vec::new());
        }

        let n_layers = self.weights.geo.block_count;
        let rp_bytes = n_layers * 2 * DF2_MAX_BATCH * 8;

        // Upload 12 bytes {anchor, pos, lo} + 320 bytes per-layer K/V ring addresses via pinned memory
        {
            let s = self.slots[slot_idx].as_ref().unwrap();
            let p = self.pinned_io.as_mut_slice();
            p[0..4].copy_from_slice(&(anchor as i32).to_le_bytes());
            p[4..8].copy_from_slice(&(pos as i32).to_le_bytes());
            p[8..12].copy_from_slice(&(s.lo as i32).to_le_bytes());
            let rp_base = 1024usize;
            for l in 0..n_layers {
                let ko = rp_base + (l * 2 * DF2_MAX_BATCH) * 8;
                let vo = rp_base + ((l * 2 + 1) * DF2_MAX_BATCH) * 8;
                p[ko..ko + 8].copy_from_slice(&s.k_ring[l].device_addr().to_le_bytes());
                p[vo..vo + 8].copy_from_slice(&s.v_ring[l].device_addr().to_le_bytes());
            }
        }
        self.meta_dev
            .copy_range_h2d_async(0, &self.pinned_io.as_slice()[..12], stream)?;
        self.ring_ptrs_dev.copy_range_h2d_async(
            0,
            &self.pinned_io.as_slice()[1024..1024 + rp_bytes],
            stream,
        )?;

        let key = (1usize, n);
        if let Some(graph) = self.draft_graphs.get(&key) {
            graph.launch(stream)?;
            self.graph_replays += 1;
        } else {
            stream.sync()?;
            let capture = StreamCaptureGuard::begin(stream)?;
            self.launch_draft_kernels(1, n, target_weights, stream)?;
            let graph = capture.finish()?;
            graph.launch(stream)?;
            self.draft_graphs.insert(key, graph);
            self.graph_captures += 1;
        }

        let ids_bytes = n * 4;
        self.ids_dev.copy_range_d2h_async(
            0,
            &mut self.pinned_io.as_mut_slice()[64..64 + ids_bytes],
            stream,
        )?;
        self.conf_dev.copy_range_d2h_async(
            0,
            &mut self.pinned_io.as_mut_slice()[128..128 + ids_bytes],
            stream,
        )?;
        stream.sync()?;

        let p = self.pinned_io.as_slice();
        let n_vocab = self.weights.n_vocab as i32;
        let mut out = Vec::with_capacity(n);
        let mut confs = Vec::with_capacity(n);
        for i in 0..n {
            let id = i32::from_le_bytes(p[64 + i * 4..64 + (i + 1) * 4].try_into().unwrap());
            if id < 0 || id >= n_vocab {
                break;
            }
            let c = f32::from_le_bytes(p[128 + i * 4..128 + (i + 1) * 4].try_into().unwrap());
            out.push(id as u32);
            confs.push(if c.is_finite() {
                c.clamp(0.0, 1.0)
            } else {
                0.0
            });
        }

        // Confidence-gated adaptive verify window for sparse 128-expert MoE:
        // Maximize E[accepted_tokens(d)] / T_step(1 + d) across CUDA-Graph-cached buckets d in {1, 3, 5, 7}
        // (verify window K in {2, 4, 6, 8}) so uncertain tokens skip expensive 51-expert HBM sweeps!
        static FIXED_DRAFT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let fixed_draft =
            *FIXED_DRAFT.get_or_init(|| std::env::var_os("BARBATOS_DF2_FIXED").is_some());
        if !fixed_draft && out.len() >= 3 {
            // Calibrated post-PDL total step latency (draft 0.95ms + sparse-MoE verify(1+d)) for K = 2, 4, 6, 8,
            // plus context-dependent full-attention cost so long contexts (6K+) don't truncate prematurely:
            const BUCKETS: [(usize, f32); 4] = [(1, 8.9), (3, 11.1), (5, 13.0), (7, 14.8)];
            let ctx_ms = (pos as f32 / 1024.0) * 0.18;
            let mut best_d = out.len();
            let mut best_tps = -1.0f32;
            let mut cum = 1.0f32;
            let mut exp_toks = 1.0f32;
            for (i, &conf) in confs.iter().enumerate().take(out.len()) {
                cum *= conf;
                exp_toks += cum;
                let d = i + 1;
                for &(bd, base_ms) in &BUCKETS {
                    if d == bd || (d == out.len() && d < bd && best_tps < 0.0) {
                        let tps = exp_toks / (base_ms + ctx_ms);
                        if tps > best_tps {
                            best_tps = tps;
                            best_d = d;
                        }
                        break;
                    }
                }
            }
            // If out.len() isn't one of {1,3,5,7} (e.g., near max_tokens), evaluate full out.len() too
            if !matches!(out.len(), 1 | 3 | 5 | 7) {
                let est_ms = 7.9 + ctx_ms + 0.98 * (out.len() as f32);
                if exp_toks / est_ms > best_tps {
                    best_d = out.len();
                }
            }
            out.truncate(best_d);
        }
        Ok(out)
    }

    /// True batched multi-sequence DFlash2 drafting: combines up to `DF2_MAX_BATCH` (4) active slots
    /// into ONE `B*8`-row CUDA Graph pass (reading the 447.5 MB DFlash2 + shortlist weights ONCE!)
    /// with ONE single `stream.sync()`!
    pub fn draft_block_many(
        &mut self,
        reqs: &[(usize, u32, usize, usize)],
        target_weights: &Inkling2Weights,
        stream: &CudaStream,
    ) -> Result<Vec<Vec<u32>>> {
        let count = reqs.len();
        if count == 0 {
            return Ok(Vec::new());
        }
        if count == 1 {
            let (slot_idx, anchor, pos, n_drafts) = reqs[0];
            return Ok(vec![self.draft_block(
                slot_idx,
                anchor,
                pos,
                n_drafts,
                target_weights,
                stream,
            )?]);
        }
        // Up to 16 sequences fit cleanly in pinned_io (meta: [0..256], out: [512..1024])
        let n_layers = self.weights.geo.block_count;
        ensure!(
            count <= 16 && n_layers <= 8,
            "draft_block_many requires count <= 16 (got {count}) and n_layers <= 8 (got {n_layers})"
        );

        // Collect draft-eligible requests: (req_idx, slot_idx, anchor, pos, orig_n, slot_lo)
        let mut valid: Vec<(usize, usize, u32, usize, usize, i64)> = Vec::with_capacity(count);
        for (req_idx, &(slot_idx, anchor, pos, n_drafts)) in reqs.iter().enumerate() {
            let n = n_drafts.min(DF2_MAX_DRAFTS);
            if n == 0 {
                continue;
            }
            if let Some(s) = self.slots.get(slot_idx).and_then(|o| o.as_ref()) {
                if s.can_draft(pos) {
                    valid.push((req_idx, slot_idx, anchor, pos, n, s.lo));
                }
            }
        }
        if valid.is_empty() {
            return Ok(vec![Vec::new(); count]);
        }

        // Pack per-chunk metadata [ci * 64 ..] and per-layer K/V ring pointers [1024 + ci * 512 ..]
        let rp_bytes = n_layers * 2 * DF2_MAX_BATCH * 8;
        let n_chunks = valid.len().div_ceil(DF2_MAX_BATCH);
        let mut chunk_max_n = Vec::with_capacity(n_chunks);
        {
            let slots = &self.slots;
            let p = self.pinned_io.as_mut_slice();
            for (ci, chunk) in valid.chunks(DF2_MAX_BATCH).enumerate() {
                let mut max_n = 0usize;
                let base = ci * 64;
                let rp_base = 1024 + ci * 512;
                for (bi, &(_, slot_idx, anchor, pos, orig_n, slot_lo)) in chunk.iter().enumerate() {
                    max_n = max_n.max(orig_n);
                    let off = base + bi * 12;
                    p[off..off + 4].copy_from_slice(&(anchor as i32).to_le_bytes());
                    p[off + 4..off + 8].copy_from_slice(&(pos as i32).to_le_bytes());
                    p[off + 8..off + 12].copy_from_slice(&(slot_lo as i32).to_le_bytes());
                    let s = slots[slot_idx].as_ref().unwrap();
                    for l in 0..n_layers {
                        let ko = rp_base + (l * 2 * DF2_MAX_BATCH + bi) * 8;
                        let vo = rp_base + ((l * 2 + 1) * DF2_MAX_BATCH + bi) * 8;
                        p[ko..ko + 8].copy_from_slice(&s.k_ring[l].device_addr().to_le_bytes());
                        p[vo..vo + 8].copy_from_slice(&s.v_ring[l].device_addr().to_le_bytes());
                    }
                }
                chunk_max_n.push(max_n);
            }
        }

        // Launch ONE slot-agnostic batched CUDA Graph per chunk (1 graph total for B = 2..4!)
        for (ci, chunk) in valid.chunks(DF2_MAX_BATCH).enumerate() {
            let b = chunk.len();
            let max_n = chunk_max_n[ci];
            let meta_base = ci * 64;
            let meta_bytes = b * 12;
            let rp_base = 1024 + ci * 512;
            self.meta_dev.copy_range_h2d_async(
                0,
                &self.pinned_io.as_slice()[meta_base..meta_base + meta_bytes],
                stream,
            )?;
            self.ring_ptrs_dev.copy_range_h2d_async(
                0,
                &self.pinned_io.as_slice()[rp_base..rp_base + rp_bytes],
                stream,
            )?;

            let key = (b, max_n);
            if let Some(graph) = self.draft_graphs.get(&key) {
                graph.launch(stream)?;
                self.graph_replays += 1;
            } else {
                stream.sync()?;
                let capture = StreamCaptureGuard::begin(stream)?;
                self.launch_draft_kernels(b, max_n, target_weights, stream)?;
                let graph = capture.finish()?;
                graph.launch(stream)?;
                self.draft_graphs.insert(key, graph);
                self.graph_captures += 1;
            }

            let out_base = 512 + ci * 128;
            let ids_bytes = b * max_n * 4;
            self.ids_dev.copy_range_d2h_async(
                0,
                &mut self.pinned_io.as_mut_slice()[out_base..out_base + ids_bytes],
                stream,
            )?;
        }

        // Single sync for the entire batched multi-sequence draft pass!
        stream.sync()?;

        let p = self.pinned_io.as_slice();
        let n_vocab = self.weights.n_vocab as i32;
        let mut results = vec![Vec::new(); count];
        for (ci, chunk) in valid.chunks(DF2_MAX_BATCH).enumerate() {
            let max_n = chunk_max_n[ci];
            let out_base = 512 + ci * 128;
            for (bi, &(req_idx, _, _, _, orig_n, _)) in chunk.iter().enumerate() {
                let row_off = out_base + bi * max_n * 4;
                let mut out = Vec::with_capacity(orig_n);
                for j in 0..orig_n {
                    let id = i32::from_le_bytes(
                        p[row_off + j * 4..row_off + (j + 1) * 4]
                            .try_into()
                            .unwrap(),
                    );
                    if id < 0 || id >= n_vocab {
                        break;
                    }
                    out.push(id as u32);
                }
                results[req_idx] = out;
            }
        }
        Ok(results)
    }
}

#[derive(Debug, Clone, Default)]
pub struct SpeculationStats {
    pub dflash2_blocks: u64,
    pub dflash2_proposed_tokens: u64,
    pub dflash2_accepted_tokens: u64,
}
