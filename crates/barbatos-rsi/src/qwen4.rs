//! Geometry-parameterized Surgical MoE RSI Overlays (`BARBRSI2`) — native support for
//! **Qwen4-35B-A3B** (`40L × 256 experts`, `H=2048`, `n_ff_exp=512`, `L0..35` NVFP4 + `L36..39` Q8_0)
//! and any future `BASALTMF v2` MoE architecture.
//!
//! Each mounted GPU overlay pre-uploads its per-layer `[experts_per_layer] u64` pointer tables
//! (~80 KiB VRAM total for all 40 Qwen4 layers), enabling zero-copy, zero-restart shadow A/B
//! routing (`X-Barbatos-Overlay: <tag>`), atomic promote, and instant rollback on `Qwen4Executor`.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;

use anyhow::{anyhow, bail, ensure, Context, Result};
use barbatos_cuda_sys::{CudaStream, DeviceBuf};
use parking_lot::{Mutex, RwLock};
use serde::{Deserialize, Serialize};
use tracing::info;

use crate::bundle::{ExpertFormat, ExpertPatch, MAX_BUNDLE_TOTAL_BYTES};
use crate::quant::{
    dequantize_nvfp4_matrix, dequantize_q8_0, try_quantize_nvfp4_matrix, try_quantize_q8_0,
    validate_nvfp4_scales, validate_q8_0_scales, NVFP4_BLOCK_BYTES, NVFP4_TAIL_BYTES,
    Q8_0_BLOCK_BYTES, QK8_0, QK_NVFP4,
};
use crate::registry::{
    ExpertAllocation, OverlayId, OverlayInfo, UploadedExpert, BASE_OVERLAY_ID, MAX_ACTIVE_OVERLAYS,
};

/// Magic bytes for geometry-parameterized `BARBRSI2` single-file binary delta bundles.
pub const BARBATOS_RSI2_MAGIC: &[u8; 8] = b"BARBRSI2";
pub const BARBATOS_RSI2_VERSION: u32 = 2;

static NEXT_OVERLAY_UID: AtomicU64 = AtomicU64::new(1);

/// MoE expert geometry descriptor carried in `BARBRSI2` headers and `DynamicOverlayRegistry`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RsiGeometry {
    pub num_layers: u16,
    pub experts_per_layer: u16,
    pub n_embd: u32,
    pub n_ff_exp: u32,
    /// Layers `0..nvfp4_layer_end` use NVFP4; layers `nvfp4_layer_end..num_layers` use Q8_0.
    pub nvfp4_layer_end: u16,
}

impl RsiGeometry {
    /// Inkling-2-Mini (`24L × 128E`, `H=2304`, `n_ff_exp=1152`, `L0..19` NVFP4 + `L20..23` Q8_0).
    pub const INKLING2: Self = Self {
        num_layers: 24,
        experts_per_layer: 128,
        n_embd: 2304,
        n_ff_exp: 1152,
        nvfp4_layer_end: 20,
    };

    /// Qwen4-35B-A3B (`40L × 256E`, `H=2048`, `n_ff_exp=512`, `L0..35` NVFP4 + `L36..39` Q8_0).
    pub const QWEN4_35B: Self = Self {
        num_layers: 40,
        experts_per_layer: 256,
        n_embd: 2048,
        n_ff_exp: 512,
        nvfp4_layer_end: 36,
    };

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.num_layers > 0 && self.num_layers <= 256,
            "invalid num_layers"
        );
        ensure!(
            self.experts_per_layer > 0 && self.experts_per_layer <= 1024,
            "invalid experts_per_layer"
        );
        ensure!(
            self.nvfp4_layer_end <= self.num_layers,
            "nvfp4_layer_end {} > num_layers {}",
            self.nvfp4_layer_end,
            self.num_layers
        );
        let elems = self.expert_matrix_elems();
        ensure!(elems > 0, "empty expert matrix");
        ensure!(
            elems.is_multiple_of(QK_NVFP4) && elems.is_multiple_of(QK8_0),
            "expert_matrix_elems {elems} must be divisible by 64 and 32"
        );
        Ok(())
    }

    #[inline]
    pub const fn expert_matrix_elems(&self) -> usize {
        (self.n_embd as usize) * (self.n_ff_exp as usize)
    }

    #[inline]
    pub const fn nvfp4_matrix_bytes(&self) -> usize {
        (self.expert_matrix_elems() / QK_NVFP4) * NVFP4_BLOCK_BYTES
    }

    #[inline]
    pub const fn nvfp4_expert_blob_bytes(&self) -> usize {
        3 * self.nvfp4_matrix_bytes() + NVFP4_TAIL_BYTES
    }

    #[inline]
    pub const fn q8_0_matrix_bytes(&self) -> usize {
        (self.expert_matrix_elems() / QK8_0) * Q8_0_BLOCK_BYTES
    }

    #[inline]
    pub const fn q8_0_expert_blob_bytes(&self) -> usize {
        3 * self.q8_0_matrix_bytes()
    }

    #[inline]
    pub const fn f32_expert_blob_bytes(&self) -> usize {
        3 * self.expert_matrix_elems() * 4
    }

    pub fn target_format_for_layer(&self, layer: usize) -> Result<ExpertFormat> {
        ensure!(
            layer < self.num_layers as usize,
            "layer {layer} out of range 0..{}",
            self.num_layers
        );
        if layer < self.nvfp4_layer_end as usize {
            Ok(ExpertFormat::Nvfp4)
        } else {
            Ok(ExpertFormat::Q8_0)
        }
    }

    pub const fn expected_blob_bytes(&self, fmt: ExpertFormat) -> usize {
        match fmt {
            ExpertFormat::Nvfp4 => self.nvfp4_expert_blob_bytes(),
            ExpertFormat::Q8_0 => self.q8_0_expert_blob_bytes(),
            ExpertFormat::F32 => self.f32_expert_blob_bytes(),
        }
    }
}

/// Quantize little-endian FP32 `[gate | up | down]` for any validated [`RsiGeometry`] layer.
pub fn pack_f32_expert_for_geometry(
    geom: &RsiGeometry,
    layer: usize,
    f32_bytes: &[u8],
) -> Result<Vec<u8>> {
    geom.validate()?;
    let expected = geom.f32_expert_blob_bytes();
    ensure!(
        f32_bytes.len() == expected,
        "F32 expert payload expected {expected} bytes, got {}",
        f32_bytes.len()
    );
    let m_elems = geom.expert_matrix_elems();
    let mut vals = vec![0.0f32; 3 * m_elems];
    for (dst, chunk) in vals.iter_mut().zip(f32_bytes.as_chunks::<4>().0) {
        *dst = f32::from_le_bytes(*chunk);
    }
    let gate = &vals[0..m_elems];
    let up = &vals[m_elems..2 * m_elems];
    let down = &vals[2 * m_elems..3 * m_elems];

    match geom.target_format_for_layer(layer)? {
        ExpertFormat::Nvfp4 => {
            let (g_blk, s_g) = try_quantize_nvfp4_matrix(gate)?;
            let (u_blk, s_u) = try_quantize_nvfp4_matrix(up)?;
            let (d_blk, s_d) = try_quantize_nvfp4_matrix(down)?;
            let mut blob = Vec::with_capacity(geom.nvfp4_expert_blob_bytes());
            blob.extend_from_slice(&g_blk);
            blob.extend_from_slice(&u_blk);
            blob.extend_from_slice(&d_blk);
            blob.extend_from_slice(&s_g.to_le_bytes());
            blob.extend_from_slice(&s_u.to_le_bytes());
            blob.extend_from_slice(&s_d.to_le_bytes());
            blob.extend_from_slice(&0.0f32.to_le_bytes());
            debug_assert_eq!(blob.len(), geom.nvfp4_expert_blob_bytes());
            Ok(blob)
        }
        ExpertFormat::Q8_0 => {
            let g_blk = try_quantize_q8_0(gate)?;
            let u_blk = try_quantize_q8_0(up)?;
            let d_blk = try_quantize_q8_0(down)?;
            let mut blob = Vec::with_capacity(geom.q8_0_expert_blob_bytes());
            blob.extend_from_slice(&g_blk);
            blob.extend_from_slice(&u_blk);
            blob.extend_from_slice(&d_blk);
            debug_assert_eq!(blob.len(), geom.q8_0_expert_blob_bytes());
            Ok(blob)
        }
        ExpertFormat::F32 => unreachable!(),
    }
}

/// Unpack a quantized NVFP4 or Q8_0 expert blob for any [`RsiGeometry`] into `(gate, up, down)` FP32 vectors.
pub fn unpack_expert_for_geometry(
    geom: &RsiGeometry,
    fmt: ExpertFormat,
    blob: &[u8],
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    geom.validate()?;
    let m_elems = geom.expert_matrix_elems();
    match fmt {
        ExpertFormat::Nvfp4 => {
            let exp = geom.nvfp4_expert_blob_bytes();
            ensure!(
                blob.len() == exp,
                "NVFP4 blob expected {exp} bytes, got {}",
                blob.len()
            );
            let m = geom.nvfp4_matrix_bytes();
            let tail = &blob[3 * m..];
            let s_g = f32::from_le_bytes(tail[0..4].try_into().unwrap());
            let s_u = f32::from_le_bytes(tail[4..8].try_into().unwrap());
            let s_d = f32::from_le_bytes(tail[8..12].try_into().unwrap());
            Ok((
                dequantize_nvfp4_matrix(&blob[0..m], s_g, m_elems),
                dequantize_nvfp4_matrix(&blob[m..2 * m], s_u, m_elems),
                dequantize_nvfp4_matrix(&blob[2 * m..3 * m], s_d, m_elems),
            ))
        }
        ExpertFormat::Q8_0 => {
            let exp = geom.q8_0_expert_blob_bytes();
            ensure!(
                blob.len() == exp,
                "Q8_0 blob expected {exp} bytes, got {}",
                blob.len()
            );
            let m = geom.q8_0_matrix_bytes();
            Ok((
                dequantize_q8_0(&blob[0..m], m_elems),
                dequantize_q8_0(&blob[m..2 * m], m_elems),
                dequantize_q8_0(&blob[2 * m..3 * m], m_elems),
            ))
        }
        ExpertFormat::F32 => {
            let exp = geom.f32_expert_blob_bytes();
            ensure!(
                blob.len() == exp,
                "F32 blob expected {exp} bytes, got {}",
                blob.len()
            );
            let mut vals = vec![0.0f32; 3 * m_elems];
            for (dst, ch) in vals.iter_mut().zip(blob.as_chunks::<4>().0) {
                *dst = f32::from_le_bytes(*ch);
            }
            Ok((
                vals[0..m_elems].to_vec(),
                vals[m_elems..2 * m_elems].to_vec(),
                vals[2 * m_elems..3 * m_elems].to_vec(),
            ))
        }
    }
}

/// Validate quantized scales for any geometry NVFP4/Q8_0 blob before GPU upload.
pub fn validate_blob_for_geometry(
    geom: &RsiGeometry,
    fmt: ExpertFormat,
    blob: &[u8],
) -> Result<()> {
    let expected = geom.expected_blob_bytes(fmt);
    ensure!(
        blob.len() == expected,
        "blob ({fmt:?}) expected {expected} bytes, got {}",
        blob.len()
    );
    match fmt {
        ExpertFormat::Nvfp4 => {
            let m = geom.nvfp4_matrix_bytes();
            let tail = &blob[3 * m..];
            for (idx, name) in [(0, "s_gate"), (4, "s_up"), (8, "s_down")] {
                let s = f32::from_le_bytes(tail[idx..idx + 4].try_into().unwrap());
                ensure!(
                    s.is_finite() && s >= 0.0,
                    "invalid NVFP4 outer scale {name}={s}"
                );
            }
            validate_nvfp4_scales(&blob[..3 * m])
        }
        ExpertFormat::Q8_0 => validate_q8_0_scales(blob),
        ExpertFormat::F32 => Ok(()),
    }
}

/// Geometry-tagged `BARBRSI2` delta bundle.
#[derive(Debug, Clone, PartialEq)]
pub struct DynamicDeltaBundle {
    pub geometry: RsiGeometry,
    pub tag: String,
    pub metadata: Option<serde_json::Value>,
    pub patches: Vec<ExpertPatch>,
}

impl DynamicDeltaBundle {
    pub fn new(geometry: RsiGeometry, tag: impl Into<String>, patches: Vec<ExpertPatch>) -> Self {
        Self {
            geometry,
            tag: tag.into(),
            metadata: None,
            patches,
        }
    }

    pub fn with_metadata(mut self, metadata: serde_json::Value) -> Self {
        self.metadata = Some(metadata);
        self
    }

    pub fn validate(&self, check_exact_bytes: bool) -> Result<()> {
        self.geometry.validate()?;
        ensure!(!self.tag.trim().is_empty(), "bundle tag must not be empty");
        ensure!(self.tag != "base", "bundle tag 'base' is reserved");
        let mut seen = HashSet::with_capacity(self.patches.len());
        let mut total = 0u64;
        for (idx, p) in self.patches.iter().enumerate() {
            ensure!(
                p.layer < self.geometry.num_layers,
                "patch {idx} layer {} out of range 0..{}",
                p.layer,
                self.geometry.num_layers
            );
            ensure!(
                p.expert < self.geometry.experts_per_layer,
                "patch {idx} expert {} out of range 0..{}",
                p.expert,
                self.geometry.experts_per_layer
            );
            let target_q = self.geometry.target_format_for_layer(p.layer as usize)?;
            if p.format != ExpertFormat::F32 && p.format != target_q {
                bail!(
                    "patch {idx} (L{} E{}) requires {:?} or F32, got {:?}",
                    p.layer,
                    p.expert,
                    target_q,
                    p.format
                );
            }
            if !seen.insert((p.layer, p.expert)) {
                bail!("duplicate patch for (L{}, E{})", p.layer, p.expert);
            }
            if check_exact_bytes {
                let exp = self.geometry.expected_blob_bytes(p.format);
                ensure!(
                    p.data.len() == exp,
                    "patch {idx} (L{} E{} {:?}) expected {exp} bytes, got {}",
                    p.layer,
                    p.expert,
                    p.format,
                    p.data.len()
                );
            } else {
                ensure!(!p.data.is_empty(), "patch {idx} has empty payload");
            }
            total = total
                .checked_add(p.data.len() as u64)
                .ok_or_else(|| anyhow!("bundle size overflow"))?;
            ensure!(total <= MAX_BUNDLE_TOTAL_BYTES, "bundle exceeds 2 GiB cap");
        }
        Ok(())
    }

    pub fn into_prequantized(self) -> Result<Self> {
        self.validate(true)?;
        let geom = self.geometry;
        let mut out = Vec::with_capacity(self.patches.len());
        for p in self.patches {
            match p.format {
                ExpertFormat::Nvfp4 | ExpertFormat::Q8_0 => {
                    validate_blob_for_geometry(&geom, p.format, &p.data)?;
                    out.push(p);
                }
                ExpertFormat::F32 => {
                    let target_fmt = geom.target_format_for_layer(p.layer as usize)?;
                    let data = pack_f32_expert_for_geometry(&geom, p.layer as usize, &p.data)?;
                    out.push(ExpertPatch {
                        layer: p.layer,
                        expert: p.expert,
                        format: target_fmt,
                        data,
                    });
                }
            }
        }
        Ok(Self {
            geometry: geom,
            tag: self.tag,
            metadata: self.metadata,
            patches: out,
        })
    }

    pub fn save_binary(&self, path: impl AsRef<Path>, check_exact_bytes: bool) -> Result<()> {
        self.validate(check_exact_bytes)?;
        let file = File::create(path.as_ref())
            .with_context(|| format!("creating BARBRSI2 bundle {}", path.as_ref().display()))?;
        let mut w = BufWriter::new(file);
        self.write_binary(&mut w, check_exact_bytes)?;
        w.flush()?;
        Ok(())
    }

    pub fn write_binary<W: Write>(&self, w: &mut W, check_exact_bytes: bool) -> Result<()> {
        self.validate(check_exact_bytes)?;
        let tag_bytes = self.tag.as_bytes();
        let meta_bytes = match &self.metadata {
            Some(v) => serde_json::to_vec(v)?,
            None => Vec::new(),
        };
        w.write_all(BARBATOS_RSI2_MAGIC)?;
        w.write_all(&BARBATOS_RSI2_VERSION.to_le_bytes())?;
        w.write_all(&0u32.to_le_bytes())?; // flags
        w.write_all(&self.geometry.num_layers.to_le_bytes())?;
        w.write_all(&self.geometry.experts_per_layer.to_le_bytes())?;
        w.write_all(&self.geometry.n_embd.to_le_bytes())?;
        w.write_all(&self.geometry.n_ff_exp.to_le_bytes())?;
        w.write_all(&self.geometry.nvfp4_layer_end.to_le_bytes())?;
        w.write_all(&0u16.to_le_bytes())?; // reserved
        w.write_all(&(tag_bytes.len() as u32).to_le_bytes())?;
        w.write_all(&(meta_bytes.len() as u32).to_le_bytes())?;
        w.write_all(&(self.patches.len() as u32).to_le_bytes())?;
        w.write_all(tag_bytes)?;
        w.write_all(&meta_bytes)?;
        for p in &self.patches {
            w.write_all(&p.layer.to_le_bytes())?;
            w.write_all(&p.expert.to_le_bytes())?;
            w.write_all(&[p.format.to_code(), 0, 0, 0])?;
            w.write_all(&(p.data.len() as u64).to_le_bytes())?;
            w.write_all(&p.data)?;
        }
        Ok(())
    }

    pub fn load_binary(path: impl AsRef<Path>) -> Result<Self> {
        let file = File::open(path.as_ref())
            .with_context(|| format!("opening BARBRSI2 bundle {}", path.as_ref().display()))?;
        let mut r = BufReader::new(file);
        Self::from_binary_reader(&mut r, true)
    }

    pub fn from_binary_bytes(bytes: &[u8]) -> Result<Self> {
        let mut cur = std::io::Cursor::new(bytes);
        Self::from_binary_reader(&mut cur, true)
    }

    pub fn from_binary_reader<R: Read>(r: &mut R, check_exact_bytes: bool) -> Result<Self> {
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).context("reading BARBRSI2 magic")?;
        ensure!(
            &magic == BARBATOS_RSI2_MAGIC,
            "invalid BARBRSI2 magic: expected {:?}, got {:?}",
            BARBATOS_RSI2_MAGIC,
            magic
        );
        let version = read_u32_le(r)?;
        ensure!(
            version == BARBATOS_RSI2_VERSION,
            "unsupported BARBRSI2 version {version}"
        );
        let flags = read_u32_le(r)?;
        ensure!(flags == 0, "unsupported BARBRSI2 flags 0x{flags:08X}");

        let geometry = RsiGeometry {
            num_layers: read_u16_le(r)?,
            experts_per_layer: read_u16_le(r)?,
            n_embd: read_u32_le(r)?,
            n_ff_exp: read_u32_le(r)?,
            nvfp4_layer_end: read_u16_le(r)?,
        };
        let _reserved = read_u16_le(r)?;
        geometry.validate()?;

        let tag_len = read_u32_le(r)? as usize;
        let meta_len = read_u32_le(r)? as usize;
        let num_patches = read_u32_le(r)? as usize;
        ensure!(
            tag_len > 0 && tag_len <= 4096,
            "invalid BARBRSI2 tag_len {tag_len}"
        );
        ensure!(meta_len <= 16 * 1024 * 1024, "BARBRSI2 meta_len too large");
        let max_patches = (geometry.num_layers as usize) * (geometry.experts_per_layer as usize);
        ensure!(
            num_patches <= max_patches,
            "num_patches {num_patches} exceeds {max_patches}"
        );

        let mut tag_buf = vec![0u8; tag_len];
        r.read_exact(&mut tag_buf)?;
        let tag = String::from_utf8(tag_buf).context("BARBRSI2 tag is not valid UTF-8")?;
        ensure!(
            !tag.trim().is_empty() && tag != "base",
            "invalid BARBRSI2 tag '{tag}'"
        );

        let metadata = if meta_len > 0 {
            let mut meta_buf = vec![0u8; meta_len];
            r.read_exact(&mut meta_buf)?;
            Some(serde_json::from_slice(&meta_buf).context("parsing BARBRSI2 metadata JSON")?)
        } else {
            None
        };

        let mut patches = Vec::with_capacity(num_patches);
        let mut seen = HashSet::with_capacity(num_patches);
        let mut total_bytes = 0u64;
        for idx in 0..num_patches {
            let layer = read_u16_le(r)?;
            let expert = read_u16_le(r)?;
            let mut fmt_res = [0u8; 4];
            r.read_exact(&mut fmt_res)?;
            let format = ExpertFormat::from_code(fmt_res[0])?;
            let byte_len = read_u64_le(r)?;
            ensure!(
                layer < geometry.num_layers,
                "patch {idx} layer {layer} out of range"
            );
            ensure!(
                expert < geometry.experts_per_layer,
                "patch {idx} expert {expert} out of range"
            );
            let target_q = geometry.target_format_for_layer(layer as usize)?;
            if format != ExpertFormat::F32 && format != target_q {
                bail!(
                    "patch {idx} format {format:?} incompatible with layer {layer} ({target_q:?})"
                );
            }
            if !seen.insert((layer, expert)) {
                bail!("duplicate patch (L{layer}, E{expert})");
            }
            if check_exact_bytes {
                let exp = geometry.expected_blob_bytes(format) as u64;
                ensure!(
                    byte_len == exp,
                    "patch {idx} byte_len {byte_len} != expected {exp}"
                );
            } else {
                ensure!(
                    byte_len > 0 && byte_len <= 64 * 1024 * 1024,
                    "invalid mock byte_len"
                );
            }
            total_bytes = total_bytes
                .checked_add(byte_len)
                .ok_or_else(|| anyhow!("total payload bytes overflow"))?;
            ensure!(
                total_bytes <= MAX_BUNDLE_TOTAL_BYTES,
                "bundle exceeds 2 GiB cap"
            );
            let mut data = vec![0u8; byte_len as usize];
            r.read_exact(&mut data)?;
            patches.push(ExpertPatch {
                layer,
                expert,
                format,
                data,
            });
        }

        Ok(Self {
            geometry,
            tag,
            metadata,
            patches,
        })
    }
}

/// Detect whether a file starts with `BARBRSI2` magic bytes (as opposed to `BARBRSI1`).
pub fn is_barbrsi2_file(path: impl AsRef<Path>) -> bool {
    let Ok(mut f) = File::open(path.as_ref()) else {
        return false;
    };
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic).is_ok() && &magic == BARBATOS_RSI2_MAGIC
}

/// Immutable, reference-counted overlay handle for arbitrary MoE geometry (e.g. Qwen4-35B-A3B).
/// Owns both the patched expert VRAM allocations AND pre-uploaded per-layer `[E] u64` GPU pointer
/// tables (`layer_ptr_bufs`), so `Qwen4Executor` swaps overlays with zero H2D copies!
pub struct DynamicOverlayHandle {
    id: OverlayId,
    uid: u64,
    tag: String,
    geometry: RsiGeometry,
    ptrs: Vec<Vec<u64>>,
    layer_ptr_bufs: Option<Vec<DeviceBuf>>,
    patched_experts: Vec<(u16, u16)>,
    vram_bytes: usize,
    _allocations: Vec<Box<dyn ExpertAllocation>>,
}

impl std::fmt::Debug for DynamicOverlayHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DynamicOverlayHandle")
            .field("id", &self.id)
            .field("uid", &self.uid)
            .field("tag", &self.tag)
            .field("patched_experts", &self.patched_experts.len())
            .field("vram_bytes", &self.vram_bytes)
            .finish()
    }
}

impl DynamicOverlayHandle {
    pub fn id(&self) -> OverlayId {
        self.id
    }

    /// Monotonic process-unique ID (`0` for base), suitable for CUDA graph cache keys.
    pub fn uid(&self) -> u64 {
        self.uid
    }

    pub fn tag(&self) -> &str {
        &self.tag
    }

    pub fn geometry(&self) -> RsiGeometry {
        self.geometry
    }

    pub fn patched_experts(&self) -> &[(u16, u16)] {
        &self.patched_experts
    }

    pub fn vram_bytes(&self) -> usize {
        self.vram_bytes
    }

    #[inline]
    pub fn expert_ptr(&self, layer: usize, expert: usize) -> Option<u64> {
        self.ptrs.get(layer)?.get(expert).copied()
    }

    /// GPU `[experts_per_layer] u64` pointer table for `layer` (`None` for base or host-mock tests).
    #[inline]
    pub fn layer_ptr_buf(&self, layer: usize) -> Option<&DeviceBuf> {
        self.layer_ptr_bufs.as_ref()?.get(layer)
    }
}

#[derive(Debug, Clone)]
struct DynamicOverlayTable {
    active_default: OverlayId,
    base: Arc<DynamicOverlayHandle>,
    overlays: Vec<Arc<DynamicOverlayHandle>>,
}

/// Thread-safe, lock-free-read surgical MoE overlay registry for Qwen4-35B-A3B and arbitrary geometries.
pub struct DynamicOverlayRegistry {
    geometry: RsiGeometry,
    base_ptrs: Vec<Vec<u64>>,
    table: RwLock<Arc<DynamicOverlayTable>>,
    write_lock: Mutex<()>,
    next_id: AtomicU32,
    pins: Mutex<HashMap<OverlayId, HashSet<String>>>,
}

impl DynamicOverlayRegistry {
    pub fn new(geometry: RsiGeometry, base_ptrs: Vec<Vec<u64>>) -> Result<Self> {
        geometry.validate()?;
        ensure!(
            base_ptrs.len() == geometry.num_layers as usize,
            "base_ptrs layer count {} != {}",
            base_ptrs.len(),
            geometry.num_layers
        );
        for (l, row) in base_ptrs.iter().enumerate() {
            ensure!(
                row.len() == geometry.experts_per_layer as usize,
                "base_ptrs[{l}] len {} != {}",
                row.len(),
                geometry.experts_per_layer
            );
        }
        let base = Arc::new(DynamicOverlayHandle {
            id: BASE_OVERLAY_ID,
            uid: 0,
            tag: "base".to_string(),
            geometry,
            ptrs: base_ptrs.clone(),
            layer_ptr_bufs: None,
            patched_experts: Vec::new(),
            vram_bytes: 0,
            _allocations: Vec::new(),
        });
        let table = Arc::new(DynamicOverlayTable {
            active_default: BASE_OVERLAY_ID,
            base,
            overlays: Vec::new(),
        });
        Ok(Self {
            geometry,
            base_ptrs,
            table: RwLock::new(table),
            write_lock: Mutex::new(()),
            next_id: AtomicU32::new(1),
            pins: Mutex::new(HashMap::new()),
        })
    }

    pub fn geometry(&self) -> RsiGeometry {
        self.geometry
    }

    /// Resolve the active default overlay (`None`/`""`) or a named A/B shadow overlay tag.
    pub fn resolve_overlay(&self, header_tag: Option<&str>) -> Result<Arc<DynamicOverlayHandle>> {
        let snap = Arc::clone(&self.table.read());
        match header_tag {
            None | Some("") => {
                if snap.active_default == BASE_OVERLAY_ID {
                    Ok(Arc::clone(&snap.base))
                } else {
                    Ok(snap
                        .overlays
                        .iter()
                        .find(|h| h.id == snap.active_default)
                        .map(Arc::clone)
                        .unwrap_or_else(|| Arc::clone(&snap.base)))
                }
            }
            Some("base") => Ok(Arc::clone(&snap.base)),
            Some(tag) => snap
                .overlays
                .iter()
                .find(|h| h.tag == tag)
                .map(Arc::clone)
                .ok_or_else(|| anyhow!("unknown Qwen4 overlay tag '{tag}'")),
        }
    }

    pub fn list_overlays(&self) -> Vec<OverlayInfo> {
        let snap = Arc::clone(&self.table.read());
        let pins = self.pins.lock();
        let mut out = Vec::with_capacity(1 + snap.overlays.len());
        out.push(OverlayInfo {
            id: BASE_OVERLAY_ID,
            tag: "base".to_string(),
            patched_experts: 0,
            active_default: snap.active_default == BASE_OVERLAY_ID,
            vram_bytes: 0,
            active_refs: Arc::strong_count(&snap.base).saturating_sub(2),
            pinned_by: Vec::new(),
        });
        for h in &snap.overlays {
            let mut pinned_by: Vec<String> = pins
                .get(&h.id)
                .map(|s| s.iter().cloned().collect())
                .unwrap_or_default();
            pinned_by.sort();
            out.push(OverlayInfo {
                id: h.id,
                tag: h.tag.clone(),
                patched_experts: h.patched_experts.len(),
                active_default: snap.active_default == h.id,
                vram_bytes: h.vram_bytes,
                active_refs: Arc::strong_count(h).saturating_sub(2),
                pinned_by,
            });
        }
        out
    }

    /// Quantize (if F32), upload patched experts + per-layer pointer tables onto GPU, and mount live.
    pub fn mount_bundle_gpu(
        &self,
        bundle: DynamicDeltaBundle,
        stream: &CudaStream,
    ) -> Result<OverlayInfo> {
        ensure!(
            bundle.geometry == self.geometry,
            "bundle geometry {:?} does not match registry geometry {:?}",
            bundle.geometry,
            self.geometry
        );
        let prequant = bundle.into_prequantized()?;
        self.mount_prequantized_inner(
            prequant,
            true,
            |patch| {
                let mut buf = DeviceBuf::alloc(patch.data.len())?;
                buf.copy_from_host_async(&patch.data, stream)?;
                Ok(UploadedExpert::from_device_buf(buf))
            },
            Some(stream),
        )
    }

    /// Host-side / custom-uploader mount for unit tests without GPU allocations.
    pub fn mount_mock<F>(&self, bundle: DynamicDeltaBundle, upload: F) -> Result<OverlayInfo>
    where
        F: FnMut(&ExpertPatch) -> Result<UploadedExpert>,
    {
        ensure!(
            bundle.geometry == self.geometry,
            "bundle geometry {:?} does not match registry geometry {:?}",
            bundle.geometry,
            self.geometry
        );
        bundle.validate(false)?;
        self.mount_prequantized_inner(bundle, false, upload, None)
    }

    fn mount_prequantized_inner<F>(
        &self,
        bundle: DynamicDeltaBundle,
        upload_ptr_tables: bool,
        mut upload: F,
        stream: Option<&CudaStream>,
    ) -> Result<OverlayInfo>
    where
        F: FnMut(&ExpertPatch) -> Result<UploadedExpert>,
    {
        let _guard = self.write_lock.lock();
        {
            let snap = self.table.read();
            ensure!(
                snap.overlays.len() < MAX_ACTIVE_OVERLAYS,
                "maximum active overlays ({MAX_ACTIVE_OVERLAYS}) reached; unload an overlay first"
            );
            ensure!(
                !snap.overlays.iter().any(|h| h.tag == bundle.tag),
                "overlay with tag '{}' is already mounted",
                bundle.tag
            );
        }

        let mut ptrs = self.base_ptrs.clone();
        let mut patched_experts = Vec::with_capacity(bundle.patches.len());
        let mut allocations: Vec<Box<dyn ExpertAllocation>> =
            Vec::with_capacity(bundle.patches.len());
        let mut vram_bytes = 0usize;

        for p in &bundle.patches {
            let up = upload(p)?;
            ptrs[p.layer as usize][p.expert as usize] = up.device_addr;
            vram_bytes = vram_bytes.saturating_add(up.bytes);
            patched_experts.push((p.layer, p.expert));
            allocations.push(up.backing);
        }

        let layer_ptr_bufs = if upload_ptr_tables {
            let st =
                stream.ok_or_else(|| anyhow!("GPU stream required for pointer table upload"))?;
            let mut bufs = Vec::with_capacity(self.geometry.num_layers as usize);
            for row in &ptrs {
                let bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(
                        row.as_ptr() as *const u8,
                        row.len() * std::mem::size_of::<u64>(),
                    )
                };
                let mut dbuf = DeviceBuf::alloc(bytes.len())?;
                dbuf.copy_from_host_async(bytes, st)?;
                vram_bytes = vram_bytes.saturating_add(bytes.len());
                bufs.push(dbuf);
            }
            st.sync()?;
            Some(bufs)
        } else {
            None
        };

        let raw_id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let id = OverlayId(if raw_id == 0 {
            self.next_id.fetch_add(1, Ordering::Relaxed)
        } else {
            raw_id
        });
        let uid = NEXT_OVERLAY_UID.fetch_add(1, Ordering::Relaxed);
        let handle = Arc::new(DynamicOverlayHandle {
            id,
            uid,
            tag: bundle.tag.clone(),
            geometry: self.geometry,
            ptrs,
            layer_ptr_bufs,
            patched_experts,
            vram_bytes,
            _allocations: allocations,
        });

        let mut w = self.table.write();
        let mut next_overlays = w.overlays.clone();
        next_overlays.push(Arc::clone(&handle));
        *w = Arc::new(DynamicOverlayTable {
            active_default: w.active_default,
            base: Arc::clone(&w.base),
            overlays: next_overlays,
        });
        drop(w);

        info!(
            overlay_id = id.0,
            tag = %handle.tag,
            patched_experts = handle.patched_experts.len(),
            vram_mib = format!("{:.2}", handle.vram_bytes as f64 / (1024.0 * 1024.0)),
            "Mounted live Qwen4 BARBRSI2 overlay"
        );
        Ok(OverlayInfo {
            id,
            tag: handle.tag.clone(),
            patched_experts: handle.patched_experts.len(),
            active_default: false,
            vram_bytes: handle.vram_bytes,
            active_refs: 0,
            pinned_by: Vec::new(),
        })
    }

    pub fn promote(&self, id: OverlayId) -> Result<()> {
        let _guard = self.write_lock.lock();
        let mut w = self.table.write();
        if id != BASE_OVERLAY_ID && !w.overlays.iter().any(|h| h.id == id) {
            bail!("unknown overlay id {}", id.0);
        }
        *w = Arc::new(DynamicOverlayTable {
            active_default: id,
            base: Arc::clone(&w.base),
            overlays: w.overlays.clone(),
        });
        Ok(())
    }

    pub fn rollback_to_base(&self) {
        let _guard = self.write_lock.lock();
        let mut w = self.table.write();
        *w = Arc::new(DynamicOverlayTable {
            active_default: BASE_OVERLAY_ID,
            base: Arc::clone(&w.base),
            overlays: w.overlays.clone(),
        });
    }

    pub fn pin(&self, id: OverlayId, holder: &str) -> Result<()> {
        ensure!(id != BASE_OVERLAY_ID, "cannot pin base overlay");
        let h = holder.trim();
        ensure!(!h.is_empty(), "pin holder must be non-empty");
        let _guard = self.write_lock.lock();
        let snap = self.table.read();
        ensure!(
            snap.overlays.iter().any(|o| o.id == id),
            "unknown overlay id {}",
            id.0
        );
        self.pins
            .lock()
            .entry(id)
            .or_default()
            .insert(h.to_string());
        Ok(())
    }

    pub fn unpin(&self, id: OverlayId, holder: &str) -> bool {
        let _guard = self.write_lock.lock();
        let mut pins = self.pins.lock();
        let removed = pins
            .get_mut(&id)
            .map(|s| s.remove(holder.trim()))
            .unwrap_or(false);
        if pins.get(&id).is_some_and(HashSet::is_empty) {
            pins.remove(&id);
        }
        removed
    }

    pub fn unload(&self, id: OverlayId) -> Result<bool> {
        ensure!(
            id != BASE_OVERLAY_ID,
            "cannot unload immutable base overlay"
        );
        let _guard = self.write_lock.lock();
        if let Some(holders) = self.pins.lock().get(&id) {
            if !holders.is_empty() {
                bail!("overlay {} is pinned by {:?}", id.0, holders);
            }
        }
        let mut w = self.table.write();
        let before = w.overlays.len();
        let next_overlays: Vec<Arc<DynamicOverlayHandle>> = w
            .overlays
            .iter()
            .filter(|h| h.id != id)
            .map(Arc::clone)
            .collect();
        if next_overlays.len() == before {
            return Ok(false);
        }
        let next_default = if w.active_default == id {
            BASE_OVERLAY_ID
        } else {
            w.active_default
        };
        *w = Arc::new(DynamicOverlayTable {
            active_default: next_default,
            base: Arc::clone(&w.base),
            overlays: next_overlays,
        });
        Ok(true)
    }
}

fn read_u16_le<R: Read>(r: &mut R) -> Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32_le<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64_le<R: Read>(r: &mut R) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4_geometry_exact_byte_constants_match_basalt_pack() {
        let g = RsiGeometry::QWEN4_35B;
        g.validate().unwrap();
        assert_eq!(g.nvfp4_expert_blob_bytes(), 1_769_488);
        assert_eq!(g.q8_0_expert_blob_bytes(), 3_342_336);
        assert_eq!(g.f32_expert_blob_bytes(), 12_582_912);
        assert_eq!(g.target_format_for_layer(0).unwrap(), ExpertFormat::Nvfp4);
        assert_eq!(g.target_format_for_layer(35).unwrap(), ExpertFormat::Nvfp4);
        assert_eq!(g.target_format_for_layer(36).unwrap(), ExpertFormat::Q8_0);
        assert_eq!(g.target_format_for_layer(39).unwrap(), ExpertFormat::Q8_0);
        assert!(g.target_format_for_layer(40).is_err());
    }

    #[test]
    fn barbrsi2_qwen4_f32_quantize_roundtrip_and_binary_codec() {
        let g = RsiGeometry::QWEN4_35B;
        let m = g.expert_matrix_elems();
        let mut f32_bytes = Vec::with_capacity(g.f32_expert_blob_bytes());
        for i in 0..(3 * m) {
            let v = ((i % 97) as f32 - 48.0) * 0.002;
            f32_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let nv_blob = pack_f32_expert_for_geometry(&g, 12, &f32_bytes).unwrap();
        assert_eq!(nv_blob.len(), g.nvfp4_expert_blob_bytes());
        validate_blob_for_geometry(&g, ExpertFormat::Nvfp4, &nv_blob).unwrap();

        let q8_blob = pack_f32_expert_for_geometry(&g, 37, &f32_bytes).unwrap();
        assert_eq!(q8_blob.len(), g.q8_0_expert_blob_bytes());
        validate_blob_for_geometry(&g, ExpertFormat::Q8_0, &q8_blob).unwrap();

        let bundle = DynamicDeltaBundle::new(
            g,
            "qwen4-rsi-v9-s050",
            vec![
                ExpertPatch::new(12, 144, ExpertFormat::Nvfp4, nv_blob),
                ExpertPatch::new(37, 255, ExpertFormat::Q8_0, q8_blob),
            ],
        )
        .with_metadata(serde_json::json!({"model": "qwen4-35b-a3b", "scale": 0.5}));

        let mut raw = Vec::new();
        bundle.write_binary(&mut raw, true).unwrap();
        let decoded = DynamicDeltaBundle::from_binary_bytes(&raw).unwrap();
        assert_eq!(decoded.geometry, g);
        assert_eq!(decoded.tag, "qwen4-rsi-v9-s050");
        assert_eq!(decoded.patches.len(), 2);
        assert_eq!(decoded.patches[0].layer, 12);
        assert_eq!(decoded.patches[0].expert, 144);
        assert_eq!(decoded.patches[1].layer, 37);
        assert_eq!(decoded.patches[1].expert, 255);
    }

    #[test]
    fn dynamic_overlay_registry_shadow_promote_rollback_and_pin() {
        let g = RsiGeometry::QWEN4_35B;
        let base_ptrs: Vec<Vec<u64>> = (0..g.num_layers as usize)
            .map(|l| {
                (0..g.experts_per_layer as usize)
                    .map(|e| ((l as u64 + 1) << 32) | (e as u64 + 1))
                    .collect()
            })
            .collect();
        let reg = DynamicOverlayRegistry::new(g, base_ptrs).unwrap();
        let base_h = reg.resolve_overlay(None).unwrap();
        assert_eq!(base_h.id(), BASE_OVERLAY_ID);
        assert_eq!(base_h.uid(), 0);

        let bundle = DynamicDeltaBundle::new(
            g,
            "cand-1",
            vec![ExpertPatch::new(
                10,
                200,
                ExpertFormat::Nvfp4,
                vec![1, 2, 3, 4],
            )],
        );
        let info = reg
            .mount_mock(bundle, |_p| {
                Ok(UploadedExpert::from_mock(0xDEAD_BEEF, 4, ()))
            })
            .unwrap();
        assert_eq!(info.tag, "cand-1");

        // Shadow routing sees patched pointer; default still sees base
        let shadow = reg.resolve_overlay(Some("cand-1")).unwrap();
        assert_eq!(shadow.expert_ptr(10, 200), Some(0xDEAD_BEEF));
        assert_ne!(shadow.uid(), 0);
        assert_ne!(
            reg.resolve_overlay(None).unwrap().expert_ptr(10, 200),
            Some(0xDEAD_BEEF)
        );

        // Promote swaps default atomically; pin protects unload
        reg.promote(info.id).unwrap();
        assert_eq!(
            reg.resolve_overlay(None).unwrap().expert_ptr(10, 200),
            Some(0xDEAD_BEEF)
        );
        reg.pin(info.id, "eval-job").unwrap();
        assert!(reg.unload(info.id).is_err());
        assert!(reg.unpin(info.id, "eval-job"));

        // Rollback + unload
        reg.rollback_to_base();
        assert_eq!(reg.resolve_overlay(None).unwrap().id(), BASE_OVERLAY_ID);
        assert!(reg.unload(info.id).unwrap());
    }
}
