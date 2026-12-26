//! Dense LoRA RSI Overlay Codec (`BARBRSI3`) and Registry for `muse_glimmer`.
//!
//! Enables zero-restart live mounting, shadow A/B routing (`X-Barbatos-Overlay`),
//! atomic promotion, rollback to base (`overlay_id = 0`), pinning, and refcounted
//! VRAM reclamation of dense FP16/BF16 LoRA `(A, B)` adapter pairs targeting
//! Muse Glimmer projections (`qkvg_proj`, `o_proj`, `gate_up_proj`, `ffn_down`,
//! and split sub-projections).

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use anyhow::{anyhow, bail, ensure, Context, Result};
use barbatos_cuda_sys::{CudaStream, DeviceBuf};
use parking_lot::{Mutex, RwLock};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::bundle::MAX_BUNDLE_TOTAL_BYTES;
use crate::quant::{f16_bits_to_f32, f32_to_f16_bits};
use crate::registry::ExpertAllocation;

/// Magic bytes for `BARBRSI3` dense LoRA binary bundles.
pub const BARBATOS_RSI3_MAGIC: &[u8; 8] = b"BARBRSI3";
/// Current `BARBRSI3` format version.
pub const BARBATOS_RSI3_VERSION: u32 = 3;
/// Expected target architecture in `BARBRSI3` manifests.
pub const GLIMMER_ARCH: &str = "muse_glimmer";
/// Reserved base-model overlay ID (`0`).
pub const BASE_DENSE_OVERLAY_ID: u64 = 0;
/// Maximum supported LoRA rank for bounded scratch preallocation.
pub const MAX_DENSE_LORA_RANK: u16 = 256;
/// Maximum simultaneously mounted non-base dense overlays.
pub const MAX_ACTIVE_DENSE_OVERLAYS: usize = 16;

const MAX_MANIFEST_JSON_BYTES: usize = 16 * 1024 * 1024;
const MAX_GLIMMER_LAYERS: u16 = 256;

/// Element storage dtype of LoRA `(A, B)` matrices in `BARBRSI3`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DenseLoraDtype {
    F16,
    Bf16,
}

impl DenseLoraDtype {
    pub const fn byte_size(self) -> usize {
        2
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
        }
    }

    pub const fn to_code(self) -> u8 {
        match self {
            Self::F16 => 1,
            Self::Bf16 => 2,
        }
    }

    pub fn from_code(code: u8) -> Result<Self> {
        match code {
            1 => Ok(Self::F16),
            2 => Ok(Self::Bf16),
            other => bail!("unknown BARBRSI3 dtype code {other}"),
        }
    }
}

/// Target dense projection inside a `muse_glimmer` transformer layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DenseLoraTarget {
    QkvgProj,
    QProj,
    KProj,
    VProj,
    AttnGateProj,
    OProj,
    GateUpProj,
    FfnGateProj,
    FfnUpProj,
    FfnDown,
}

impl DenseLoraTarget {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::QkvgProj => "qkvg_proj",
            Self::QProj => "q_proj",
            Self::KProj => "k_proj",
            Self::VProj => "v_proj",
            Self::AttnGateProj => "attn_gate_proj",
            Self::OProj => "o_proj",
            Self::GateUpProj => "gate_up_proj",
            Self::FfnGateProj => "ffn_gate_proj",
            Self::FfnUpProj => "ffn_up_proj",
            Self::FfnDown => "ffn_down",
        }
    }

    pub fn from_name(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "qkvg_proj" => Ok(Self::QkvgProj),
            "q_proj" => Ok(Self::QProj),
            "k_proj" => Ok(Self::KProj),
            "v_proj" => Ok(Self::VProj),
            "attn_gate_proj" => Ok(Self::AttnGateProj),
            "o_proj" => Ok(Self::OProj),
            "gate_up_proj" => Ok(Self::GateUpProj),
            "ffn_gate_proj" | "gate_proj" => Ok(Self::FfnGateProj),
            "ffn_up_proj" | "up_proj" => Ok(Self::FfnUpProj),
            "ffn_down" | "down_proj" => Ok(Self::FfnDown),
            other => bail!("unsupported BARBRSI3 target projection '{other}'"),
        }
    }

    /// Expected `(in_dim, out_dim)` for stock or custom Glimmer dimensions.
    pub const fn expected_dims(
        self,
        n_embd: usize,
        n_ff: usize,
        q_dim: usize,
        kv_dim: usize,
    ) -> (usize, usize) {
        match self {
            Self::QkvgProj => (n_embd, q_dim + 2 * kv_dim + q_dim),
            Self::QProj => (n_embd, q_dim),
            Self::KProj => (n_embd, kv_dim),
            Self::VProj => (n_embd, kv_dim),
            Self::AttnGateProj => (n_embd, q_dim),
            Self::OProj => (q_dim, n_embd),
            Self::GateUpProj => (n_embd, 2 * n_ff),
            Self::FfnGateProj => (n_embd, n_ff),
            Self::FfnUpProj => (n_embd, n_ff),
            Self::FfnDown => (n_ff, n_embd),
        }
    }
}

fn default_barbrsi3_version() -> u32 {
    BARBATOS_RSI3_VERSION
}

/// Per-(layer, target) entry inside a `BARBRSI3` JSON manifest.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DenseLoraManifestEntry {
    pub layer: u16,
    pub target: DenseLoraTarget,
    pub in_dim: u32,
    pub out_dim: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rank: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dtype: Option<DenseLoraDtype>,
    /// Hex SHA-256 digest of `a_bytes || b_bytes`.
    pub sha256: String,
}

/// `BARBRSI3` header manifest describing architecture, LoRA config, targets, and SHA-256 sums.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DenseLoraManifest {
    #[serde(default = "default_barbrsi3_version")]
    pub version: u32,
    pub arch: String,
    pub tag: String,
    pub rank: u16,
    pub alpha: f32,
    pub dtype: DenseLoraDtype,
    pub target_projections: Vec<DenseLoraTarget>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_layers: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_embd: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_ff: Option<u32>,
    /// Hex SHA-256 digest over the entire concatenated binary payload section.
    pub payload_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<serde_json::Value>,
    pub entries: Vec<DenseLoraManifestEntry>,
}

/// In-memory LoRA `(A, B)` pair for one `(layer, target)` projection.
///
/// Shapes (row-major little-endian FP16 or BF16):
/// - `A`: `[rank, in_dim]`
/// - `B`: `[out_dim, rank]`
///
/// Forward delta: `delta = (x @ A^T @ B^T) * (alpha / rank)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DenseLoraEntry {
    pub layer: u16,
    pub target: DenseLoraTarget,
    pub rank: u16,
    pub in_dim: usize,
    pub out_dim: usize,
    pub dtype: DenseLoraDtype,
    pub a_bytes: Vec<u8>,
    pub b_bytes: Vec<u8>,
}

impl DenseLoraEntry {
    pub fn expected_a_bytes(&self) -> usize {
        (self.rank as usize) * self.in_dim * self.dtype.byte_size()
    }

    pub fn expected_b_bytes(&self) -> usize {
        self.out_dim * (self.rank as usize) * self.dtype.byte_size()
    }

    pub fn sha256_hex(&self) -> String {
        let mut h = Sha256::new();
        h.update(&self.a_bytes);
        h.update(&self.b_bytes);
        hex_lower(&h.finalize())
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.layer < MAX_GLIMMER_LAYERS,
            "BARBRSI3 entry layer {} out of range 0..{MAX_GLIMMER_LAYERS}",
            self.layer
        );
        ensure!(
            self.rank >= 1 && self.rank <= MAX_DENSE_LORA_RANK,
            "BARBRSI3 entry rank {} out of range 1..={MAX_DENSE_LORA_RANK}",
            self.rank
        );
        ensure!(
            self.in_dim > 0 && self.out_dim > 0,
            "BARBRSI3 entry (L{} {:?}) has zero dimension ({}x{})",
            self.layer,
            self.target,
            self.in_dim,
            self.out_dim
        );
        ensure!(
            self.a_bytes.len() == self.expected_a_bytes(),
            "BARBRSI3 entry (L{} {:?}) A bytes {} != expected {}",
            self.layer,
            self.target,
            self.a_bytes.len(),
            self.expected_a_bytes()
        );
        ensure!(
            self.b_bytes.len() == self.expected_b_bytes(),
            "BARBRSI3 entry (L{} {:?}) B bytes {} != expected {}",
            self.layer,
            self.target,
            self.b_bytes.len(),
            self.expected_b_bytes()
        );
        Ok(())
    }
}

/// Complete decoded `BARBRSI3` dense LoRA overlay bundle.
#[derive(Debug, Clone, PartialEq)]
pub struct DenseLoraBundle {
    pub arch: String,
    pub tag: String,
    pub rank: u16,
    pub alpha: f32,
    pub dtype: DenseLoraDtype,
    pub target_projections: Vec<DenseLoraTarget>,
    pub num_layers: Option<u16>,
    pub n_embd: Option<u32>,
    pub n_ff: Option<u32>,
    pub metadata: Option<serde_json::Value>,
    pub entries: Vec<DenseLoraEntry>,
}

impl DenseLoraBundle {
    pub fn new(
        tag: impl Into<String>,
        rank: u16,
        alpha: f32,
        dtype: DenseLoraDtype,
        target_projections: Vec<DenseLoraTarget>,
        entries: Vec<DenseLoraEntry>,
    ) -> Self {
        Self {
            arch: GLIMMER_ARCH.to_string(),
            tag: tag.into(),
            rank,
            alpha,
            dtype,
            target_projections,
            num_layers: None,
            n_embd: None,
            n_ff: None,
            metadata: None,
            entries,
        }
    }

    pub fn with_geometry(mut self, num_layers: u16, n_embd: u32, n_ff: u32) -> Self {
        self.num_layers = Some(num_layers);
        self.n_embd = Some(n_embd);
        self.n_ff = Some(n_ff);
        self
    }

    pub fn with_metadata(mut self, metadata: serde_json::Value) -> Self {
        self.metadata = Some(metadata);
        self
    }

    /// Global LoRA scale factor `alpha / rank`.
    #[inline]
    pub fn scale(&self) -> f32 {
        if self.rank == 0 {
            0.0
        } else {
            self.alpha / (self.rank as f32)
        }
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.arch == GLIMMER_ARCH,
            "BARBRSI3 unsupported arch '{}' (expected '{GLIMMER_ARCH}')",
            self.arch
        );
        ensure!(
            !self.tag.trim().is_empty(),
            "BARBRSI3 tag must not be empty"
        );
        ensure!(
            self.tag != "base",
            "BARBRSI3 tag 'base' is reserved for overlay_id=0"
        );
        ensure!(
            self.rank >= 1 && self.rank <= MAX_DENSE_LORA_RANK,
            "BARBRSI3 rank {} out of range 1..={MAX_DENSE_LORA_RANK}",
            self.rank
        );
        ensure!(
            self.alpha.is_finite(),
            "BARBRSI3 alpha {} must be finite",
            self.alpha
        );
        ensure!(
            !self.target_projections.is_empty(),
            "BARBRSI3 target_projections must not be empty"
        );
        let declared: HashSet<DenseLoraTarget> = self.target_projections.iter().copied().collect();
        let mut seen: HashSet<(u16, DenseLoraTarget)> = HashSet::with_capacity(self.entries.len());
        let mut total_bytes: u64 = 0;
        for (idx, e) in self.entries.iter().enumerate() {
            e.validate()
                .with_context(|| format!("validating BARBRSI3 entry {idx}"))?;
            ensure!(
                declared.contains(&e.target),
                "BARBRSI3 entry {idx} target {:?} is not in target_projections",
                e.target
            );
            if let Some(nl) = self.num_layers {
                ensure!(
                    e.layer < nl,
                    "BARBRSI3 entry {idx} layer {} >= num_layers {nl}",
                    e.layer
                );
            }
            if !seen.insert((e.layer, e.target)) {
                bail!(
                    "BARBRSI3 duplicate entry for (layer {}, {:?})",
                    e.layer,
                    e.target
                );
            }
            total_bytes = total_bytes
                .checked_add((e.a_bytes.len() + e.b_bytes.len()) as u64)
                .ok_or_else(|| anyhow!("BARBRSI3 payload byte count overflow"))?;
            ensure!(
                total_bytes <= MAX_BUNDLE_TOTAL_BYTES,
                "BARBRSI3 payload exceeds 2 GiB cap"
            );
        }
        Ok(())
    }

    /// Validate every entry in this bundle against active Glimmer model dimensions.
    pub fn validate_against_dims(
        &self,
        n_layers: usize,
        hidden_size: usize,
        q_dim: usize,
        kv_dim: usize,
        intermediate_size: usize,
        max_rank: usize,
    ) -> Result<()> {
        self.validate()?;
        ensure!(
            (self.rank as usize) >= 1 && (self.rank as usize) <= max_rank,
            "BARBRSI3 rank {} exceeds max_rank {max_rank}",
            self.rank
        );
        if let Some(nl) = self.num_layers {
            ensure!(
                (nl as usize) <= n_layers,
                "BARBRSI3 header num_layers {nl} exceeds model n_layers {n_layers}"
            );
        }
        if let Some(he) = self.n_embd {
            ensure!(
                (he as usize) == hidden_size,
                "BARBRSI3 header n_embd {he} != model hidden_size {hidden_size}"
            );
        }
        if let Some(nf) = self.n_ff {
            ensure!(
                (nf as usize) == intermediate_size,
                "BARBRSI3 header n_ff {nf} != model intermediate_size {intermediate_size}"
            );
        }
        for (idx, e) in self.entries.iter().enumerate() {
            ensure!(
                (e.layer as usize) < n_layers,
                "BARBRSI3 entry {idx} layer {} >= model n_layers {n_layers}",
                e.layer
            );
            ensure!(
                (e.rank as usize) >= 1 && (e.rank as usize) <= max_rank,
                "BARBRSI3 entry {idx} (L{} {:?}) rank {} exceeds max_rank {max_rank}",
                e.layer,
                e.target,
                e.rank
            );
            let (exp_in, exp_out) =
                e.target
                    .expected_dims(hidden_size, intermediate_size, q_dim, kv_dim);
            ensure!(
                e.in_dim == exp_in && e.out_dim == exp_out,
                "BARBRSI3 entry {idx} (L{} {:?}) dims ({}, {}) != expected ({exp_in}, {exp_out})",
                e.layer,
                e.target,
                e.in_dim,
                e.out_dim
            );
        }
        Ok(())
    }

    /// Build the canonical SHA-256-verified [`DenseLoraManifest`] for this bundle.
    pub fn build_manifest(&self) -> Result<DenseLoraManifest> {
        self.validate()?;
        let mut payload_hasher = Sha256::new();
        let mut manifest_entries = Vec::with_capacity(self.entries.len());
        for e in &self.entries {
            payload_hasher.update(&e.a_bytes);
            payload_hasher.update(&e.b_bytes);
            manifest_entries.push(DenseLoraManifestEntry {
                layer: e.layer,
                target: e.target,
                in_dim: e.in_dim as u32,
                out_dim: e.out_dim as u32,
                rank: if e.rank != self.rank {
                    Some(e.rank)
                } else {
                    None
                },
                dtype: if e.dtype != self.dtype {
                    Some(e.dtype)
                } else {
                    None
                },
                sha256: e.sha256_hex(),
            });
        }
        Ok(DenseLoraManifest {
            version: BARBATOS_RSI3_VERSION,
            arch: self.arch.clone(),
            tag: self.tag.clone(),
            rank: self.rank,
            alpha: self.alpha,
            dtype: self.dtype,
            target_projections: self.target_projections.clone(),
            num_layers: self.num_layers,
            n_embd: self.n_embd,
            n_ff: self.n_ff,
            payload_sha256: hex_lower(&payload_hasher.finalize()),
            metadata: self.metadata.clone(),
            entries: manifest_entries,
        })
    }

    pub fn save_binary(&self, path: impl AsRef<Path>) -> Result<()> {
        let file = File::create(path.as_ref())
            .with_context(|| format!("creating BARBRSI3 bundle {}", path.as_ref().display()))?;
        let mut w = BufWriter::new(file);
        self.write_binary(&mut w)?;
        w.flush()?;
        Ok(())
    }

    pub fn write_binary<W: Write>(&self, w: &mut W) -> Result<()> {
        let manifest = self.build_manifest()?;
        let manifest_bytes = serde_json::to_vec(&manifest)?;
        ensure!(
            manifest_bytes.len() <= MAX_MANIFEST_JSON_BYTES,
            "BARBRSI3 manifest JSON exceeds 16 MiB cap"
        );
        w.write_all(BARBATOS_RSI3_MAGIC)?;
        w.write_all(&BARBATOS_RSI3_VERSION.to_le_bytes())?;
        w.write_all(&0u32.to_le_bytes())?; // flags
        w.write_all(&(manifest_bytes.len() as u32).to_le_bytes())?;
        w.write_all(&manifest_bytes)?;
        for e in &self.entries {
            w.write_all(&e.a_bytes)?;
            w.write_all(&e.b_bytes)?;
        }
        Ok(())
    }

    pub fn to_binary_bytes(&self) -> Result<Vec<u8>> {
        let mut buf = Vec::new();
        self.write_binary(&mut buf)?;
        Ok(buf)
    }

    pub fn load_binary(path: impl AsRef<Path>) -> Result<Self> {
        let file = File::open(path.as_ref())
            .with_context(|| format!("opening BARBRSI3 bundle {}", path.as_ref().display()))?;
        let mut r = BufReader::new(file);
        Self::from_binary_reader(&mut r)
    }

    pub fn from_binary_bytes(bytes: &[u8]) -> Result<Self> {
        let mut cur = std::io::Cursor::new(bytes);
        Self::from_binary_reader(&mut cur)
    }

    pub fn from_binary_reader<R: Read>(r: &mut R) -> Result<Self> {
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).context("reading BARBRSI3 magic")?;
        ensure!(
            &magic == BARBATOS_RSI3_MAGIC,
            "invalid BARBRSI3 magic: expected {:?}, got {:?}",
            BARBATOS_RSI3_MAGIC,
            magic
        );
        let version = read_u32_le(r)?;
        ensure!(
            version == BARBATOS_RSI3_VERSION,
            "unsupported BARBRSI3 version {version} (expected {BARBATOS_RSI3_VERSION})"
        );
        let flags = read_u32_le(r)?;
        ensure!(flags == 0, "unsupported BARBRSI3 flags 0x{flags:08X}");

        let manifest_len = read_u32_le(r)? as usize;
        ensure!(
            manifest_len > 0 && manifest_len <= MAX_MANIFEST_JSON_BYTES,
            "invalid BARBRSI3 manifest_len {manifest_len}"
        );
        let mut manifest_buf = vec![0u8; manifest_len];
        r.read_exact(&mut manifest_buf)
            .context("reading BARBRSI3 manifest JSON")?;
        let manifest: DenseLoraManifest =
            serde_json::from_slice(&manifest_buf).context("parsing BARBRSI3 manifest JSON")?;

        ensure!(
            manifest.version == BARBATOS_RSI3_VERSION,
            "manifest version {} != {BARBATOS_RSI3_VERSION}",
            manifest.version
        );
        ensure!(
            manifest.arch == GLIMMER_ARCH,
            "BARBRSI3 unsupported arch '{}' (expected '{GLIMMER_ARCH}')",
            manifest.arch
        );
        ensure!(
            !manifest.tag.trim().is_empty() && manifest.tag != "base",
            "invalid BARBRSI3 tag '{}'",
            manifest.tag
        );
        ensure!(
            manifest.rank >= 1 && manifest.rank <= MAX_DENSE_LORA_RANK,
            "BARBRSI3 manifest rank {} out of bounds",
            manifest.rank
        );
        ensure!(manifest.alpha.is_finite(), "BARBRSI3 alpha must be finite");
        ensure!(
            !manifest.target_projections.is_empty(),
            "BARBRSI3 manifest target_projections must not be empty"
        );
        let declared: HashSet<DenseLoraTarget> =
            manifest.target_projections.iter().copied().collect();

        let mut payload_hasher = Sha256::new();
        let mut entries = Vec::with_capacity(manifest.entries.len());
        let mut seen = HashSet::with_capacity(manifest.entries.len());
        let mut total_bytes: u64 = 0;

        for (idx, me) in manifest.entries.iter().enumerate() {
            ensure!(
                me.layer < MAX_GLIMMER_LAYERS,
                "BARBRSI3 entry {idx} layer {} out of range",
                me.layer
            );
            ensure!(
                declared.contains(&me.target),
                "BARBRSI3 entry {idx} target {:?} not declared in target_projections",
                me.target
            );
            if !seen.insert((me.layer, me.target)) {
                bail!("BARBRSI3 duplicate entry (L{}, {:?})", me.layer, me.target);
            }
            let rank = me.rank.unwrap_or(manifest.rank);
            let dtype = me.dtype.unwrap_or(manifest.dtype);
            ensure!(
                (1..=MAX_DENSE_LORA_RANK).contains(&rank),
                "BARBRSI3 entry {idx} rank {rank} out of bounds"
            );
            ensure!(
                me.in_dim > 0 && me.out_dim > 0,
                "BARBRSI3 entry {idx} has zero dimension"
            );
            let a_len = (rank as usize)
                .checked_mul(me.in_dim as usize)
                .and_then(|n| n.checked_mul(dtype.byte_size()))
                .ok_or_else(|| anyhow!("BARBRSI3 entry {idx} A size overflow"))?;
            let b_len = (me.out_dim as usize)
                .checked_mul(rank as usize)
                .and_then(|n| n.checked_mul(dtype.byte_size()))
                .ok_or_else(|| anyhow!("BARBRSI3 entry {idx} B size overflow"))?;
            total_bytes = total_bytes
                .checked_add((a_len + b_len) as u64)
                .ok_or_else(|| anyhow!("BARBRSI3 total payload overflow"))?;
            ensure!(
                total_bytes <= MAX_BUNDLE_TOTAL_BYTES,
                "BARBRSI3 payload exceeds 2 GiB cap"
            );

            let mut a_bytes = vec![0u8; a_len];
            let mut b_bytes = vec![0u8; b_len];
            r.read_exact(&mut a_bytes)
                .with_context(|| format!("reading BARBRSI3 entry {idx} A matrix"))?;
            r.read_exact(&mut b_bytes)
                .with_context(|| format!("reading BARBRSI3 entry {idx} B matrix"))?;

            payload_hasher.update(&a_bytes);
            payload_hasher.update(&b_bytes);

            let mut entry_hasher = Sha256::new();
            entry_hasher.update(&a_bytes);
            entry_hasher.update(&b_bytes);
            let got_entry_sha = hex_lower(&entry_hasher.finalize());
            ensure!(
                got_entry_sha.eq_ignore_ascii_case(&me.sha256),
                "BARBRSI3 entry {idx} (L{} {:?}) SHA-256 mismatch: expected {}, got {}",
                me.layer,
                me.target,
                me.sha256,
                got_entry_sha
            );

            entries.push(DenseLoraEntry {
                layer: me.layer,
                target: me.target,
                rank,
                in_dim: me.in_dim as usize,
                out_dim: me.out_dim as usize,
                dtype,
                a_bytes,
                b_bytes,
            });
        }

        let got_payload_sha = hex_lower(&payload_hasher.finalize());
        ensure!(
            got_payload_sha.eq_ignore_ascii_case(&manifest.payload_sha256),
            "BARBRSI3 payload SHA-256 mismatch: expected {}, got {}",
            manifest.payload_sha256,
            got_payload_sha
        );

        let bundle = Self {
            arch: manifest.arch,
            tag: manifest.tag,
            rank: manifest.rank,
            alpha: manifest.alpha,
            dtype: manifest.dtype,
            target_projections: manifest.target_projections,
            num_layers: manifest.num_layers,
            n_embd: manifest.n_embd,
            n_ff: manifest.n_ff,
            metadata: manifest.metadata,
            entries,
        };
        bundle.validate()?;
        Ok(bundle)
    }
}

/// Detect whether a file starts with `BARBRSI3` magic bytes.
pub fn is_barbrsi3_file(path: impl AsRef<Path>) -> bool {
    let Ok(mut f) = File::open(path.as_ref()) else {
        return false;
    };
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic).is_ok() && &magic == BARBATOS_RSI3_MAGIC
}

// ---------------------------------------------------------------------------
// FP16 / BF16 conversion and CPU reference LoRA math
// ---------------------------------------------------------------------------

#[inline]
pub fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
pub fn f32_to_bf16_bits(val: f32) -> u16 {
    if val.is_nan() {
        return 0x7FC0;
    }
    let bits = val.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

/// Decode row-major little-endian FP16 or BF16 raw bytes into FP32 values.
pub fn decode_lora_matrix_to_f32(dtype: DenseLoraDtype, raw: &[u8]) -> Result<Vec<f32>> {
    ensure!(
        raw.len().is_multiple_of(2),
        "matrix byte length {} is not a multiple of 2",
        raw.len()
    );
    let mut out = Vec::with_capacity(raw.len() / 2);
    for ch in raw.as_chunks::<2>().0 {
        let bits = u16::from_le_bytes([ch[0], ch[1]]);
        let v = match dtype {
            DenseLoraDtype::F16 => f16_bits_to_f32(bits),
            DenseLoraDtype::Bf16 => bf16_bits_to_f32(bits),
        };
        out.push(v);
    }
    Ok(out)
}

/// Encode FP32 values into row-major little-endian FP16 or BF16 bytes.
pub fn encode_f32_to_lora_bytes(dtype: DenseLoraDtype, vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        let bits = match dtype {
            DenseLoraDtype::F16 => f32_to_f16_bits(v),
            DenseLoraDtype::Bf16 => f32_to_bf16_bits(v),
        };
        out.extend_from_slice(&bits.to_le_bytes());
    }
    out
}

/// Pure-CPU reference implementation of `out += (x @ A^T @ B^T) * scale`.
///
/// - `x`: `[rows, in_dim]` row-major FP32
/// - `a_raw`: `[rank, in_dim]` row-major `a_dtype`
/// - `b_raw`: `[out_dim, rank]` row-major `b_dtype`
/// - `out_inout`: `[rows, out_dim]` row-major FP32
#[allow(clippy::too_many_arguments)]
pub fn apply_dense_lora_delta_cpu(
    x: &[f32],
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    rank: usize,
    scale: f32,
    a_dtype: DenseLoraDtype,
    a_raw: &[u8],
    b_dtype: DenseLoraDtype,
    b_raw: &[u8],
    out_inout: &mut [f32],
) -> Result<()> {
    ensure!(rank >= 1, "rank must be >= 1");
    ensure!(x.len() == rows * in_dim, "x len mismatch");
    ensure!(out_inout.len() == rows * out_dim, "out len mismatch");
    ensure!(a_raw.len() == rank * in_dim * 2, "A bytes len mismatch");
    ensure!(b_raw.len() == out_dim * rank * 2, "B bytes len mismatch");
    if scale == 0.0 || rows == 0 {
        return Ok(());
    }
    let a = decode_lora_matrix_to_f32(a_dtype, a_raw)?;
    let b = decode_lora_matrix_to_f32(b_dtype, b_raw)?;
    let mut rank_tmp = vec![0.0f32; rows * rank];
    for r in 0..rows {
        let xr = &x[r * in_dim..(r + 1) * in_dim];
        for k in 0..rank {
            let ak = &a[k * in_dim..(k + 1) * in_dim];
            let mut acc = 0.0f32;
            for j in 0..in_dim {
                acc += xr[j] * ak[j];
            }
            rank_tmp[r * rank + k] = acc;
        }
    }
    for r in 0..rows {
        let tr = &rank_tmp[r * rank..(r + 1) * rank];
        let out_r = &mut out_inout[r * out_dim..(r + 1) * out_dim];
        for o in 0..out_dim {
            let bo = &b[o * rank..(o + 1) * rank];
            let mut acc = 0.0f32;
            for k in 0..rank {
                acc += tr[k] * (bo[k] * scale);
            }
            out_r[o] += acc;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// DenseOverlayRegistry (lock-free read snapshots, refcounted VRAM, A/B routing)
// ---------------------------------------------------------------------------

/// Uploaded GPU (or mock host) `(A, B_scaled)` matrix pair for one `(layer, target)`.
pub struct UploadedDenseLoraPair {
    pub a_device_addr: u64,
    pub a_bytes: usize,
    pub a_is_f32: bool,
    pub b_device_addr: u64,
    pub b_bytes: usize,
    pub b_is_f32: bool,
    pub backing: Vec<Box<dyn ExpertAllocation>>,
}

impl UploadedDenseLoraPair {
    /// Wrap real GPU `DeviceBuf`s for `A` and pre-scaled `B`.
    pub fn from_device_bufs(
        a_buf: DeviceBuf,
        a_is_f32: bool,
        b_buf: DeviceBuf,
        b_is_f32: bool,
    ) -> Self {
        let a_device_addr = a_buf.device_addr();
        let a_bytes = a_buf.bytes();
        let b_device_addr = b_buf.device_addr();
        let b_bytes = b_buf.bytes();
        Self {
            a_device_addr,
            a_bytes,
            a_is_f32,
            b_device_addr,
            b_bytes,
            b_is_f32,
            backing: vec![Box::new(a_buf), Box::new(b_buf)],
        }
    }

    /// Construct from mock host allocations for GPU-free unit tests.
    pub fn from_mock<T: Send + Sync + 'static>(
        a_addr: u64,
        a_bytes: usize,
        a_is_f32: bool,
        b_addr: u64,
        b_bytes: usize,
        b_is_f32: bool,
        backing: T,
    ) -> Self {
        Self {
            a_device_addr: a_addr,
            a_bytes,
            a_is_f32,
            b_device_addr: b_addr,
            b_bytes,
            b_is_f32,
            backing: vec![Box::new(backing)],
        }
    }
}

/// Resolved GPU matrix pointers and dimensions for one `(layer, target)` slot.
#[derive(Debug, Clone, Copy)]
pub struct DenseOverlayTargetSlot {
    pub layer: u16,
    pub target: DenseLoraTarget,
    pub rank: u16,
    pub in_dim: usize,
    pub out_dim: usize,
    pub scale: f32,
    pub a_device_addr: u64,
    pub a_is_f32: bool,
    pub b_device_addr: u64,
    pub b_is_f32: bool,
}

/// Immutable, reference-counted handle to a mounted dense LoRA overlay.
///
/// Holding `Arc<DenseOverlayHandle>` on active decode/prefill slots ensures
/// underlying GPU allocations remain valid even if the overlay is concurrently
/// rolled back or unloaded.
pub struct DenseOverlayHandle {
    id: u64,
    tag: String,
    arch: String,
    rank: u16,
    alpha: f32,
    scale: f32,
    target_projections: Vec<DenseLoraTarget>,
    targets: HashMap<(u16, DenseLoraTarget), DenseOverlayTargetSlot>,
    vram_bytes: usize,
    _allocations: Vec<Box<dyn ExpertAllocation>>,
}

impl std::fmt::Debug for DenseOverlayHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DenseOverlayHandle")
            .field("id", &self.id)
            .field("tag", &self.tag)
            .field("arch", &self.arch)
            .field("rank", &self.rank)
            .field("alpha", &self.alpha)
            .field("scale", &self.scale)
            .field("num_matrices", &self.targets.len())
            .field("vram_bytes", &self.vram_bytes)
            .finish()
    }
}

impl DenseOverlayHandle {
    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn tag(&self) -> &str {
        &self.tag
    }

    pub fn arch(&self) -> &str {
        &self.arch
    }

    pub fn rank(&self) -> u16 {
        self.rank
    }

    pub fn alpha(&self) -> f32 {
        self.alpha
    }

    pub fn scale(&self) -> f32 {
        self.scale
    }

    pub fn target_projections(&self) -> &[DenseLoraTarget] {
        &self.target_projections
    }

    pub fn num_matrices(&self) -> usize {
        self.targets.len()
    }

    pub fn vram_bytes(&self) -> usize {
        self.vram_bytes
    }

    #[inline]
    pub fn target_slot(
        &self,
        layer: usize,
        target: DenseLoraTarget,
    ) -> Option<&DenseOverlayTargetSlot> {
        let layer_u16 = u16::try_from(layer).ok()?;
        self.targets.get(&(layer_u16, target))
    }

    #[inline]
    pub fn has_layer_target(&self, layer: usize, target: DenseLoraTarget) -> bool {
        self.target_slot(layer, target).is_some()
    }

    /// Validate every mounted slot in this handle against active Glimmer model dimensions.
    pub fn validate_against_dims(
        &self,
        n_layers: usize,
        hidden_size: usize,
        q_dim: usize,
        kv_dim: usize,
        intermediate_size: usize,
        max_rank: usize,
    ) -> Result<()> {
        ensure!(
            (self.rank as usize) <= max_rank,
            "dense overlay '{}' (id={}) rank {} exceeds max_rank {max_rank}",
            self.tag,
            self.id,
            self.rank
        );
        for (&(layer, target), slot) in &self.targets {
            ensure!(
                (layer as usize) < n_layers && (slot.layer as usize) < n_layers,
                "dense overlay '{}' (id={}) target (L{}, {:?}) layer >= model n_layers {n_layers}",
                self.tag,
                self.id,
                slot.layer,
                target
            );
            ensure!(
                (slot.rank as usize) >= 1 && (slot.rank as usize) <= max_rank,
                "dense overlay '{}' (id={}) target (L{}, {:?}) rank {} exceeds max_rank {max_rank}",
                self.tag,
                self.id,
                slot.layer,
                target,
                slot.rank
            );
            let (exp_in, exp_out) =
                target.expected_dims(hidden_size, intermediate_size, q_dim, kv_dim);
            ensure!(
                slot.in_dim == exp_in && slot.out_dim == exp_out,
                "dense overlay '{}' (id={}) target (L{}, {:?}) dims ({}, {}) != expected ({exp_in}, {exp_out})",
                self.tag,
                self.id,
                slot.layer,
                target,
                slot.in_dim,
                slot.out_dim
            );
        }
        Ok(())
    }
}

/// Public overlay metadata snapshot for `/v1/rsi/overlays` and `/v1/telemetry`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DenseOverlayInfo {
    pub id: u64,
    pub tag: String,
    pub arch: String,
    pub rank: u16,
    pub alpha: f32,
    pub scale: f32,
    pub target_projections: Vec<DenseLoraTarget>,
    pub num_matrices: usize,
    pub active_default: bool,
    pub vram_bytes: usize,
    pub active_refs: usize,
    pub pinned_by: Vec<String>,
}

#[derive(Debug, Clone)]
struct DenseOverlayTable {
    active_default: u64,
    base: Arc<DenseOverlayHandle>,
    overlays: Vec<Arc<DenseOverlayHandle>>,
}

/// Thread-safe, lock-free-read dense LoRA overlay registry for `muse_glimmer`.
pub struct DenseOverlayRegistry {
    table: RwLock<Arc<DenseOverlayTable>>,
    write_lock: Mutex<()>,
    next_id: AtomicU64,
    pins: Mutex<HashMap<u64, HashSet<String>>>,
}

impl Default for DenseOverlayRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl DenseOverlayRegistry {
    pub fn new() -> Self {
        let base = Arc::new(DenseOverlayHandle {
            id: BASE_DENSE_OVERLAY_ID,
            tag: "base".to_string(),
            arch: GLIMMER_ARCH.to_string(),
            rank: 0,
            alpha: 0.0,
            scale: 0.0,
            target_projections: Vec::new(),
            targets: HashMap::new(),
            vram_bytes: 0,
            _allocations: Vec::new(),
        });
        let table = Arc::new(DenseOverlayTable {
            active_default: BASE_DENSE_OVERLAY_ID,
            base,
            overlays: Vec::with_capacity(MAX_ACTIVE_DENSE_OVERLAYS),
        });
        Self {
            table: RwLock::new(table),
            write_lock: Mutex::new(()),
            next_id: AtomicU64::new(1),
            pins: Mutex::new(HashMap::new()),
        }
    }

    /// Current default overlay ID (`0` = base model).
    #[inline]
    pub fn active_default_id(&self) -> u64 {
        self.table.read().active_default
    }

    /// Resolve the active default handle (`id = 0` or promoted overlay).
    #[inline]
    pub fn active_default_handle(&self) -> Arc<DenseOverlayHandle> {
        let snap = Arc::clone(&self.table.read());
        if snap.active_default == BASE_DENSE_OVERLAY_ID {
            return Arc::clone(&snap.base);
        }
        snap.overlays
            .iter()
            .find(|h| h.id == snap.active_default)
            .map(Arc::clone)
            .unwrap_or_else(|| Arc::clone(&snap.base))
    }

    /// Resolve either the active default (`None` / `Some("")`), `"base"` (`0`),
    /// or a mounted shadow overlay tag.
    pub fn resolve(&self, tag: Option<&str>) -> Result<Arc<DenseOverlayHandle>> {
        let snap = Arc::clone(&self.table.read());
        match tag.map(str::trim) {
            None | Some("") => {
                if snap.active_default == BASE_DENSE_OVERLAY_ID {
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
            Some(t) => snap
                .overlays
                .iter()
                .find(|h| h.tag == t)
                .map(Arc::clone)
                .ok_or_else(|| anyhow!("unknown muse_glimmer overlay tag '{t}'")),
        }
    }

    pub fn get_by_id(&self, id: u64) -> Option<Arc<DenseOverlayHandle>> {
        let snap = Arc::clone(&self.table.read());
        if id == BASE_DENSE_OVERLAY_ID {
            return Some(Arc::clone(&snap.base));
        }
        snap.overlays.iter().find(|h| h.id == id).map(Arc::clone)
    }

    pub fn get_by_tag(&self, tag: &str) -> Option<Arc<DenseOverlayHandle>> {
        let snap = Arc::clone(&self.table.read());
        if tag == "base" {
            return Some(Arc::clone(&snap.base));
        }
        snap.overlays.iter().find(|h| h.tag == tag).map(Arc::clone)
    }

    /// Load a validated [`DenseLoraBundle`] using a caller-supplied upload function.
    /// Newly mounted overlays start in **shadow** mode (not active default until [`Self::promote`]).
    pub fn load_bundle_with<F>(
        &self,
        bundle: DenseLoraBundle,
        mut upload_fn: F,
    ) -> Result<DenseOverlayInfo>
    where
        F: FnMut(&DenseLoraEntry, f32) -> Result<UploadedDenseLoraPair>,
    {
        bundle.validate()?;
        let _guard = self.write_lock.lock();
        let snap = Arc::clone(&self.table.read());
        ensure!(
            snap.overlays.len() < MAX_ACTIVE_DENSE_OVERLAYS,
            "dense overlay capacity full ({MAX_ACTIVE_DENSE_OVERLAYS} active)"
        );
        ensure!(
            !snap.overlays.iter().any(|h| h.tag == bundle.tag),
            "dense overlay tag '{}' is already mounted",
            bundle.tag
        );

        let scale = bundle.scale();
        let mut targets = HashMap::with_capacity(bundle.entries.len());
        let mut allocations: Vec<Box<dyn ExpertAllocation>> = Vec::new();
        let mut vram_bytes = 0usize;

        for entry in &bundle.entries {
            let uploaded = upload_fn(entry, scale).with_context(|| {
                format!(
                    "uploading BARBRSI3 entry (L{} {:?}) for tag '{}'",
                    entry.layer, entry.target, bundle.tag
                )
            })?;
            vram_bytes = vram_bytes
                .saturating_add(uploaded.a_bytes)
                .saturating_add(uploaded.b_bytes);
            allocations.extend(uploaded.backing);
            targets.insert(
                (entry.layer, entry.target),
                DenseOverlayTargetSlot {
                    layer: entry.layer,
                    target: entry.target,
                    rank: entry.rank,
                    in_dim: entry.in_dim,
                    out_dim: entry.out_dim,
                    scale,
                    a_device_addr: uploaded.a_device_addr,
                    a_is_f32: uploaded.a_is_f32,
                    b_device_addr: uploaded.b_device_addr,
                    b_is_f32: uploaded.b_is_f32,
                },
            );
        }

        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let handle = Arc::new(DenseOverlayHandle {
            id,
            tag: bundle.tag,
            arch: bundle.arch,
            rank: bundle.rank,
            alpha: bundle.alpha,
            scale,
            target_projections: bundle.target_projections,
            targets,
            vram_bytes,
            _allocations: allocations,
        });

        let mut next_overlays = snap.overlays.clone();
        next_overlays.push(Arc::clone(&handle));
        let next_table = Arc::new(DenseOverlayTable {
            active_default: snap.active_default,
            base: Arc::clone(&snap.base),
            overlays: next_overlays,
        });
        *self.table.write() = next_table;

        Ok(DenseOverlayInfo {
            id,
            tag: handle.tag.clone(),
            arch: handle.arch.clone(),
            rank: handle.rank,
            alpha: handle.alpha,
            scale: handle.scale,
            target_projections: handle.target_projections.clone(),
            num_matrices: handle.targets.len(),
            active_default: false,
            vram_bytes,
            active_refs: 0,
            pinned_by: Vec::new(),
        })
    }

    /// Mount a [`DenseLoraBundle`] using host-memory mock buffers (for CPU/server tests).
    pub fn load_bundle_mock(&self, bundle: DenseLoraBundle) -> Result<DenseOverlayInfo> {
        self.load_bundle_with(bundle, |entry, scale| {
            let a_f32 = decode_lora_matrix_to_f32(entry.dtype, &entry.a_bytes)?;
            let mut b_f32 = decode_lora_matrix_to_f32(entry.dtype, &entry.b_bytes)?;
            for v in &mut b_f32 {
                *v *= scale;
            }
            let a_boxed: Box<[f32]> = a_f32.into_boxed_slice();
            let b_boxed: Box<[f32]> = b_f32.into_boxed_slice();
            let a_addr = a_boxed.as_ptr() as u64;
            let a_bytes = a_boxed.len() * std::mem::size_of::<f32>();
            let b_addr = b_boxed.as_ptr() as u64;
            let b_bytes = b_boxed.len() * std::mem::size_of::<f32>();
            Ok(UploadedDenseLoraPair::from_mock(
                a_addr,
                a_bytes,
                true,
                b_addr,
                b_bytes,
                true,
                (a_boxed, b_boxed),
            ))
        })
    }

    /// Load a `BARBRSI3` binary file from disk using a caller-supplied upload function.
    pub fn load_from_path_with<F>(
        &self,
        path: impl AsRef<Path>,
        upload_fn: F,
    ) -> Result<DenseOverlayInfo>
    where
        F: FnMut(&DenseLoraEntry, f32) -> Result<UploadedDenseLoraPair>,
    {
        let bundle = DenseLoraBundle::load_binary(path)?;
        self.load_bundle_with(bundle, upload_fn)
    }

    /// Load a `BARBRSI3` binary file from disk and upload its `(A, B * scale)` matrices
    /// to CUDA device memory on `stream` after validating against explicit Glimmer geometry.
    #[allow(clippy::too_many_arguments)]
    pub fn load_from_path_gpu_for_dims(
        &self,
        path: impl AsRef<Path>,
        stream: &CudaStream,
        n_layers: usize,
        hidden_size: usize,
        q_dim: usize,
        kv_dim: usize,
        intermediate_size: usize,
        max_rank: usize,
    ) -> Result<DenseOverlayInfo> {
        let bundle = DenseLoraBundle::load_binary(path)?;
        bundle.validate_against_dims(
            n_layers,
            hidden_size,
            q_dim,
            kv_dim,
            intermediate_size,
            max_rank,
        )?;
        let info = self.load_bundle_with(bundle, |entry, scale| {
            // Keep host staging buffers alive until `stream.sync()` completes H2D DMA.
            let mut _a_f32_keepalive: Option<Vec<f32>> = None;
            let (a_dev, a_is_f32) = match entry.dtype {
                DenseLoraDtype::Bf16 => {
                    let mut buf = DeviceBuf::alloc(entry.a_bytes.len())?;
                    buf.copy_range_h2d_async(0, &entry.a_bytes, stream)?;
                    (buf, false)
                }
                DenseLoraDtype::F16 => {
                    let a_f32 = decode_lora_matrix_to_f32(DenseLoraDtype::F16, &entry.a_bytes)?;
                    let bytes_len = a_f32.len() * std::mem::size_of::<f32>();
                    let raw = unsafe {
                        std::slice::from_raw_parts(a_f32.as_ptr() as *const u8, bytes_len)
                    };
                    let mut buf = DeviceBuf::alloc(bytes_len)?;
                    buf.copy_range_h2d_async(0, raw, stream)?;
                    _a_f32_keepalive = Some(a_f32);
                    (buf, true)
                }
            };
            let mut b_f32 = decode_lora_matrix_to_f32(entry.dtype, &entry.b_bytes)?;
            for v in &mut b_f32 {
                *v *= scale;
            }
            let b_bytes_len = b_f32.len() * std::mem::size_of::<f32>();
            let b_raw =
                unsafe { std::slice::from_raw_parts(b_f32.as_ptr() as *const u8, b_bytes_len) };
            let mut b_dev = DeviceBuf::alloc(b_bytes_len)?;
            b_dev.copy_range_h2d_async(0, b_raw, stream)?;
            stream.sync()?;
            drop(_a_f32_keepalive);
            drop(b_f32);
            Ok(UploadedDenseLoraPair::from_device_bufs(
                a_dev, a_is_f32, b_dev, true,
            ))
        })?;
        Ok(info)
    }

    /// Load a `BARBRSI3` binary file from disk and upload its `(A, B * scale)` matrices
    /// to CUDA device memory on `stream` (validated against stock Muse-Glimmer-1.5-30B dims).
    pub fn load_from_path_gpu(
        &self,
        path: impl AsRef<Path>,
        stream: &CudaStream,
    ) -> Result<DenseOverlayInfo> {
        self.load_from_path_gpu_for_dims(
            path,
            stream,
            52,
            6656,
            4096,
            256,
            19968,
            MAX_DENSE_LORA_RANK as usize,
        )
    }

    /// Atomically promote a mounted overlay (`id`) — or `0` (base) — as the active default.
    pub fn promote(&self, id: u64) -> Result<()> {
        let _guard = self.write_lock.lock();
        let snap = Arc::clone(&self.table.read());
        if id != BASE_DENSE_OVERLAY_ID {
            ensure!(
                snap.overlays.iter().any(|h| h.id == id),
                "unknown dense overlay id {id}"
            );
        }
        let next_table = Arc::new(DenseOverlayTable {
            active_default: id,
            base: Arc::clone(&snap.base),
            overlays: snap.overlays.clone(),
        });
        *self.table.write() = next_table;
        Ok(())
    }

    /// Atomically roll back the active default to base (`overlay_id = 0`).
    /// Returns the previously active overlay ID.
    pub fn rollback(&self) -> u64 {
        let _guard = self.write_lock.lock();
        let snap = Arc::clone(&self.table.read());
        let prev = snap.active_default;
        if prev != BASE_DENSE_OVERLAY_ID {
            let next_table = Arc::new(DenseOverlayTable {
                active_default: BASE_DENSE_OVERLAY_ID,
                base: Arc::clone(&snap.base),
                overlays: snap.overlays.clone(),
            });
            *self.table.write() = next_table;
        }
        prev
    }

    /// Roll back a specific overlay `id` to base (`0`). Validates `id != 0` and
    /// that `id` is mounted; if `id` is currently active default, resets default to `0`.
    pub fn rollback_id(&self, id: u64) -> Result<u64> {
        ensure!(
            id != BASE_DENSE_OVERLAY_ID,
            "cannot roll back base overlay_id=0"
        );
        let _guard = self.write_lock.lock();
        let snap = Arc::clone(&self.table.read());
        ensure!(
            snap.overlays.iter().any(|h| h.id == id),
            "unknown dense overlay id {id}"
        );
        let prev = snap.active_default;
        if prev == id {
            let next_table = Arc::new(DenseOverlayTable {
                active_default: BASE_DENSE_OVERLAY_ID,
                base: Arc::clone(&snap.base),
                overlays: snap.overlays.clone(),
            });
            *self.table.write() = next_table;
        }
        Ok(prev)
    }

    /// Pin overlay `id` under `holder` to protect it from [`Self::unload`].
    pub fn pin(&self, id: u64, holder: &str) -> Result<()> {
        ensure!(id != BASE_DENSE_OVERLAY_ID, "cannot pin base overlay_id=0");
        let holder = holder.trim();
        ensure!(!holder.is_empty(), "pin holder must not be empty");
        let _guard = self.write_lock.lock();
        let snap = Arc::clone(&self.table.read());
        ensure!(
            snap.overlays.iter().any(|h| h.id == id),
            "unknown dense overlay id {id}"
        );
        self.pins
            .lock()
            .entry(id)
            .or_default()
            .insert(holder.to_string());
        Ok(())
    }

    /// Remove `holder` pin from overlay `id`. Returns `true` if the pin existed.
    pub fn unpin(&self, id: u64, holder: &str) -> bool {
        let holder = holder.trim();
        if id == BASE_DENSE_OVERLAY_ID || holder.is_empty() {
            return false;
        }
        let _guard = self.write_lock.lock();
        let mut pins = self.pins.lock();
        let removed = pins.get_mut(&id).map(|s| s.remove(holder)).unwrap_or(false);
        if pins.get(&id).is_some_and(|s| s.is_empty()) {
            pins.remove(&id);
        }
        removed
    }

    /// Unload a non-active, unpinned overlay. Any in-flight `Arc<DenseOverlayHandle>`
    /// keeps its underlying VRAM allocations alive until dropped.
    pub fn unload(&self, id: u64) -> Result<()> {
        ensure!(
            id != BASE_DENSE_OVERLAY_ID,
            "cannot unload base overlay_id=0"
        );
        let _guard = self.write_lock.lock();
        let snap = Arc::clone(&self.table.read());
        ensure!(
            snap.active_default != id,
            "cannot unload active default dense overlay id {id}; rollback first"
        );
        ensure!(
            snap.overlays.iter().any(|h| h.id == id),
            "unknown dense overlay id {id}"
        );
        if let Some(holders) = self.pins.lock().get(&id) {
            if !holders.is_empty() {
                bail!("cannot unload pinned dense overlay id {id}");
            }
        }
        let next_overlays: Vec<Arc<DenseOverlayHandle>> = snap
            .overlays
            .iter()
            .filter(|h| h.id != id)
            .map(Arc::clone)
            .collect();
        let next_table = Arc::new(DenseOverlayTable {
            active_default: snap.active_default,
            base: Arc::clone(&snap.base),
            overlays: next_overlays,
        });
        *self.table.write() = next_table;
        Ok(())
    }

    pub fn list_overlays(&self) -> Vec<DenseOverlayInfo> {
        let snap = Arc::clone(&self.table.read());
        let pins = self.pins.lock();
        let mut out = Vec::with_capacity(1 + snap.overlays.len());
        out.push(DenseOverlayInfo {
            id: BASE_DENSE_OVERLAY_ID,
            tag: "base".to_string(),
            arch: GLIMMER_ARCH.to_string(),
            rank: 0,
            alpha: 0.0,
            scale: 0.0,
            target_projections: Vec::new(),
            num_matrices: 0,
            active_default: snap.active_default == BASE_DENSE_OVERLAY_ID,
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
            out.push(DenseOverlayInfo {
                id: h.id,
                tag: h.tag.clone(),
                arch: h.arch.clone(),
                rank: h.rank,
                alpha: h.alpha,
                scale: h.scale,
                target_projections: h.target_projections.clone(),
                num_matrices: h.targets.len(),
                active_default: snap.active_default == h.id,
                vram_bytes: h.vram_bytes,
                active_refs: Arc::strong_count(h).saturating_sub(1),
                pinned_by,
            });
        }
        out
    }
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

fn read_u32_le<R: Read>(r: &mut R) -> Result<u32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_bundle(tag: &str, rank: u16, alpha: f32, dtype: DenseLoraDtype) -> DenseLoraBundle {
        let in_dim = 16usize;
        let out_dim = 12usize;
        let a_vals: Vec<f32> = (0..rank as usize * in_dim)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.125)
            .collect();
        let b_vals: Vec<f32> = (0..out_dim * rank as usize)
            .map(|i| ((i % 5) as f32 - 2.0) * 0.25)
            .collect();
        let a_bytes = encode_f32_to_lora_bytes(dtype, &a_vals);
        let b_bytes = encode_f32_to_lora_bytes(dtype, &b_vals);
        DenseLoraBundle::new(
            tag,
            rank,
            alpha,
            dtype,
            vec![
                DenseLoraTarget::QkvgProj,
                DenseLoraTarget::OProj,
                DenseLoraTarget::GateUpProj,
                DenseLoraTarget::FfnDown,
            ],
            vec![
                DenseLoraEntry {
                    layer: 0,
                    target: DenseLoraTarget::QkvgProj,
                    rank,
                    in_dim,
                    out_dim,
                    dtype,
                    a_bytes: a_bytes.clone(),
                    b_bytes: b_bytes.clone(),
                },
                DenseLoraEntry {
                    layer: 1,
                    target: DenseLoraTarget::OProj,
                    rank,
                    in_dim,
                    out_dim,
                    dtype,
                    a_bytes: a_bytes.clone(),
                    b_bytes: b_bytes.clone(),
                },
                DenseLoraEntry {
                    layer: 2,
                    target: DenseLoraTarget::GateUpProj,
                    rank,
                    in_dim,
                    out_dim,
                    dtype,
                    a_bytes: a_bytes.clone(),
                    b_bytes: b_bytes.clone(),
                },
                DenseLoraEntry {
                    layer: 3,
                    target: DenseLoraTarget::FfnDown,
                    rank,
                    in_dim,
                    out_dim,
                    dtype,
                    a_bytes,
                    b_bytes,
                },
            ],
        )
        .with_geometry(52, 6656, 19968)
    }

    #[test]
    fn barbrsi3_binary_codec_roundtrip_f16_and_bf16() {
        for dtype in [DenseLoraDtype::F16, DenseLoraDtype::Bf16] {
            let bundle = sample_bundle("glimmer-v1", 4, 8.0, dtype)
                .with_metadata(serde_json::json!({"step": 42}));
            let bytes = bundle.to_binary_bytes().unwrap();
            assert_eq!(&bytes[..8], BARBATOS_RSI3_MAGIC);
            let decoded = DenseLoraBundle::from_binary_bytes(&bytes).unwrap();
            assert_eq!(decoded, bundle);

            let tmp = std::env::temp_dir().join(format!(
                "test_barbrsi3_{}_{}.bin",
                dtype.as_str(),
                std::process::id()
            ));
            bundle.save_binary(&tmp).unwrap();
            assert!(is_barbrsi3_file(&tmp));
            let loaded = DenseLoraBundle::load_binary(&tmp).unwrap();
            assert_eq!(loaded, bundle);
            let _ = std::fs::remove_file(&tmp);
        }
    }

    #[test]
    fn barbrsi3_rejects_tampered_payload_wrong_arch_and_bad_rank() {
        let bundle = sample_bundle("tamper-test", 4, 8.0, DenseLoraDtype::Bf16);
        let mut bytes = bundle.to_binary_bytes().unwrap();
        // Flip the last payload byte -> SHA-256 check must catch it.
        let last = bytes.len() - 1;
        bytes[last] ^= 0xFF;
        assert!(DenseLoraBundle::from_binary_bytes(&bytes).is_err());

        // Wrong arch rejected.
        let mut bad_arch = sample_bundle("bad-arch", 4, 8.0, DenseLoraDtype::F16);
        bad_arch.arch = "qwen4".to_string();
        assert!(bad_arch.validate().is_err());

        // Reserved tag "base" rejected.
        let bad_tag = sample_bundle("base", 4, 8.0, DenseLoraDtype::F16);
        assert!(bad_tag.validate().is_err());

        // Rank 0 rejected.
        let bad_rank = sample_bundle("zero-rank", 0, 8.0, DenseLoraDtype::F16);
        assert!(bad_rank.validate().is_err());
    }

    #[test]
    fn dense_overlay_registry_lifecycle_shadow_promote_rollback_pin_unload() {
        let reg = DenseOverlayRegistry::new();
        assert_eq!(reg.active_default_id(), BASE_DENSE_OVERLAY_ID);
        assert_eq!(reg.resolve(None).unwrap().id(), 0);
        assert_eq!(reg.resolve(Some("base")).unwrap().id(), 0);

        let b1 = sample_bundle("cand-1", 4, 8.0, DenseLoraDtype::Bf16);
        let info1 = reg.load_bundle_mock(b1).unwrap();
        assert_eq!(info1.id, 1);
        assert!(!info1.active_default);
        assert_eq!(info1.num_matrices, 4);

        // Shadow route hits cand-1 while default stays 0 (base).
        assert_eq!(reg.active_default_id(), 0);
        assert_eq!(reg.resolve(None).unwrap().id(), 0);
        let shadow_h = reg.resolve(Some("cand-1")).unwrap();
        assert_eq!(shadow_h.id(), 1);
        assert!(shadow_h.has_layer_target(0, DenseLoraTarget::QkvgProj));
        assert!(!shadow_h.has_layer_target(0, DenseLoraTarget::OProj));

        // Promote cand-1 -> active default becomes 1.
        reg.promote(1).unwrap();
        assert_eq!(reg.active_default_id(), 1);
        assert_eq!(reg.resolve(None).unwrap().id(), 1);
        // Active overlay cannot be unloaded.
        assert!(reg.unload(1).is_err());

        // Pin protects against unload even after rollback.
        reg.pin(1, "eval-job-99").unwrap();
        assert_eq!(reg.rollback(), 1);
        assert_eq!(reg.active_default_id(), 0);
        assert!(reg.unload(1).is_err());

        // Hold an in-flight handle across unpin + unload.
        let inflight = reg.get_by_id(1).unwrap();
        assert!(reg.unpin(1, "eval-job-99"));
        reg.unload(1).unwrap();
        assert!(reg.get_by_id(1).is_none());
        assert_eq!(inflight.id(), 1);
        drop(inflight);

        // Base overlay (0) cannot be pinned, rolled back by id, or unloaded.
        assert!(reg.pin(0, "x").is_err());
        assert!(reg.unload(0).is_err());
        assert!(reg.rollback_id(0).is_err());
    }

    #[test]
    fn cpu_lora_delta_scale_zero_is_exact_identity_and_nonzero_matches_math() {
        let rows = 3usize;
        let in_dim = 4usize;
        let out_dim = 5usize;
        let rank = 2usize;
        let x: Vec<f32> = (0..rows * in_dim).map(|i| (i as f32) * 0.5 - 1.0).collect();
        let a_vals: Vec<f32> = (0..rank * in_dim)
            .map(|i| (i as f32 + 1.0) * 0.25)
            .collect();
        let b_vals: Vec<f32> = (0..out_dim * rank)
            .map(|i| (i as f32 - 2.0) * 0.5)
            .collect();
        let base_out: Vec<f32> = (0..rows * out_dim)
            .map(|i| (i as f32) * 0.1 - 0.3)
            .collect();

        for dtype in [DenseLoraDtype::F16, DenseLoraDtype::Bf16] {
            let a_raw = encode_f32_to_lora_bytes(dtype, &a_vals);
            let b_raw = encode_f32_to_lora_bytes(dtype, &b_vals);

            // scale = 0.0 -> bit-identical output.
            let mut out_zero = base_out.clone();
            apply_dense_lora_delta_cpu(
                &x,
                rows,
                in_dim,
                out_dim,
                rank,
                0.0,
                dtype,
                &a_raw,
                dtype,
                &b_raw,
                &mut out_zero,
            )
            .unwrap();
            assert_eq!(out_zero, base_out);

            // Non-zero scale -> matches exact decoded FP32 reference.
            let mut out_scaled = base_out.clone();
            let scale = 1.5f32;
            apply_dense_lora_delta_cpu(
                &x,
                rows,
                in_dim,
                out_dim,
                rank,
                scale,
                dtype,
                &a_raw,
                dtype,
                &b_raw,
                &mut out_scaled,
            )
            .unwrap();
            let a_dec = decode_lora_matrix_to_f32(dtype, &a_raw).unwrap();
            let b_dec = decode_lora_matrix_to_f32(dtype, &b_raw).unwrap();
            for r in 0..rows {
                for o in 0..out_dim {
                    let mut delta = 0.0f32;
                    for k in 0..rank {
                        let mut h = 0.0f32;
                        for j in 0..in_dim {
                            h += x[r * in_dim + j] * a_dec[k * in_dim + j];
                        }
                        delta += h * (b_dec[o * rank + k] * scale);
                    }
                    let expected = base_out[r * out_dim + o] + delta;
                    assert!((out_scaled[r * out_dim + o] - expected).abs() < 1e-5);
                }
            }
        }
    }

    #[test]
    fn validate_against_dims_rejects_mismatched_in_dim_out_dim_layer_and_rank() {
        let make_entry =
            |layer: u16, target: DenseLoraTarget, in_dim: usize, out_dim: usize, rank: u16| {
                DenseLoraEntry {
                    layer,
                    target,
                    rank,
                    dtype: DenseLoraDtype::Bf16,
                    in_dim,
                    out_dim,
                    a_bytes: vec![0u8; (rank as usize) * in_dim * 2],
                    b_bytes: vec![0u8; out_dim * (rank as usize) * 2],
                }
            };

        // Toy Glimmer dimensions: n_layers=4, hidden=16, q_dim=12, kv_dim=4, n_ff=32, max_rank=8.
        let valid = DenseLoraBundle::new(
            "valid-dims",
            4,
            8.0,
            DenseLoraDtype::Bf16,
            vec![DenseLoraTarget::KProj, DenseLoraTarget::OProj],
            vec![
                make_entry(0, DenseLoraTarget::KProj, 16, 4, 4),
                make_entry(3, DenseLoraTarget::OProj, 12, 16, 4),
            ],
        );
        assert!(valid.validate_against_dims(4, 16, 12, 4, 32, 8).is_ok());

        let reg = DenseOverlayRegistry::new();
        let info = reg.load_bundle_mock(valid.clone()).unwrap();
        let handle = reg.get_by_id(info.id).unwrap();
        assert!(handle.validate_against_dims(4, 16, 12, 4, 32, 8).is_ok());
        // Mounted handle must also reject smaller model dims!
        assert!(handle.validate_against_dims(3, 16, 12, 4, 32, 8).is_err());
        assert!(handle.validate_against_dims(4, 16, 12, 2, 32, 8).is_err());
        assert!(handle.validate_against_dims(4, 8, 12, 4, 32, 8).is_err());
        assert!(handle.validate_against_dims(4, 16, 12, 4, 32, 2).is_err());

        // Mismatched in_dim (e.g. crafted OProj with oversized in_dim)
        let bad_in = DenseLoraBundle::new(
            "bad-in",
            4,
            8.0,
            DenseLoraDtype::Bf16,
            vec![DenseLoraTarget::OProj],
            vec![make_entry(0, DenseLoraTarget::OProj, 99, 16, 4)],
        );
        assert!(bad_in.validate_against_dims(4, 16, 12, 4, 32, 8).is_err());

        // Mismatched out_dim (e.g. crafted KProj writing past scratch.k kv_dim=4)
        let bad_out = DenseLoraBundle::new(
            "bad-out",
            4,
            8.0,
            DenseLoraDtype::Bf16,
            vec![DenseLoraTarget::KProj],
            vec![make_entry(0, DenseLoraTarget::KProj, 16, 64, 4)],
        );
        assert!(bad_out.validate_against_dims(4, 16, 12, 4, 32, 8).is_err());

        // Out-of-bounds layer >= n_layers
        let bad_layer = DenseLoraBundle::new(
            "bad-layer",
            4,
            8.0,
            DenseLoraDtype::Bf16,
            vec![DenseLoraTarget::KProj],
            vec![make_entry(4, DenseLoraTarget::KProj, 16, 4, 4)],
        );
        assert!(bad_layer
            .validate_against_dims(4, 16, 12, 4, 32, 8)
            .is_err());

        // Rank exceeds active max_rank
        let bad_rank = DenseLoraBundle::new(
            "bad-rank",
            12,
            8.0,
            DenseLoraDtype::Bf16,
            vec![DenseLoraTarget::KProj],
            vec![make_entry(0, DenseLoraTarget::KProj, 16, 4, 12)],
        );
        assert!(bad_rank.validate_against_dims(4, 16, 12, 4, 32, 8).is_err());
    }
}
