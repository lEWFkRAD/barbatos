//! Surgical MoE Expert Delta Bundle loader and serializer.
//!
//! Supports two interoperable on-disk formats so Python RSI scripts can emit expert
//! overlays directly without repatching a 19 GiB `.basalt` container:
//!
//! 1. **Directory Manifest (`manifest.json` + raw `.bin` files)**:
//!    - Pre-quantized NVFP4 (`4,478,992` B for layers 0..=19) or Q8_0 (`8,460,288` B for
//!      layers 20..=23) blobs, OR raw FP32 payloads (single `[gate|up|down]` `.bin` or
//!      separate `gate_file`/`up_file`/`down_file` matrices) quantized automatically on load.
//! 2. **Single-file `BARBRSI1` binary bundle**:
//!    - Little-endian header (`magic = "BARBRSI1"`, `version = 1`, `flags = 0`,
//!      `tag_len`, `meta_len`, `num_patches`), followed by UTF-8 `tag`, optional JSON
//!      metadata, and `num_patches` records `{ layer: u16, expert: u16, format: u8,
//!      reserved: [u8; 3], byte_len: u64, payload: [u8; byte_len] }`.

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Component, Path, PathBuf};

use anyhow::{anyhow, bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::quant::{
    pack_f32_expert_for_layer, pack_nvfp4_expert_blob, pack_q8_0_expert_blob, EXPERTS_PER_LAYER,
    EXPERT_MATRIX_ELEMS, F32_EXPERT_BLOB_BYTES, NUM_LAYERS, NVFP4_EXPERT_BLOB_BYTES,
    NVFP4_LAYER_END, Q8_0_EXPERT_BLOB_BYTES,
};

/// Magic bytes for the single-file binary RSI delta bundle format.
pub const BARBATOS_RSI_MAGIC: &[u8; 8] = b"BARBRSI1";
/// Current `BARBRSI1` binary & manifest format version.
pub const BARBATOS_RSI_VERSION: u32 = 1;
/// Hard ceiling on total decoded payload bytes per bundle (2 GiB) to prevent OOM DoS.
pub const MAX_BUNDLE_TOTAL_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const MAX_MANIFEST_JSON_BYTES: u64 = 16 * 1024 * 1024;

/// Encoding format of an individual expert delta payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExpertFormat {
    /// Inkling 2 NVFP4 (`block_nvfp4` + 16-byte FP32 scale tail, `4,478,992` bytes, layers 0..=19).
    Nvfp4,
    /// Inkling 2 Q8_0 (`block_q8_0`, `8,460,288` bytes, layers 20..=23).
    #[serde(rename = "q8_0")]
    Q8_0,
    /// Uncompressed little-endian FP32 `[gate | up | down]` (`31,850,496` bytes),
    /// quantized to `Nvfp4` or `Q8_0` according to layer index when mounted.
    F32,
}

impl ExpertFormat {
    /// Expected quantized target format for a given Inkling 2 physical layer.
    pub fn target_for_layer(layer: usize) -> Result<Self> {
        ensure!(
            layer < NUM_LAYERS,
            "layer {layer} out of range 0..{NUM_LAYERS}"
        );
        if layer < NVFP4_LAYER_END {
            Ok(Self::Nvfp4)
        } else {
            Ok(Self::Q8_0)
        }
    }

    /// Expected payload byte size for one Inkling 2 expert in this format.
    pub const fn expected_blob_bytes(self) -> usize {
        match self {
            Self::Nvfp4 => NVFP4_EXPERT_BLOB_BYTES,
            Self::Q8_0 => Q8_0_EXPERT_BLOB_BYTES,
            Self::F32 => F32_EXPERT_BLOB_BYTES,
        }
    }

    /// Binary format tag byte used in `BARBRSI1`.
    pub const fn to_code(self) -> u8 {
        match self {
            Self::Nvfp4 => 1,
            Self::Q8_0 => 2,
            Self::F32 => 3,
        }
    }

    /// Parse binary format tag byte from `BARBRSI1`.
    pub fn from_code(code: u8) -> Result<Self> {
        match code {
            1 => Ok(Self::Nvfp4),
            2 => Ok(Self::Q8_0),
            3 => Ok(Self::F32),
            other => bail!("unknown BARBRSI1 expert format code: {other}"),
        }
    }

    /// File extension suffix used when saving manifest directories.
    pub const fn tag_str(self) -> &'static str {
        match self {
            Self::Nvfp4 => "nvfp4",
            Self::Q8_0 => "q8_0",
            Self::F32 => "f32",
        }
    }
}

/// One surgical expert replacement blob targeting `(layer, expert)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertPatch {
    pub layer: u16,
    pub expert: u16,
    pub format: ExpertFormat,
    pub data: Vec<u8>,
}

impl ExpertPatch {
    /// Create a new patch without enforcing full Inkling 2 payload size (useful in mock tests).
    pub fn new(layer: u16, expert: u16, format: ExpertFormat, data: Vec<u8>) -> Self {
        Self {
            layer,
            expert,
            format,
            data,
        }
    }

    /// Validate `(layer, expert)` bounds and format compatibility.
    /// When `check_exact_bytes` is true, enforces Inkling 2's exact blob sizes
    /// (`4,478,992` for NVFP4, `8,460,288` for Q8_0, `31,850,496` for F32).
    pub fn validate(&self, check_exact_bytes: bool) -> Result<()> {
        let layer = self.layer as usize;
        let expert = self.expert as usize;
        ensure!(
            layer < NUM_LAYERS,
            "patch layer {layer} out of range 0..{NUM_LAYERS}"
        );
        ensure!(
            expert < EXPERTS_PER_LAYER,
            "patch expert {expert} out of range 0..{EXPERTS_PER_LAYER}"
        );
        let expected_quant = ExpertFormat::target_for_layer(layer)?;
        if self.format != ExpertFormat::F32 && self.format != expected_quant {
            bail!(
                "layer {layer} expert {expert} requires {:?} (or F32), got {:?}",
                expected_quant,
                self.format
            );
        }
        if check_exact_bytes {
            let expected = self.format.expected_blob_bytes();
            ensure!(
                self.data.len() == expected,
                "layer {layer} expert {expert} ({:?}) expected {expected} bytes, got {}",
                self.format,
                self.data.len()
            );
        } else {
            ensure!(
                !self.data.is_empty(),
                "layer {layer} expert {expert} has empty payload"
            );
        }
        Ok(())
    }

    /// Convert an `F32` patch into its target pre-quantized format (`Nvfp4` or `Q8_0`),
    /// or validate an already pre-quantized patch.
    pub fn into_prequantized(self) -> Result<Self> {
        self.validate(true)?;
        match self.format {
            ExpertFormat::Nvfp4 | ExpertFormat::Q8_0 => Ok(self),
            ExpertFormat::F32 => {
                let layer = self.layer as usize;
                let target_fmt = ExpertFormat::target_for_layer(layer)?;
                let data = pack_f32_expert_for_layer(layer, &self.data)?;
                Ok(Self {
                    layer: self.layer,
                    expert: self.expert,
                    format: target_fmt,
                    data,
                })
            }
        }
    }
}

/// JSON schema for `manifest.json` in a Barbatos directory delta bundle.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeltaManifest {
    #[serde(default = "default_manifest_version")]
    pub version: u32,
    pub tag: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<serde_json::Value>,
    /// Optional hex SHA-256 digest over all patches (verified on load when present).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    pub patches: Vec<ManifestPatchEntry>,
}

fn default_manifest_version() -> u32 {
    BARBATOS_RSI_VERSION
}

/// One entry in `manifest.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManifestPatchEntry {
    pub layer: u16,
    pub expert: u16,
    pub format: ExpertFormat,
    /// Relative path to a single payload file (`NVFP4`, `Q8_0`, or concatenated FP32 `[gate|up|down]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    /// Optional separate FP32 `gate` matrix file (`[1152, 2304]` little-endian f32).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gate_file: Option<String>,
    /// Optional separate FP32 `up` matrix file (`[1152, 2304]` little-endian f32).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub up_file: Option<String>,
    /// Optional separate FP32 `down` matrix file (`[2304, 1152]` little-endian f32).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub down_file: Option<String>,
    /// Optional hex SHA-256 digest of this patch's payload bytes (verified on load when present).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
}

/// A collection of surgical MoE expert deltas ready to quantize and mount into an
/// [`crate::ExpertOverlayRegistry`].
#[derive(Debug, Clone, PartialEq)]
pub struct DeltaBundle {
    pub tag: String,
    pub metadata: Option<serde_json::Value>,
    pub patches: Vec<ExpertPatch>,
}

impl DeltaBundle {
    /// Construct a new in-memory bundle.
    pub fn new(tag: impl Into<String>, patches: Vec<ExpertPatch>) -> Self {
        Self {
            tag: tag.into(),
            metadata: None,
            patches,
        }
    }

    /// Attach optional JSON metadata (e.g. RSI run ID, training step, eval metrics).
    pub fn with_metadata(mut self, metadata: serde_json::Value) -> Self {
        self.metadata = Some(metadata);
        self
    }

    /// Validate tag, patch uniqueness, layer/expert bounds, and optionally exact Inkling 2 sizes.
    pub fn validate(&self, check_exact_bytes: bool) -> Result<()> {
        ensure!(
            !self.tag.trim().is_empty(),
            "DeltaBundle tag must not be empty"
        );
        ensure!(
            self.tag != "base",
            "DeltaBundle tag 'base' is reserved for OverlayId(0)"
        );
        let mut seen = HashSet::with_capacity(self.patches.len());
        for p in &self.patches {
            p.validate(check_exact_bytes)?;
            if !seen.insert((p.layer, p.expert)) {
                bail!(
                    "duplicate expert patch for (layer={}, expert={}) in bundle '{}'",
                    p.layer,
                    p.expert,
                    self.tag
                );
            }
        }
        Ok(())
    }

    /// Quantize any `F32` patches into `Nvfp4` (layers 0..=19) or `Q8_0` (layers 20..=23)
    /// and return the pre-quantized patches ready for GPU H2D upload.
    pub fn into_prequantized_patches(self) -> Result<Vec<ExpertPatch>> {
        self.validate(true)?;
        let mut out = Vec::with_capacity(self.patches.len());
        for patch in self.patches {
            out.push(patch.into_prequantized()?);
        }
        Ok(out)
    }

    /// Auto-detect and load a `DeltaBundle` from either:
    /// - a directory containing `manifest.json`,
    /// - a `.json` manifest file, or
    /// - a single-file `BARBRSI1` binary bundle.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if path.is_dir() {
            return Self::load_manifest(path.join("manifest.json"));
        }
        if path
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.eq_ignore_ascii_case("json"))
            .unwrap_or(false)
        {
            return Self::load_manifest(path);
        }
        Self::load_binary(path)
    }

    /// Compute a deterministic lowercase hex SHA-256 digest over all patches in this bundle.
    pub fn compute_bundle_sha256(&self) -> String {
        compute_patches_sha256(&self.patches)
    }

    /// Load a directory manifest bundle (`manifest.json` + referenced `.bin` files).
    pub fn load_manifest(manifest_path: impl AsRef<Path>) -> Result<Self> {
        let manifest_path = manifest_path.as_ref();
        let manifest_meta = fs::metadata(manifest_path)
            .with_context(|| format!("stat delta manifest {}", manifest_path.display()))?;
        ensure!(
            manifest_meta.is_file(),
            "delta manifest {} is not a regular file",
            manifest_path.display()
        );
        ensure!(
            manifest_meta.len() <= MAX_MANIFEST_JSON_BYTES,
            "delta manifest {} size {} exceeds {} byte limit",
            manifest_path.display(),
            manifest_meta.len(),
            MAX_MANIFEST_JSON_BYTES
        );
        let base_dir = manifest_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let raw = fs::read_to_string(manifest_path)
            .with_context(|| format!("reading delta manifest {}", manifest_path.display()))?;
        let manifest: DeltaManifest = serde_json::from_str(&raw)
            .with_context(|| format!("parsing delta manifest {}", manifest_path.display()))?;
        ensure!(
            manifest.version == BARBATOS_RSI_VERSION,
            "unsupported delta manifest version {} (expected {BARBATOS_RSI_VERSION})",
            manifest.version
        );
        ensure!(
            manifest.patches.len() <= NUM_LAYERS * EXPERTS_PER_LAYER,
            "delta manifest patch count {} exceeds total experts",
            manifest.patches.len()
        );

        let mut patches = Vec::with_capacity(manifest.patches.len());
        let mut seen = HashSet::with_capacity(manifest.patches.len());
        let mut total_bytes = 0u64;

        for entry in manifest.patches {
            let layer = entry.layer as usize;
            let expert = entry.expert as usize;
            ensure!(
                layer < NUM_LAYERS,
                "layer {layer} out of range 0..{NUM_LAYERS}"
            );
            ensure!(
                expert < EXPERTS_PER_LAYER,
                "expert {expert} out of range 0..{EXPERTS_PER_LAYER}"
            );
            let target_fmt = ExpertFormat::target_for_layer(layer)?;
            if entry.format != ExpertFormat::F32 && entry.format != target_fmt {
                bail!(
                    "layer {layer} expert {expert} requires {:?} (or F32), got {:?}",
                    target_fmt,
                    entry.format
                );
            }
            if !seen.insert((entry.layer, entry.expert)) {
                bail!(
                    "duplicate expert patch for (layer={}, expert={}) in manifest",
                    entry.layer,
                    entry.expert
                );
            }

            let (format, data) = if let Some(rel) = entry.file.as_deref() {
                let p = resolve_safe_relative(base_dir, rel)?;
                let expected = entry.format.expected_blob_bytes() as u64;
                let file_meta = fs::metadata(&p)
                    .with_context(|| format!("stat expert patch file {}", p.display()))?;
                ensure!(
                    file_meta.is_file(),
                    "expert patch file {} is not a regular file",
                    p.display()
                );
                ensure!(
                    file_meta.len() == expected,
                    "expert patch file {} size {} != expected {expected}",
                    p.display(),
                    file_meta.len()
                );
                total_bytes = total_bytes
                    .checked_add(expected)
                    .ok_or_else(|| anyhow!("manifest total payload bytes overflow"))?;
                ensure!(
                    total_bytes <= MAX_BUNDLE_TOTAL_BYTES,
                    "manifest total payload bytes {total_bytes} exceeds {MAX_BUNDLE_TOTAL_BYTES} limit"
                );
                let bytes = fs::read(&p)
                    .with_context(|| format!("reading expert patch file {}", p.display()))?;
                (entry.format, bytes)
            } else if let (Some(gf), Some(uf), Some(df)) = (
                entry.gate_file.as_deref(),
                entry.up_file.as_deref(),
                entry.down_file.as_deref(),
            ) {
                ensure!(
                    entry.format == ExpertFormat::F32,
                    "separate gate/up/down files are only supported for format 'f32', got {:?}",
                    entry.format
                );
                let out_bytes = target_fmt.expected_blob_bytes() as u64;
                total_bytes = total_bytes
                    .checked_add(out_bytes)
                    .ok_or_else(|| anyhow!("manifest total payload bytes overflow"))?;
                ensure!(
                    total_bytes <= MAX_BUNDLE_TOTAL_BYTES,
                    "manifest total payload bytes {total_bytes} exceeds {MAX_BUNDLE_TOTAL_BYTES} limit"
                );
                let gate = read_f32_matrix(&resolve_safe_relative(base_dir, gf)?)?;
                let up = read_f32_matrix(&resolve_safe_relative(base_dir, uf)?)?;
                let down = read_f32_matrix(&resolve_safe_relative(base_dir, df)?)?;
                let packed = if layer < NVFP4_LAYER_END {
                    pack_nvfp4_expert_blob(&gate, &up, &down)
                } else {
                    pack_q8_0_expert_blob(&gate, &up, &down)
                };
                (target_fmt, packed)
            } else {
                bail!(
                    "manifest patch (layer={}, expert={}) must specify either 'file' or all three of 'gate_file', 'up_file', 'down_file'",
                    entry.layer,
                    entry.expert
                );
            };

            if let Some(expected_sha) = entry.sha256.as_deref() {
                let actual_sha = sha256_hex(&data);
                ensure!(
                    actual_sha.eq_ignore_ascii_case(expected_sha.trim()),
                    "SHA-256 mismatch for patch L{}E{}: expected {}, got {}",
                    entry.layer,
                    entry.expert,
                    expected_sha.trim(),
                    actual_sha
                );
            }

            patches.push(ExpertPatch {
                layer: entry.layer,
                expert: entry.expert,
                format,
                data,
            });
        }

        if let Some(expected_sha) = manifest.sha256.as_deref() {
            let actual_sha = compute_patches_sha256(&patches);
            ensure!(
                actual_sha.eq_ignore_ascii_case(expected_sha.trim()),
                "manifest SHA-256 mismatch: expected {}, got {}",
                expected_sha.trim(),
                actual_sha
            );
        }

        let bundle = Self {
            tag: manifest.tag,
            metadata: manifest.metadata,
            patches,
        };
        bundle.validate(true)?;
        Ok(bundle)
    }

    /// Save this bundle as a directory containing `manifest.json` and raw `.bin` patch files.
    pub fn save_manifest_dir(&self, dir: impl AsRef<Path>) -> Result<()> {
        self.validate(true)?;
        let dir = dir.as_ref();
        fs::create_dir_all(dir)
            .with_context(|| format!("creating bundle directory {}", dir.display()))?;

        let mut entries = Vec::with_capacity(self.patches.len());
        for p in &self.patches {
            let fname = format!(
                "L{:02}_E{:03}_{}.bin",
                p.layer,
                p.expert,
                p.format.tag_str()
            );
            fs::write(dir.join(&fname), &p.data)
                .with_context(|| format!("writing patch file {fname}"))?;
            entries.push(ManifestPatchEntry {
                layer: p.layer,
                expert: p.expert,
                format: p.format,
                file: Some(fname),
                gate_file: None,
                up_file: None,
                down_file: None,
                sha256: Some(sha256_hex(&p.data)),
            });
        }

        let manifest = DeltaManifest {
            version: BARBATOS_RSI_VERSION,
            tag: self.tag.clone(),
            metadata: self.metadata.clone(),
            sha256: Some(self.compute_bundle_sha256()),
            patches: entries,
        };
        let json = serde_json::to_string_pretty(&manifest)?;
        fs::write(dir.join("manifest.json"), json)?;
        Ok(())
    }

    /// Load a single-file `BARBRSI1` binary bundle from disk (enforcing exact Inkling 2 sizes).
    pub fn load_binary(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path)
            .with_context(|| format!("opening BARBRSI1 bundle {}", path.display()))?;
        let mut reader = BufReader::new(file);
        Self::from_binary_reader(&mut reader, true)
    }

    /// Decode a `BARBRSI1` binary bundle from an in-memory byte slice.
    pub fn from_binary_bytes(bytes: &[u8]) -> Result<Self> {
        let mut cursor = std::io::Cursor::new(bytes);
        Self::from_binary_reader(&mut cursor, true)
    }

    /// Decode a `BARBRSI1` binary bundle from any `Read` source.
    pub fn from_binary_reader<R: Read>(reader: &mut R, check_exact_bytes: bool) -> Result<Self> {
        let mut magic = [0u8; 8];
        reader
            .read_exact(&mut magic)
            .context("reading BARBRSI1 magic")?;
        ensure!(
            &magic == BARBATOS_RSI_MAGIC,
            "invalid BARBRSI1 magic: expected {:?}, got {:?}",
            BARBATOS_RSI_MAGIC,
            magic
        );

        let version = read_u32_le(reader)?;
        ensure!(
            version == BARBATOS_RSI_VERSION,
            "unsupported BARBRSI1 version {version} (expected {BARBATOS_RSI_VERSION})"
        );
        let flags = read_u32_le(reader)?;
        ensure!(flags == 0, "unsupported BARBRSI1 flags 0x{flags:08X}");

        let tag_len = read_u32_le(reader)? as usize;
        let meta_len = read_u32_le(reader)? as usize;
        let num_patches = read_u32_le(reader)? as usize;

        ensure!(
            tag_len > 0 && tag_len <= 4096,
            "invalid BARBRSI1 tag_len {tag_len}"
        );
        ensure!(
            meta_len <= 16 * 1024 * 1024,
            "BARBRSI1 meta_len too large: {meta_len}"
        );
        ensure!(
            num_patches <= NUM_LAYERS * EXPERTS_PER_LAYER,
            "BARBRSI1 num_patches {num_patches} exceeds total experts"
        );

        let mut tag_buf = vec![0u8; tag_len];
        reader
            .read_exact(&mut tag_buf)
            .context("reading BARBRSI1 tag")?;
        let tag = String::from_utf8(tag_buf).context("BARBRSI1 tag is not valid UTF-8")?;
        ensure!(!tag.trim().is_empty(), "BARBRSI1 tag must not be empty");
        ensure!(
            tag != "base",
            "BARBRSI1 tag 'base' is reserved for OverlayId(0)"
        );

        let metadata = if meta_len > 0 {
            let mut meta_buf = vec![0u8; meta_len];
            reader
                .read_exact(&mut meta_buf)
                .context("reading BARBRSI1 metadata")?;
            let v: serde_json::Value =
                serde_json::from_slice(&meta_buf).context("parsing BARBRSI1 metadata JSON")?;
            Some(v)
        } else {
            None
        };

        let mut patches = Vec::with_capacity(num_patches);
        let mut seen = HashSet::with_capacity(num_patches);
        let mut total_bytes = 0u64;

        for idx in 0..num_patches {
            let layer = read_u16_le(reader)?;
            let expert = read_u16_le(reader)?;
            let mut fmt_and_res = [0u8; 4];
            reader
                .read_exact(&mut fmt_and_res)
                .with_context(|| format!("reading header for patch {idx}"))?;
            let format = ExpertFormat::from_code(fmt_and_res[0])?;
            let byte_len = read_u64_le(reader)?;

            // Validate bounds, format, duplicates, and total bundle byte cap BEFORE allocating.
            let layer_usize = layer as usize;
            let expert_usize = expert as usize;
            ensure!(
                layer_usize < NUM_LAYERS,
                "patch {idx} layer {layer} out of range 0..{NUM_LAYERS}"
            );
            ensure!(
                expert_usize < EXPERTS_PER_LAYER,
                "patch {idx} expert {expert} out of range 0..{EXPERTS_PER_LAYER}"
            );
            let expected_quant = ExpertFormat::target_for_layer(layer_usize)?;
            if format != ExpertFormat::F32 && format != expected_quant {
                bail!(
                    "patch {idx} (L{layer} E{expert}) requires {:?} (or F32), got {:?}",
                    expected_quant,
                    format
                );
            }
            if !seen.insert((layer, expert)) {
                bail!("duplicate expert patch for (layer={layer}, expert={expert}) at index {idx}");
            }
            if check_exact_bytes {
                let expected = format.expected_blob_bytes() as u64;
                ensure!(
                    byte_len == expected,
                    "patch {idx} (L{layer} E{expert} {format:?}) byte_len {byte_len} != expected {expected}"
                );
            } else {
                ensure!(
                    byte_len > 0 && byte_len <= 64 * 1024 * 1024,
                    "patch {idx} byte_len {byte_len} must be in 1..={} bytes",
                    64 * 1024 * 1024
                );
            }
            total_bytes = total_bytes
                .checked_add(byte_len)
                .ok_or_else(|| anyhow!("BARBRSI1 total payload bytes overflow"))?;
            ensure!(
                total_bytes <= MAX_BUNDLE_TOTAL_BYTES,
                "BARBRSI1 total payload bytes {total_bytes} exceeds {MAX_BUNDLE_TOTAL_BYTES} limit"
            );

            let alloc_len = usize::try_from(byte_len)
                .map_err(|_| anyhow!("patch {idx} byte_len {byte_len} overflows usize"))?;
            let mut data = vec![0u8; alloc_len];
            reader
                .read_exact(&mut data)
                .with_context(|| format!("reading payload for patch {idx} (L{layer} E{expert})"))?;
            patches.push(ExpertPatch {
                layer,
                expert,
                format,
                data,
            });
        }

        let bundle = Self {
            tag,
            metadata,
            patches,
        };
        bundle.validate(check_exact_bytes)?;
        Ok(bundle)
    }

    /// Save this bundle as a single-file `BARBRSI1` binary file.
    pub fn save_binary(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let file = File::create(path)
            .with_context(|| format!("creating BARBRSI1 bundle {}", path.display()))?;
        let mut writer = BufWriter::new(file);
        self.write_binary(&mut writer, true)?;
        writer.flush()?;
        Ok(())
    }

    /// Serialize this bundle to an in-memory `BARBRSI1` byte vector.
    pub fn to_binary_bytes(&self) -> Result<Vec<u8>> {
        let mut buf = Vec::new();
        self.write_binary(&mut buf, true)?;
        Ok(buf)
    }

    /// Write this bundle in `BARBRSI1` binary format to any `Write` sink.
    pub fn write_binary<W: Write>(&self, writer: &mut W, check_exact_bytes: bool) -> Result<()> {
        self.validate(check_exact_bytes)?;
        let tag_bytes = self.tag.as_bytes();
        ensure!(
            !tag_bytes.is_empty() && tag_bytes.len() <= 4096,
            "BARBRSI1 tag length {} must be in 1..=4096",
            tag_bytes.len()
        );
        let meta_bytes = match &self.metadata {
            Some(v) => serde_json::to_vec(v)?,
            None => Vec::new(),
        };
        ensure!(
            meta_bytes.len() <= MAX_MANIFEST_JSON_BYTES as usize,
            "BARBRSI1 metadata length {} exceeds {MAX_MANIFEST_JSON_BYTES} byte limit",
            meta_bytes.len()
        );
        let tag_len_u32 =
            u32::try_from(tag_bytes.len()).map_err(|_| anyhow!("BARBRSI1 tag_len overflow"))?;
        let meta_len_u32 =
            u32::try_from(meta_bytes.len()).map_err(|_| anyhow!("BARBRSI1 meta_len overflow"))?;
        let num_patches_u32 = u32::try_from(self.patches.len())
            .map_err(|_| anyhow!("BARBRSI1 num_patches overflow"))?;

        writer.write_all(BARBATOS_RSI_MAGIC)?;
        writer.write_all(&BARBATOS_RSI_VERSION.to_le_bytes())?;
        writer.write_all(&0u32.to_le_bytes())?; // flags
        writer.write_all(&tag_len_u32.to_le_bytes())?;
        writer.write_all(&meta_len_u32.to_le_bytes())?;
        writer.write_all(&num_patches_u32.to_le_bytes())?;
        writer.write_all(tag_bytes)?;
        writer.write_all(&meta_bytes)?;

        for p in &self.patches {
            let data_len_u64 =
                u64::try_from(p.data.len()).map_err(|_| anyhow!("BARBRSI1 patch len overflow"))?;
            writer.write_all(&p.layer.to_le_bytes())?;
            writer.write_all(&p.expert.to_le_bytes())?;
            writer.write_all(&[p.format.to_code(), 0, 0, 0])?;
            writer.write_all(&data_len_u64.to_le_bytes())?;
            writer.write_all(&p.data)?;
        }
        Ok(())
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    let digest = h.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn compute_patches_sha256(patches: &[ExpertPatch]) -> String {
    let mut h = Sha256::new();
    h.update((patches.len() as u64).to_le_bytes());
    for p in patches {
        h.update(p.layer.to_le_bytes());
        h.update(p.expert.to_le_bytes());
        h.update([p.format.to_code()]);
        h.update((p.data.len() as u64).to_le_bytes());
        h.update(&p.data);
    }
    let digest = h.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn resolve_safe_relative(base_dir: &Path, rel: &str) -> Result<PathBuf> {
    let p = Path::new(rel);
    ensure!(
        !p.is_absolute(),
        "manifest path '{}' must be relative to the manifest directory",
        rel
    );
    for comp in p.components() {
        match comp {
            Component::Normal(_) | Component::CurDir => {}
            _ => bail!(
                "manifest path '{}' contains disallowed traversal component",
                rel
            ),
        }
    }
    let canon_base = fs::canonicalize(base_dir)
        .with_context(|| format!("canonicalizing manifest base dir {}", base_dir.display()))?;
    let candidate = base_dir.join(p);
    let canon_path = fs::canonicalize(&candidate)
        .with_context(|| format!("canonicalizing manifest patch path {}", candidate.display()))?;
    ensure!(
        canon_path.starts_with(&canon_base),
        "manifest path '{}' escapes base directory via symlink",
        rel
    );
    let meta = fs::metadata(&canon_path)
        .with_context(|| format!("stat manifest patch path {}", canon_path.display()))?;
    ensure!(
        meta.is_file(),
        "manifest path '{}' is not a regular file",
        rel
    );
    Ok(canon_path)
}

fn read_f32_matrix(path: &Path) -> Result<Vec<f32>> {
    let expected = EXPERT_MATRIX_ELEMS * 4;
    let meta =
        fs::metadata(path).with_context(|| format!("stat FP32 matrix {}", path.display()))?;
    ensure!(
        meta.is_file(),
        "FP32 matrix {} is not a regular file",
        path.display()
    );
    ensure!(
        meta.len() == expected as u64,
        "FP32 matrix {} expected {expected} bytes ({EXPERT_MATRIX_ELEMS} f32), got {}",
        path.display(),
        meta.len()
    );
    let bytes =
        fs::read(path).with_context(|| format!("reading FP32 matrix {}", path.display()))?;
    ensure!(
        bytes.len() == expected,
        "FP32 matrix {} expected {expected} bytes ({EXPERT_MATRIX_ELEMS} f32), got {}",
        path.display(),
        bytes.len()
    );
    let mut out = Vec::with_capacity(EXPERT_MATRIX_ELEMS);
    for (idx, c) in bytes.as_chunks::<4>().0.iter().enumerate() {
        let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        ensure!(
            v.is_finite(),
            "non-finite FP32 value in {} at index {idx}: {v}",
            path.display()
        );
        out.push(v);
    }
    Ok(out)
}

fn read_u16_le<R: Read>(r: &mut R) -> Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)
        .map_err(|e| anyhow!("unexpected EOF reading u16: {e}"))?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32_le<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)
        .map_err(|e| anyhow!("unexpected EOF reading u32: {e}"))?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64_le<R: Read>(r: &mut R) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)
        .map_err(|e| anyhow!("unexpected EOF reading u64: {e}"))?;
    Ok(u64::from_le_bytes(b))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_temp_path(prefix: &str, ext: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "barbatos_rsi_{prefix}_{}_{nanos}{ext}",
            std::process::id()
        ))
    }

    fn make_pattern_blob(len: usize, seed: u8) -> Vec<u8> {
        (0..len)
            .map(|i| seed.wrapping_add((i.wrapping_mul(31) >> 4) as u8))
            .collect()
    }

    #[test]
    fn barbatosr_si1_binary_bundle_save_load_roundtrip() {
        let p_nvfp4 = ExpertPatch::new(
            3,
            42,
            ExpertFormat::Nvfp4,
            make_pattern_blob(NVFP4_EXPERT_BLOB_BYTES, 0x11),
        );
        let p_q8 = ExpertPatch::new(
            21,
            99,
            ExpertFormat::Q8_0,
            make_pattern_blob(Q8_0_EXPERT_BLOB_BYTES, 0x7A),
        );
        let bundle =
            DeltaBundle::new("rsi-v8-math", vec![p_nvfp4, p_q8]).with_metadata(serde_json::json!({
                "step": 1400,
                "benchmark": "aime-2026",
                "delta_experts": 2
            }));

        let path = unique_temp_path("bin_rt", ".barbatosrsi");
        bundle.save_binary(&path).expect("save BARBRSI1");
        let loaded = DeltaBundle::load(&path).expect("load BARBRSI1");
        let _ = fs::remove_file(&path);

        assert_eq!(loaded.tag, "rsi-v8-math");
        assert_eq!(loaded.metadata, bundle.metadata);
        assert_eq!(loaded.patches.len(), 2);
        assert_eq!(loaded.patches[0].layer, 3);
        assert_eq!(loaded.patches[0].expert, 42);
        assert_eq!(loaded.patches[0].format, ExpertFormat::Nvfp4);
        assert_eq!(loaded.patches[0].data, bundle.patches[0].data);
        assert_eq!(loaded.patches[1].layer, 21);
        assert_eq!(loaded.patches[1].expert, 99);
        assert_eq!(loaded.patches[1].format, ExpertFormat::Q8_0);
        assert_eq!(loaded.patches[1].data, bundle.patches[1].data);
    }

    #[test]
    fn directory_manifest_save_load_roundtrip() {
        let p0 = ExpertPatch::new(
            0,
            7,
            ExpertFormat::Nvfp4,
            make_pattern_blob(NVFP4_EXPERT_BLOB_BYTES, 0x33),
        );
        let p1 = ExpertPatch::new(
            23,
            127,
            ExpertFormat::Q8_0,
            make_pattern_blob(Q8_0_EXPERT_BLOB_BYTES, 0x55),
        );
        let bundle = DeltaBundle::new("rsi-v8-code", vec![p0, p1]);

        let dir = unique_temp_path("manifest_rt", "");
        bundle.save_manifest_dir(&dir).expect("save manifest dir");
        let loaded = DeltaBundle::load(&dir).expect("auto-load manifest dir");
        let _ = fs::remove_dir_all(&dir);

        assert_eq!(loaded, bundle);
    }

    #[test]
    fn rejects_wrong_layer_format_and_duplicates() {
        // Layer 20 must be Q8_0, not NVFP4.
        let bad_fmt = DeltaBundle::new(
            "bad-fmt",
            vec![ExpertPatch::new(
                20,
                0,
                ExpertFormat::Nvfp4,
                vec![0u8; NVFP4_EXPERT_BLOB_BYTES],
            )],
        );
        assert!(bad_fmt.validate(true).is_err());

        // Duplicate (layer, expert).
        let dup = DeltaBundle::new(
            "dup",
            vec![
                ExpertPatch::new(
                    1,
                    5,
                    ExpertFormat::Nvfp4,
                    vec![0u8; NVFP4_EXPERT_BLOB_BYTES],
                ),
                ExpertPatch::new(
                    1,
                    5,
                    ExpertFormat::Nvfp4,
                    vec![1u8; NVFP4_EXPERT_BLOB_BYTES],
                ),
            ],
        );
        assert!(dup.validate(true).is_err());

        // Reserved tag "base".
        let reserved = DeltaBundle::new("base", vec![]);
        assert!(reserved.validate(true).is_err());
    }

    #[test]
    fn f32_bundle_quantizes_automatically_for_nvfp4_and_q8_layers() {
        let mut f32_bytes = Vec::with_capacity(F32_EXPERT_BLOB_BYTES);
        for i in 0..crate::quant::EXPERT_TOTAL_ELEMS {
            let v = ((i % 61) as f32 - 30.0) * 0.002;
            f32_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let bundle = DeltaBundle::new(
            "rsi-f32-auto",
            vec![
                ExpertPatch::new(10, 12, ExpertFormat::F32, f32_bytes.clone()),
                ExpertPatch::new(22, 5, ExpertFormat::F32, f32_bytes),
            ],
        );
        let preq = bundle
            .into_prequantized_patches()
            .expect("quantize F32 bundle");
        assert_eq!(preq.len(), 2);
        assert_eq!(preq[0].format, ExpertFormat::Nvfp4);
        assert_eq!(preq[0].data.len(), NVFP4_EXPERT_BLOB_BYTES);
        assert_eq!(preq[1].format, ExpertFormat::Q8_0);
        assert_eq!(preq[1].data.len(), Q8_0_EXPERT_BLOB_BYTES);
    }

    #[cfg(unix)]
    #[test]
    fn manifest_rejects_symlink_escape_outside_base_dir() {
        use std::os::unix::fs::symlink;

        let dir = unique_temp_path("symlink_esc", "");
        let outside = unique_temp_path("outside_secret", ".bin");
        fs::create_dir_all(&dir).unwrap();
        fs::write(&outside, vec![0u8; NVFP4_EXPERT_BLOB_BYTES]).unwrap();
        symlink(&outside, dir.join("escape.bin")).unwrap();

        let manifest = DeltaManifest {
            version: BARBATOS_RSI_VERSION,
            tag: "evil-symlink".into(),
            metadata: None,
            sha256: None,
            patches: vec![ManifestPatchEntry {
                layer: 0,
                expert: 0,
                format: ExpertFormat::Nvfp4,
                file: Some("escape.bin".into()),
                gate_file: None,
                up_file: None,
                down_file: None,
                sha256: None,
            }],
        };
        fs::write(
            dir.join("manifest.json"),
            serde_json::to_string_pretty(&manifest).unwrap(),
        )
        .unwrap();

        let err = DeltaBundle::load(&dir).unwrap_err();
        assert!(
            err.to_string().contains("escapes base directory"),
            "unexpected error: {err}"
        );
        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_file(&outside);
    }

    #[test]
    fn manifest_sha256_detects_tampering_and_binary_rejects_bad_header_before_alloc() {
        // 1. Tampered payload in a manifest with sha256 must be rejected.
        let p0 = ExpertPatch::new(
            0,
            1,
            ExpertFormat::Nvfp4,
            make_pattern_blob(NVFP4_EXPERT_BLOB_BYTES, 0x22),
        );
        let bundle = DeltaBundle::new("sha-check", vec![p0]);
        let dir = unique_temp_path("sha_tamper", "");
        bundle.save_manifest_dir(&dir).unwrap();
        let bin_path = dir.join("L00_E001_nvfp4.bin");
        let mut raw = fs::read(&bin_path).unwrap();
        raw[100] ^= 0xFF;
        fs::write(&bin_path, &raw).unwrap();
        let err = DeltaBundle::load(&dir).unwrap_err();
        assert!(
            err.to_string().contains("SHA-256"),
            "unexpected error: {err}"
        );
        let _ = fs::remove_dir_all(&dir);

        // 2. Binary bundle with invalid layer/format fails BEFORE allocating 64 MiB payload.
        let mut forged = Vec::new();
        forged.extend_from_slice(BARBATOS_RSI_MAGIC);
        forged.extend_from_slice(&BARBATOS_RSI_VERSION.to_le_bytes());
        forged.extend_from_slice(&0u32.to_le_bytes());
        forged.extend_from_slice(&4u32.to_le_bytes()); // tag_len
        forged.extend_from_slice(&0u32.to_le_bytes()); // meta_len
        forged.extend_from_slice(&1u32.to_le_bytes()); // num_patches
        forged.extend_from_slice(b"test");
        forged.extend_from_slice(&99u16.to_le_bytes()); // invalid layer 99
        forged.extend_from_slice(&0u16.to_le_bytes());
        forged.extend_from_slice(&[1u8, 0, 0, 0]); // Nvfp4
        forged.extend_from_slice(&(64u64 * 1024 * 1024).to_le_bytes());
        let mut cursor = std::io::Cursor::new(&forged);
        let err = DeltaBundle::from_binary_reader(&mut cursor, false).unwrap_err();
        assert!(
            err.to_string().contains("out of range"),
            "unexpected error: {err}"
        );
    }
}
