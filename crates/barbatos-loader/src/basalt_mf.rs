//! Byte-exact reader for `BASALTMF` v2 monolithic model packs (`.basalt`).

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{anyhow, bail, Context, Result};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::platform_io::{
    linux_mem_available_bytes, read_exact_at as file_read_exact_at, AnonRegion, MmapRegion,
};

use crate::traits::{
    DenseI8TensorSpec, Dflash2Geometry, ExpertLayerSpec, LoopModelGeometry, ModelArch, ModelPack,
    PleTableSpec, Qwen4ModelGeometry, TensorSpec, TokenizerAssets, VisionTowerSpec,
};

pub const BASALTMF_MAGIC: &[u8; 8] = b"BASALTMF";
pub const BASALTMF_VERSION: u32 = 2;
pub const HEADER_SIZE: usize = 64;
pub const SECTION_ENTRY_SIZE: usize = 128;
pub const SECTION_ALIGN: u64 = 2 << 20;
/// BASALTMF section holding the Qwen3-VL vision tower + merger projector weights.
pub const VISION_SECTION: &str = "vision/mmproj";
const MAX_SECTIONS: usize = 4096;
const MAX_METADATA_SECTION_BYTES: u64 = 256 * 1024 * 1024;
const MAX_PLE_ROW_BYTES: usize = 256;

/// Env var selecting a raw NVMe-resident Qwen4 PLE n-gram table file streamed on demand
/// (rows read straight from the file, never loaded into VRAM or anonymous RAM).
pub const ENV_QWEN4_PLE_NVME_FILE: &str = "BARBATOS_QWEN4_PLE_NVME_FILE";
/// Env var sizing the optional in-RAM direct-mapped row cache for the NVMe PLE table (MiB).
pub const ENV_QWEN4_PLE_NVME_CACHE_MIB: &str = "BARBATOS_QWEN4_PLE_NVME_CACHE_MIB";
/// NVMe sector size used for aligned direct reads.
const PLE_NVME_SECTOR: usize = 512;
/// Largest aligned staging read for one PLE row (one sector plus one max row).
const PLE_NVME_IO_BYTES: usize = 1024;

/// Aligned heap buffer for O_DIRECT positional reads.
struct AlignedIoBuf {
    ptr: *mut u8,
    layout: std::alloc::Layout,
}

unsafe impl Send for AlignedIoBuf {}

impl AlignedIoBuf {
    fn new(len: usize) -> Result<Self> {
        let layout = std::alloc::Layout::from_size_align(len, 4096)
            .map_err(|e| anyhow!("PLE NVMe aligned buffer layout: {e}"))?;
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            bail!("out of memory allocating {len}-byte aligned PLE NVMe buffer");
        }
        Ok(Self { ptr, layout })
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.layout.size()) }
    }
}

impl Drop for AlignedIoBuf {
    fn drop(&mut self) {
        unsafe { std::alloc::dealloc(self.ptr, self.layout) };
    }
}

fn ple_mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// One shard of the direct-mapped row cache (fixed exact capacity, tag + raw row bytes).
struct PleRowCacheShard {
    tags: Vec<u64>,
    rows: Vec<u8>,
    cap: usize,
}

/// NVMe-backed Qwen4 PLE n-gram table (`BARBATOS_QWEN4_PLE_NVME_FILE=<path>`).
///
/// Streams PLE rows on demand from a raw row-major table file (BF16 / Q8_0 / Q4_0 rows in
/// the same layout as the GPU BF16 file), so the 38 GiB table never occupies VRAM or
/// anonymous host RAM. Reads use O_DIRECT on Linux when the filesystem supports it (no page
/// cache pollution) and fall back to buffered positional reads otherwise. A small optional
/// direct-mapped row cache (`BARBATOS_QWEN4_PLE_NVME_CACHE_MIB`, default 512 MiB) absorbs
/// hot n-gram rows.
pub struct PleNvmeReader {
    path: PathBuf,
    file: File,
    plain_file: File,
    direct: bool,
    total_rows: u64,
    row_bytes: usize,
    dim: usize,
    file_bytes: u64,
    cache: Vec<Mutex<PleRowCacheShard>>,
    cache_shard_mask: usize,
    rows_read: AtomicU64,
    cache_hits: AtomicU64,
}

impl std::fmt::Debug for PleNvmeReader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PleNvmeReader")
            .field("path", &self.path)
            .field("direct", &self.direct)
            .field("total_rows", &self.total_rows)
            .field("row_bytes", &self.row_bytes)
            .field("dim", &self.dim)
            .finish()
    }
}

impl PleNvmeReader {
    pub fn open(path: &Path, total_rows: u64, dim: usize) -> Result<Self> {
        let cache_mib: u64 = std::env::var(ENV_QWEN4_PLE_NVME_CACHE_MIB)
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(512);
        Self::open_with_cache_mib(path, total_rows, dim, cache_mib)
    }

    pub fn open_with_cache_mib(
        path: &Path,
        total_rows: u64,
        dim: usize,
        cache_mib: u64,
    ) -> Result<Self> {
        let meta = std::fs::metadata(path).with_context(|| {
            format!(
                "reading metadata for {ENV_QWEN4_PLE_NVME_FILE}={}",
                path.display()
            )
        })?;
        let file_bytes = meta.len();
        if total_rows == 0 {
            bail!("{ENV_QWEN4_PLE_NVME_FILE}: PLE total_rows is 0");
        }
        if dim == 0 || !dim.is_multiple_of(32) {
            bail!("{ENV_QWEN4_PLE_NVME_FILE}: invalid PLE dim {dim}");
        }
        if file_bytes % total_rows != 0 {
            bail!(
                "{ENV_QWEN4_PLE_NVME_FILE}={} size {} is not a whole number of rows ({} rows)",
                path.display(),
                file_bytes,
                total_rows
            );
        }
        let row_bytes = usize::try_from(file_bytes / total_rows)?;
        let q4_row = (dim / 32) * 18;
        let q8_row = (dim / 32) * 34;
        let bf16_row = dim * 2;
        if row_bytes == 0
            || row_bytes > MAX_PLE_ROW_BYTES
            || (row_bytes != q4_row && row_bytes != q8_row && row_bytes != bf16_row)
        {
            bail!(
                "{ENV_QWEN4_PLE_NVME_FILE}={} row size {row_bytes} B not supported for dim {dim} \
                 (expected {q4_row} Q4_0, {q8_row} Q8_0, or {bf16_row} BF16)",
                path.display()
            );
        }
        let (file, direct) = Self::open_best(path)?;
        let plain_file = File::open(path)
            .with_context(|| format!("opening {ENV_QWEN4_PLE_NVME_FILE}={}", path.display()))?;

        let n_shards = 16usize;
        let entry_bytes = row_bytes + std::mem::size_of::<u64>();
        let cache_bytes =
            usize::try_from(cache_mib.saturating_mul(1024 * 1024)).unwrap_or(usize::MAX);
        // Use exact non-power-of-2 shard capacity (indexed via Lemire fast range reduction)
        // so Q4_0 (72 B) and Q8_0 (136 B) rows do not lose ~44-47% of cache budget to Po2 truncation.
        let per_shard_rows = (cache_bytes / n_shards) / entry_bytes;
        let cache = if per_shard_rows >= 1 {
            let cap = per_shard_rows;
            (0..n_shards)
                .map(|_| {
                    Mutex::new(PleRowCacheShard {
                        tags: vec![u64::MAX; cap],
                        rows: vec![0u8; cap * row_bytes],
                        cap,
                    })
                })
                .collect()
        } else {
            Vec::new()
        };
        let actual_cache_mib = if cache.is_empty() {
            0.0
        } else {
            (per_shard_rows * n_shards * entry_bytes) as f64 / (1024.0 * 1024.0)
        };

        let reader = Self {
            path: path.to_path_buf(),
            file,
            plain_file,
            direct,
            total_rows,
            row_bytes,
            dim,
            file_bytes,
            cache,
            cache_shard_mask: n_shards - 1,
            rows_read: AtomicU64::new(0),
            cache_hits: AtomicU64::new(0),
        };
        eprintln!(
            "[ple-nvme] streaming PLE n-gram table from {} ({} rows x {} B = {:.2} GiB, dim={}, direct_io={}, row_cache={:.1} MiB / {} rows)",
            path.display(),
            total_rows,
            row_bytes,
            file_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            dim,
            direct,
            actual_cache_mib,
            reader.cache_capacity_rows()
        );
        Ok(reader)
    }

    /// Open O_DIRECT when available (probed with a real aligned read); otherwise plain buffered.
    fn open_best(path: &Path) -> Result<(File, bool)> {
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::fs::{FileExt, OpenOptionsExt};
            const O_DIRECT_FLAG: i32 = 0o40000;
            if let Ok(f) = OpenOptions::new()
                .read(true)
                .custom_flags(O_DIRECT_FLAG)
                .open(path)
            {
                if let Ok(mut probe) = AlignedIoBuf::new(PLE_NVME_IO_BYTES) {
                    if f.read_at(&mut probe.as_mut_slice()[..PLE_NVME_SECTOR], 0)
                        .is_ok()
                    {
                        return Ok((f, true));
                    }
                }
            }
        }
        let f = File::open(path)
            .with_context(|| format!("opening {ENV_QWEN4_PLE_NVME_FILE}={}", path.display()))?;
        Ok((f, false))
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn total_rows(&self) -> u64 {
        self.total_rows
    }

    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    pub fn rows_read(&self) -> u64 {
        self.rows_read.load(Ordering::Relaxed)
    }

    pub fn cache_hits(&self) -> u64 {
        self.cache_hits.load(Ordering::Relaxed)
    }

    pub fn cache_capacity_rows(&self) -> usize {
        self.cache
            .first()
            .and_then(|s| s.lock().ok().map(|g| g.cap * self.cache.len()))
            .unwrap_or(0)
    }

    #[inline]
    fn shard_slot_index(h: u64, cap: usize) -> usize {
        ((((h >> 32) as u128) * (cap as u128)) >> 32) as usize
    }

    fn cache_get(&self, rid: u64, out: &mut [u8; MAX_PLE_ROW_BYTES]) -> bool {
        if self.cache.is_empty() {
            return false;
        }
        let h = ple_mix64(rid);
        let shard = &self.cache[(h as usize) & self.cache_shard_mask];
        let g = match shard.lock() {
            Ok(g) => g,
            Err(_) => return false,
        };
        let idx = Self::shard_slot_index(h, g.cap);
        if g.tags[idx] == rid {
            out[..self.row_bytes]
                .copy_from_slice(&g.rows[idx * self.row_bytes..(idx + 1) * self.row_bytes]);
            self.cache_hits.fetch_add(1, Ordering::Relaxed);
            return true;
        }
        false
    }

    fn cache_put(&self, rid: u64, row: &[u8]) {
        if self.cache.is_empty() {
            return;
        }
        let h = ple_mix64(rid);
        let shard = &self.cache[(h as usize) & self.cache_shard_mask];
        let mut g = match shard.lock() {
            Ok(g) => g,
            Err(_) => return,
        };
        let idx = Self::shard_slot_index(h, g.cap);
        g.tags[idx] = rid;
        g.rows[idx * self.row_bytes..(idx + 1) * self.row_bytes]
            .copy_from_slice(&row[..self.row_bytes]);
    }

    /// Read one raw PLE row (cache -> O_DIRECT sector read -> buffered read fallback).
    fn read_raw_row(
        &self,
        rid: u64,
        scratch: &mut AlignedIoBuf,
        out: &mut [u8; MAX_PLE_ROW_BYTES],
    ) -> Result<()> {
        if rid >= self.total_rows {
            bail!("PLE row_id {rid} >= total_rows {}", self.total_rows);
        }
        if self.cache_get(rid, out) {
            return Ok(());
        }
        let row_bytes = self.row_bytes;
        let row_off = rid
            .checked_mul(row_bytes as u64)
            .ok_or_else(|| anyhow!("PLE row_id {rid} byte offset overflow"))?;
        let aligned_off = row_off & !((PLE_NVME_SECTOR as u64) - 1);
        let within = (row_off - aligned_off) as usize;
        let want = within + row_bytes;
        let mut read_len = (want + PLE_NVME_SECTOR - 1) & !(PLE_NVME_SECTOR - 1);
        let avail = (self.file_bytes - aligned_off) as usize;
        if read_len > avail {
            read_len = avail.min(PLE_NVME_IO_BYTES);
        }
        if read_len < want || read_len > PLE_NVME_IO_BYTES {
            bail!(
                "PLE row_id {rid} read window {}..{} invalid (offset {aligned_off}, file {} B)",
                within,
                want,
                self.file_bytes
            );
        }
        let buf = &mut scratch.as_mut_slice()[..read_len];
        let mut done = false;
        #[cfg(unix)]
        if self.direct && read_len.is_multiple_of(PLE_NVME_SECTOR) {
            use std::os::unix::fs::FileExt;
            if self.file.read_exact_at(buf, aligned_off).is_ok() {
                done = true;
            }
        }
        if !done {
            use std::os::unix::fs::FileExt;
            self.plain_file
                .read_exact_at(buf, aligned_off)
                .with_context(|| {
                    format!(
                        "reading PLE row {rid} at offset {aligned_off} from {}",
                        self.path.display()
                    )
                })?;
        }
        let row = &buf[within..within + row_bytes];
        out[..row_bytes].copy_from_slice(row);
        self.cache_put(rid, row);
        self.rows_read.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn decode_row_to_f32(src: &[u8], dim: usize, row_bytes: usize, out: &mut [f32]) {
        if row_bytes == dim * 2 {
            for j in 0..dim {
                let bits = u16::from_le_bytes([src[j * 2], src[j * 2 + 1]]);
                out[j] = f32::from_bits((bits as u32) << 16);
            }
        } else if row_bytes == (dim / 32) * 34 {
            for b in 0..(dim / 32) {
                let blk = &src[b * 34..(b + 1) * 34];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let base = b * 32;
                for j in 0..32 {
                    out[base + j] = (blk[2 + j] as i8) as f32 * d;
                }
            }
        } else {
            for b in 0..(dim / 32) {
                let blk = &src[b * 18..(b + 1) * 18];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let base = b * 32;
                for j in 0..16 {
                    let byte = blk[2 + j];
                    let lo = ((byte & 0x0f) as i32) - 8;
                    let hi = ((byte >> 4) as i32) - 8;
                    out[base + j] = (lo as f32) * d;
                    out[base + j + 16] = (hi as f32) * d;
                }
            }
        }
    }

    fn miss_thread_count(n_misses: usize) -> usize {
        if n_misses >= 64 {
            std::thread::available_parallelism()
                .map(|n| n.get().min(16))
                .unwrap_or(8)
                .min(n_misses)
        } else if n_misses >= 8 {
            let max_t = std::thread::available_parallelism()
                .map(|n| n.get().min(16))
                .unwrap_or(8);
            (n_misses / 4).clamp(2, max_t.min(8))
        } else {
            1
        }
    }

    fn decode_miss_indices(
        &self,
        row_ids: &[u64],
        miss_indices: &[usize],
        out_base_row: usize,
        dst_f32: &mut [f32],
    ) -> Result<()> {
        let dim = self.dim;
        let row_bytes = self.row_bytes;
        let mut scratch = AlignedIoBuf::new(PLE_NVME_IO_BYTES)?;
        let mut raw = [0u8; MAX_PLE_ROW_BYTES];
        for &row_idx in miss_indices {
            let rid = row_ids[row_idx];
            self.read_raw_row(rid, &mut scratch, &mut raw)?;
            let rel = row_idx - out_base_row;
            Self::decode_row_to_f32(
                &raw[..row_bytes],
                dim,
                row_bytes,
                &mut dst_f32[rel * dim..(rel + 1) * dim],
            );
        }
        Ok(())
    }

    /// Gather `row_ids` (each `dim` f32s) from the NVMe table. Probes the in-RAM row cache
    /// inline first (zero thread spawns and zero `AlignedIoBuf` allocations on cache hits) and
    /// fans out only actual cache misses across up to `min(nproc, 16)` threads for `>= 64` misses.
    pub fn read_rows_f32(&self, row_ids: &[u64], dst_f32: &mut [f32]) -> Result<()> {
        let dim = self.dim;
        let row_bytes = self.row_bytes;
        let expected = row_ids
            .len()
            .checked_mul(dim)
            .ok_or_else(|| anyhow!("PLE dst_f32 length overflow"))?;
        if dst_f32.len() != expected {
            bail!(
                "PLE dst_f32 len {} != {} * {}",
                dst_f32.len(),
                row_ids.len(),
                dim
            );
        }
        let total = row_ids.len();
        if total == 0 {
            return Ok(());
        }

        let mut miss_indices: Vec<usize> = Vec::new();
        if !self.cache.is_empty() {
            let mut raw = [0u8; MAX_PLE_ROW_BYTES];
            for (i, &rid) in row_ids.iter().enumerate() {
                if rid >= self.total_rows {
                    bail!("PLE row_id {rid} >= total_rows {}", self.total_rows);
                }
                if self.cache_get(rid, &mut raw) {
                    Self::decode_row_to_f32(
                        &raw[..row_bytes],
                        dim,
                        row_bytes,
                        &mut dst_f32[i * dim..(i + 1) * dim],
                    );
                } else {
                    miss_indices.push(i);
                }
            }
            if miss_indices.is_empty() {
                return Ok(());
            }
        } else {
            miss_indices.extend(0..total);
        }

        let n_misses = miss_indices.len();
        let n_threads = Self::miss_thread_count(n_misses);
        if n_threads <= 1 {
            return self.decode_miss_indices(row_ids, &miss_indices, 0, dst_f32);
        }
        let chunk_misses = n_misses.div_ceil(n_threads);
        let mut results: Vec<Result<()>> = Vec::with_capacity(n_threads);
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            let mut out_rem = dst_f32;
            let mut out_base_row = 0usize;
            let mut m_idx = 0usize;
            while m_idx < n_misses {
                let take = (n_misses - m_idx).min(chunk_misses);
                let m_chunk = &miss_indices[m_idx..m_idx + take];
                let last_row = m_chunk[take - 1];
                let take_rows = (last_row + 1) - out_base_row;
                let (o_chunk, o_next) = out_rem.split_at_mut(take_rows * dim);
                let chunk_base_row = out_base_row;
                out_rem = o_next;
                out_base_row = last_row + 1;
                m_idx += take;
                handles.push(s.spawn(move || {
                    self.decode_miss_indices(row_ids, m_chunk, chunk_base_row, o_chunk)
                }));
            }
            for h in handles {
                results.push(
                    h.join()
                        .map_err(|_| anyhow!("PLE NVMe reader thread panicked"))
                        .and_then(|r| r),
                );
            }
        });
        for r in results {
            r?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct SectionEntry {
    pub name: String,
    pub offset: u64,
    pub bytes: u64,
    pub sha256: [u8; 32],
}

impl SectionEntry {
    pub fn sha256_hex(&self) -> String {
        let mut s = String::with_capacity(64);
        for b in &self.sha256 {
            use std::fmt::Write;
            let _ = write!(&mut s, "{b:02x}");
        }
        s
    }
}

fn read_section_verified_file(file: &File, sec: &SectionEntry, max_bytes: u64) -> Result<Vec<u8>> {
    if sec.bytes > max_bytes {
        bail!(
            "section '{}' size {} exceeds limit {} bytes",
            sec.name,
            sec.bytes,
            max_bytes
        );
    }
    let len = usize::try_from(sec.bytes)
        .map_err(|_| anyhow!("section '{}' size {} overflows usize", sec.name, sec.bytes))?;
    let mut buf = vec![0u8; len];
    file_read_exact_at(file, &mut buf, sec.offset).with_context(|| {
        format!(
            "reading section '{}' ({len} bytes at {})",
            sec.name, sec.offset
        )
    })?;
    let digest: [u8; 32] = Sha256::digest(&buf).into();
    if digest != sec.sha256 {
        bail!(
            "SHA-256 verification failed for BASALTMF section '{}' (expected {})",
            sec.name,
            sec.sha256_hex()
        );
    }
    Ok(buf)
}

/// Per-block tensor suffixes every ViT block must enumerate (12 tensors per block).
const VISION_BLOCK_SUFFIXES: [&str; 12] = [
    "attn.qkv.weight",
    "attn.qkv.bias",
    "attn.proj.weight",
    "attn.proj.bias",
    "mlp.linear_fc1.weight",
    "mlp.linear_fc1.bias",
    "mlp.linear_fc2.weight",
    "mlp.linear_fc2.bias",
    "norm1.weight",
    "norm1.bias",
    "norm2.weight",
    "norm2.bias",
];

/// Derive the vision-tower configuration from the tensors enumerated in the
/// `vision/mmproj` section (see `docs/vision-design.md` sections 2-3).
///
/// Returns `Ok(None)` when the pack enumerates no vision tensors at all —
/// vision support is additive and keyed off the tensor enumeration, never
/// off section presence alone (the archived Inkling RSI-v3 pack carries a
/// `vision/mmproj` section with zero enumerated vision tensors). A pack
/// that enumerates *some* vision tensors but fails validation is a corrupt
/// or mismatched pack: fail loudly instead of silently dropping its tower.
fn derive_vision_tower(
    sections: &BTreeMap<String, SectionEntry>,
    vision_tensors: &BTreeMap<String, TensorSpec>,
) -> Result<Option<VisionTowerSpec>> {
    if vision_tensors.is_empty() {
        return Ok(None);
    }
    let sec = sections.get(VISION_SECTION).ok_or_else(|| {
        anyhow!("vision tensors are enumerated but section '{VISION_SECTION}' is missing")
    })?;
    let get = |name: &str| -> Result<&TensorSpec> {
        vision_tensors
            .get(name)
            .ok_or_else(|| anyhow!("vision tower is missing required tensor '{name}'"))
    };
    let expect_shape = |name: &str, shape: &[u64], want: &[u64]| -> Result<()> {
        if shape != want {
            bail!("vision tensor '{name}' has shape {shape:?}, expected {want:?}");
        }
        Ok(())
    };

    // Patch embed: stored shape is GGUF dim order [kw, kh, temporal, in_ch, out_ch].
    let patch_w = get("model.visual.patch_embed.proj.weight")?;
    if patch_w.shape.len() != 5 {
        bail!(
            "vision tensor 'model.visual.patch_embed.proj.weight' has shape {:?}, expected 5 dims [kw, kh, temporal, in_ch, out_ch]",
            patch_w.shape
        );
    }
    let (kw, kh) = (patch_w.shape[0], patch_w.shape[1]);
    if kw != kh || kw == 0 {
        bail!("vision patch_embed kernel {kw}x{kh} is not a non-zero square");
    }
    let patch_size = kw as usize;
    let temporal_patch = patch_w.shape[2] as usize;
    let in_channels = patch_w.shape[3] as usize;
    let hidden_size = patch_w.shape[4] as usize;
    if temporal_patch == 0 || in_channels == 0 || hidden_size == 0 {
        bail!(
            "vision patch_embed shape {:?} has a zero temporal/channel/hidden dim",
            patch_w.shape
        );
    }
    let dtype_name = patch_w.dtype_name.clone();
    expect_shape(
        "model.visual.patch_embed.proj.bias",
        &get("model.visual.patch_embed.proj.bias")?.shape,
        &[hidden_size as u64],
    )?;

    // Position embedding: [hidden, rows] in stored order.
    let pos_w = get("model.visual.pos_embed.weight")?;
    if pos_w.shape.len() != 2 || pos_w.shape[0] != hidden_size as u64 || pos_w.shape[1] == 0 {
        bail!(
            "vision tensor 'model.visual.pos_embed.weight' has shape {:?}, expected [{hidden_size}, rows]",
            pos_w.shape
        );
    }
    let pos_embed_len = pos_w.shape[1] as usize;

    // Blocks: indices must be contiguous 0..n_blocks, each with the full tensor set.
    let mut block_idx: Vec<usize> = Vec::new();
    for name in vision_tensors.keys() {
        if let Some(rest) = name.strip_prefix("model.visual.blocks.") {
            if let Some((idx, _)) = rest.split_once('.') {
                if let Ok(i) = idx.parse::<usize>() {
                    block_idx.push(i);
                }
            }
        }
    }
    block_idx.sort_unstable();
    block_idx.dedup();
    if block_idx.is_empty() {
        bail!("vision tower enumerates no 'model.visual.blocks.*' tensors");
    }
    let n_blocks = block_idx.len();
    if block_idx != (0..n_blocks).collect::<Vec<_>>() {
        bail!("vision block indices {block_idx:?} are not contiguous 0..{n_blocks}");
    }
    let mut mlp_size = 0usize;
    for i in 0..n_blocks {
        for suffix in VISION_BLOCK_SUFFIXES {
            let name = format!("model.visual.blocks.{i}.{suffix}");
            let t = get(&name)?;
            match suffix {
                "mlp.linear_fc1.weight" => {
                    if t.shape.len() != 2 || t.shape[0] != hidden_size as u64 || t.shape[1] == 0 {
                        bail!(
                            "vision tensor '{name}' has shape {:?}, expected [{hidden_size}, mlp]",
                            t.shape
                        );
                    }
                    if i == 0 {
                        mlp_size = t.shape[1] as usize;
                    } else if t.shape[1] as usize != mlp_size {
                        bail!(
                            "vision tensor '{name}' MLP size {} differs from block 0 ({mlp_size})",
                            t.shape[1]
                        );
                    }
                }
                "mlp.linear_fc1.bias" => {
                    expect_shape(&name, &t.shape, &[mlp_size as u64])?;
                }
                "mlp.linear_fc2.weight" => {
                    expect_shape(&name, &t.shape, &[mlp_size as u64, hidden_size as u64])?;
                }
                "attn.qkv.weight" => {
                    expect_shape(
                        &name,
                        &t.shape,
                        &[hidden_size as u64, (hidden_size * 3) as u64],
                    )?;
                }
                "attn.qkv.bias" => {
                    expect_shape(&name, &t.shape, &[(hidden_size * 3) as u64])?;
                }
                "attn.proj.weight" => {
                    expect_shape(&name, &t.shape, &[hidden_size as u64, hidden_size as u64])?;
                }
                _ => {
                    expect_shape(&name, &t.shape, &[hidden_size as u64])?;
                }
            }
        }
    }
    if mlp_size == 0 {
        bail!("vision tower MLP size could not be derived from block 0 linear_fc1");
    }

    // Merger: norm on hidden, fc1 from hidden*merge^2, fc2 to the output width.
    expect_shape(
        "model.visual.merger.norm.weight",
        &get("model.visual.merger.norm.weight")?.shape,
        &[hidden_size as u64],
    )?;
    expect_shape(
        "model.visual.merger.norm.bias",
        &get("model.visual.merger.norm.bias")?.shape,
        &[hidden_size as u64],
    )?;
    let fc1 = get("model.visual.merger.linear_fc1.weight")?;
    if fc1.shape.len() != 2 || fc1.shape[1] != fc1.shape[0] {
        bail!(
            "vision tensor 'model.visual.merger.linear_fc1.weight' has shape {:?}, expected a square [inner, inner]",
            fc1.shape
        );
    }
    let merger_inner = fc1.shape[0] as usize;
    if !merger_inner.is_multiple_of(hidden_size) {
        bail!(
            "vision merger inner dim {merger_inner} is not a multiple of hidden size {hidden_size}"
        );
    }
    let merge_area = merger_inner / hidden_size;
    let spatial_merge = (merge_area as f64).sqrt() as usize;
    if spatial_merge == 0 || spatial_merge * spatial_merge != merge_area {
        bail!(
            "vision merger inner/hidden ratio {merge_area} is not a perfect square (spatial merge area)"
        );
    }
    expect_shape(
        "model.visual.merger.linear_fc1.bias",
        &get("model.visual.merger.linear_fc1.bias")?.shape,
        &[merger_inner as u64],
    )?;
    let fc2 = get("model.visual.merger.linear_fc2.weight")?;
    if fc2.shape.len() != 2 || fc2.shape[0] != merger_inner as u64 || fc2.shape[1] == 0 {
        bail!(
            "vision tensor 'model.visual.merger.linear_fc2.weight' has shape {:?}, expected [{merger_inner}, out]",
            fc2.shape
        );
    }
    let out_dim = fc2.shape[1] as usize;
    expect_shape(
        "model.visual.merger.linear_fc2.bias",
        &get("model.visual.merger.linear_fc2.bias")?.shape,
        &[out_dim as u64],
    )?;

    // One dtype across the whole tower (the reference conversion is uniform BF16).
    for t in vision_tensors.values() {
        if t.dtype_name != dtype_name {
            bail!(
                "vision tensor '{}' has dtype {}, expected uniform {dtype_name}",
                t.name,
                t.dtype_name
            );
        }
    }

    Ok(Some(VisionTowerSpec {
        section: VISION_SECTION.to_string(),
        file_offset: sec.offset,
        section_bytes: sec.bytes,
        tensor_count: vision_tensors.len(),
        n_blocks,
        hidden_size,
        mlp_size,
        patch_size,
        temporal_patch,
        in_channels,
        pos_embed_len,
        spatial_merge,
        merger_inner,
        out_dim,
        dtype_name,
    }))
}

pub struct BasaltContainer {
    path: PathBuf,
    file: File,
    file_bytes: u64,
    sections: BTreeMap<String, SectionEntry>,
    geometry: LoopModelGeometry,
    qwen4_geometry: Option<Qwen4ModelGeometry>,
    dflash2: Option<Dflash2Geometry>,
    tensors: BTreeMap<String, TensorSpec>,
    dense_i8_tensors: BTreeMap<String, DenseI8TensorSpec>,
    experts: Vec<ExpertLayerSpec>,
    rsi_patch_tag: Option<String>,
    ple_mmap: Option<Arc<MmapRegion>>,
    ple_ram: Arc<OnceLock<AnonRegion>>,
    /// NVMe-backed PLE table reader (`BARBATOS_QWEN4_PLE_NVME_FILE`); when set, PLE rows are
    /// streamed from this file instead of the pack's `ple` section or GPU VRAM.
    ple_nvme: Option<Arc<PleNvmeReader>>,
    token_embd_mmap: Option<MmapRegion>,
    vision: Option<VisionTowerSpec>,
    vision_tensors: BTreeMap<String, TensorSpec>,
    vision_mmap: Option<MmapRegion>,
    ple_prewarm_stop: Arc<AtomicBool>,
    ple_ram_started: AtomicBool,
}

impl Drop for BasaltContainer {
    fn drop(&mut self) {
        self.ple_prewarm_stop.store(true, Ordering::Relaxed);
    }
}

impl BasaltContainer {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path).with_context(|| format!("opening {}", path.display()))?;
        let actual_len = file.metadata()?.len();
        if actual_len < HEADER_SIZE as u64 {
            bail!(
                "BASALTMF file {} is too small ({actual_len} B < {HEADER_SIZE} B header)",
                path.display()
            );
        }

        let mut hdr = [0u8; HEADER_SIZE];
        file_read_exact_at(&file, &mut hdr, 0).context("reading BASALTMF 64-byte header")?;

        if &hdr[0..8] != BASALTMF_MAGIC {
            bail!("invalid magic in {} (expected BASALTMF)", path.display());
        }
        let version = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
        if version != BASALTMF_VERSION {
            bail!("unsupported BASALTMF version {version} (expected {BASALTMF_VERSION})");
        }
        let n_sections = u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;
        if n_sections > MAX_SECTIONS {
            bail!("BASALTMF n_sections {n_sections} exceeds limit {MAX_SECTIONS}");
        }
        let file_bytes = u64::from_le_bytes(hdr[16..24].try_into().unwrap());
        if file_bytes != actual_len {
            bail!(
                "truncated or mismatched BASALTMF file {}: header says {file_bytes} B, disk has {actual_len} B",
                path.display()
            );
        }
        let toc_bytes = (n_sections as u64)
            .checked_mul(SECTION_ENTRY_SIZE as u64)
            .ok_or_else(|| anyhow!("BASALTMF TOC byte length overflow"))?;
        let toc_end = (HEADER_SIZE as u64)
            .checked_add(toc_bytes)
            .ok_or_else(|| anyhow!("BASALTMF TOC end offset overflow"))?;
        if toc_end > actual_len {
            bail!("BASALTMF TOC end ({toc_end} B) exceeds file size ({actual_len} B)");
        }

        let mut sections = BTreeMap::new();
        let mut occupied_ranges: Vec<(u64, u64, String)> = Vec::with_capacity(n_sections);
        for i in 0..n_sections {
            let mut ent = [0u8; SECTION_ENTRY_SIZE];
            let pos = (HEADER_SIZE as u64)
                .checked_add((i as u64) * (SECTION_ENTRY_SIZE as u64))
                .ok_or_else(|| anyhow!("BASALTMF TOC entry offset overflow"))?;
            file_read_exact_at(&file, &mut ent, pos)?;
            let nul = ent[..64].iter().position(|&b| b == 0).unwrap_or(64);
            let name = String::from_utf8(ent[..nul].to_vec())
                .with_context(|| format!("invalid UTF-8 in section {i} name"))?;
            if name.is_empty() {
                bail!("BASALTMF section {i} has empty name");
            }
            if sections.contains_key(&name) {
                bail!("duplicate BASALTMF section '{name}'");
            }
            let offset = u64::from_le_bytes(ent[64..72].try_into().unwrap());
            let bytes = u64::from_le_bytes(ent[72..80].try_into().unwrap());
            if offset % SECTION_ALIGN != 0 {
                bail!("section '{name}' offset {offset} is not 2 MiB aligned");
            }
            if offset < toc_end {
                bail!("section '{name}' offset {offset} overlaps header/TOC (ends at {toc_end})");
            }
            let end = offset
                .checked_add(bytes)
                .ok_or_else(|| anyhow!("section '{name}' offset+bytes overflow"))?;
            if end > actual_len {
                bail!("section '{name}' exceeds file size ({end} > {actual_len})");
            }
            if bytes > 0 {
                occupied_ranges.push((offset, end, name.clone()));
            }
            let mut sha256 = [0u8; 32];
            sha256.copy_from_slice(&ent[80..112]);
            sections.insert(
                name.clone(),
                SectionEntry {
                    name,
                    offset,
                    bytes,
                    sha256,
                },
            );
        }
        occupied_ranges.sort_by_key(|(start, _, _)| *start);
        for pair in occupied_ranges.windows(2) {
            let (s0, e0, n0) = &pair[0];
            let (s1, _e1, n1) = &pair[1];
            if *e0 > *s1 {
                bail!(
                    "overlapping BASALTMF sections '{n0}' ({s0}..{e0}) and '{n1}' (starts at {s1})"
                );
            }
        }

        let meta_sec = sections
            .get("meta")
            .ok_or_else(|| anyhow!("missing 'meta' section"))?;
        let meta_buf = read_section_verified_file(&file, meta_sec, MAX_METADATA_SECTION_BYTES)?;
        let meta: Value = serde_json::from_slice(&meta_buf).context("parsing meta JSON")?;

        let arch_str = meta
            .get("arch")
            .and_then(|v| v.as_str())
            .or_else(|| {
                meta.get("gguf_kv")
                    .and_then(|kv| kv.get("general.architecture"))
                    .and_then(|v| v.as_str())
            })
            .unwrap_or("unknown");
        if arch_str != "inkling2" && arch_str != "qwen4_moe" && arch_str != "qwen4exp" {
            bail!(
                "unsupported pack architecture '{arch_str}' (expected 'inkling2', 'qwen4_moe', or 'qwen4exp')"
            );
        }

        let kv = meta
            .get("gguf_kv")
            .and_then(|v| v.as_object())
            .ok_or_else(|| anyhow!("meta missing gguf_kv"))?;

        let (geometry, qwen4_geometry, dflash2, n_layers) = if arch_str == "qwen4_moe"
            || arch_str == "qwen4exp"
        {
            let is_exp = arch_str == "qwen4exp";
            let pfx = if is_exp { "qwen4exp" } else { "qwen4_moe" };
            let get_qu = |suffix: &str| -> Result<usize> {
                let key = format!("{pfx}.{suffix}");
                kv.get(&key)
                    .and_then(|v| v.as_u64())
                    .map(|x| x as usize)
                    .ok_or_else(|| anyhow!("missing gguf_kv '{key}'"))
            };
            let get_qf = |suffix: &str, default: f32| -> f32 {
                let key = format!("{pfx}.{suffix}");
                kv.get(&key)
                    .and_then(|v| v.as_f64())
                    .map(|x| x as f32)
                    .unwrap_or(default)
            };
            let n_layers = get_qu("block_count")?;
            let n_embd = get_qu("embedding_length")?;
            let n_vocab = get_qu("vocab_size")
                .ok()
                .or_else(|| {
                    kv.get("tokenizer.ggml.tokens")
                        .and_then(|v| v.as_array())
                        .map(|a| a.len())
                })
                .unwrap_or(248320);
            let context_length = get_qu("context_length").unwrap_or(1048576);
            let hc_count = if is_exp {
                get_qu("hyper_connection.count").unwrap_or(4)
            } else {
                get_qu("hc_count").unwrap_or(4)
            };
            let hc_lowrank = if is_exp {
                get_qu("hyper_connection.low_rank").unwrap_or(256)
            } else {
                get_qu("hc_lowrank").unwrap_or(256)
            };
            let n_head = get_qu("attention.head_count")?;
            let n_head_kv = get_qu("attention.head_count_kv")?;
            let head_dim = get_qu("attention.key_length")?;
            let rms_eps = get_qf("attention.layer_norm_rms_epsilon", 1e-6);
            let full_pattern: Vec<bool> = if let Some(arr) = kv
                .get("qwen4_moe.attention.full_pattern")
                .and_then(|v| v.as_array())
            {
                arr.iter()
                    .map(|x| x.as_bool().unwrap_or_else(|| x.as_u64().unwrap_or(0) != 0))
                    .collect()
            } else if let Some(arr) = kv
                .get("qwen4exp.attention.recurrent_layers")
                .and_then(|v| v.as_array())
            {
                arr.iter()
                    .map(|x| !x.as_bool().unwrap_or_else(|| x.as_u64().unwrap_or(0) != 0))
                    .collect()
            } else {
                bail!("missing qwen4_moe.attention.full_pattern / qwen4exp.attention.recurrent_layers");
            };
            if full_pattern.len() != n_layers {
                bail!(
                    "full_pattern length {} != n_layers {}",
                    full_pattern.len(),
                    n_layers
                );
            }
            let (loop_start, loop_end, loop_passes, loop_alpha, loop_blend) = if is_exp {
                (
                    get_qu("loop.start").unwrap_or(0),
                    get_qu("loop.end").unwrap_or(0),
                    get_qu("loop.count").unwrap_or(1),
                    get_qf("loop.alpha", 0.0),
                    kv.get("qwen4exp.loop.blend")
                        .and_then(|v| v.as_str())
                        .unwrap_or("none")
                        .to_string(),
                )
            } else {
                (
                    get_qu("loop.start").unwrap_or(16),
                    get_qu("loop.end").unwrap_or(24),
                    get_qu("loop.count").unwrap_or(2),
                    get_qf("loop.alpha", 0.35),
                    kv.get("qwen4_moe.loop.blend")
                        .and_then(|v| v.as_str())
                        .unwrap_or("exit")
                        .to_string(),
                )
            };
            let n_expert = get_qu("expert_count").unwrap_or(256);
            let n_expert_used = get_qu("expert_used_count").unwrap_or(8);
            let n_ff_exp = get_qu("expert_feed_forward_length").unwrap_or(512);
            let n_ff_shared = if is_exp {
                get_qu("expert_shared_feed_forward_length").unwrap_or(512)
            } else {
                get_qu("shared_expert_feed_forward_length").unwrap_or(512)
            };

            let (qvisits, num_linear_visits, num_full_visits) = Qwen4ModelGeometry::build_visits(
                n_layers,
                loop_start,
                loop_end,
                loop_passes,
                &full_pattern,
            );
            let parse_i64_arr = |key: &str| -> Option<Vec<i64>> {
                kv.get(key)
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().filter_map(|x| x.as_i64()).collect())
            };
            let ple_multipliers = parse_i64_arr("qwen4exp.ple.layer_multipliers")
                .filter(|v| v.len() == 3)
                .map(|v| [v[0], v[1], v[2]]);
            let ple_offsets = parse_i64_arr("qwen4exp.ple.head_offsets")
                .filter(|v| v.len() == 16)
                .map(|v| v.try_into().unwrap());
            let ple_vocab_sizes = parse_i64_arr("qwen4exp.ple.head_vocab_sizes")
                .filter(|v| v.len() == 16)
                .map(|v| v.try_into().unwrap());

            let ple = if let Some(sec) = sections.get("ple") {
                let dim = kv
                    .get("qwen4_moe.ple.embed_dim")
                    .and_then(|v| v.as_u64())
                    .map(|v| (v as usize) / 16)
                    .unwrap_or(128);
                let row_bytes = kv
                    .get("qwen4_moe.ple.row_bytes")
                    .and_then(|v| v.as_u64())
                    .map(usize::try_from)
                    .transpose()
                    .map_err(|_| anyhow!("qwen4_moe.ple.row_bytes overflows usize"))?
                    .unwrap_or(72);
                if dim == 0 || dim % 32 != 0 {
                    bail!("invalid PLE dim {dim} (must be positive multiple of 32)");
                }
                let q4_row_bytes = (dim / 32)
                    .checked_mul(18)
                    .ok_or_else(|| anyhow!("PLE Q4_0 row byte calculation overflow"))?;
                let q8_row_bytes = (dim / 32)
                    .checked_mul(34)
                    .ok_or_else(|| anyhow!("PLE Q8_0 row byte calculation overflow"))?;
                let bf16_row_bytes = dim
                    .checked_mul(2)
                    .ok_or_else(|| anyhow!("PLE BF16 row byte calculation overflow"))?;
                if row_bytes == 0
                    || row_bytes > MAX_PLE_ROW_BYTES
                    || (row_bytes != q4_row_bytes
                        && row_bytes != q8_row_bytes
                        && row_bytes != bf16_row_bytes)
                {
                    bail!(
                        "invalid PLE row_bytes {row_bytes} (expected {q4_row_bytes} for Q4_0, {q8_row_bytes} for Q8_0, or {bf16_row_bytes} for BF16, max {MAX_PLE_ROW_BYTES})"
                    );
                }
                let total_rows = kv
                    .get("qwen4_moe.ple.total_rows")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(sec.bytes / (row_bytes as u64));
                let ple_bytes_needed = total_rows
                    .checked_mul(row_bytes as u64)
                    .ok_or_else(|| anyhow!("PLE total_rows * row_bytes overflow"))?;
                if ple_bytes_needed > sec.bytes {
                    bail!(
                        "PLE table size ({total_rows} * {row_bytes} = {ple_bytes_needed} B) exceeds 'ple' section bytes ({})",
                        sec.bytes
                    );
                }
                Some(PleTableSpec {
                    section: "ple".to_string(),
                    file_offset: sec.offset,
                    total_rows,
                    dim,
                    row_bytes,
                    layer_idx: get_qu("ple.layer_idx").unwrap_or(1),
                    ngram_size: get_qu("ple.ngram_size").unwrap_or(3),
                    heads_per_ngram: get_qu("ple.heads_per_ngram").unwrap_or(8),
                    conv_kernel: get_qu("ple.conv_kernel").unwrap_or(4),
                    conv_dilation: get_qu("ple.conv_dilation").unwrap_or(3),
                    multipliers: ple_multipliers,
                    offsets: ple_offsets,
                    vocab_sizes: ple_vocab_sizes,
                })
            } else if let (Some(gguf_sec), Some(ple_t)) = (
                sections.get("gguf"),
                meta.get("tensors")
                    .and_then(|t| t.get("per_layer_token_embd.weight")),
            ) {
                let rel_off = ple_t.get("offset").and_then(|v| v.as_u64()).unwrap_or(0);
                let t_bytes = ple_t.get("bytes").and_then(|v| v.as_u64()).unwrap_or(0);
                let shape: Vec<u64> = ple_t
                    .get("shape")
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().filter_map(|x| x.as_u64()).collect())
                    .unwrap_or_default();
                let dim = shape.first().copied().unwrap_or(128) as usize;
                let total_rows = shape.get(1).copied().unwrap_or(0);
                let type_id = ple_t.get("type_id").and_then(|v| v.as_i64()).unwrap_or(8) as i32;
                if dim == 0 || !dim.is_multiple_of(32) {
                    bail!("invalid gguf PLE dim {dim} (must be positive multiple of 32)");
                }
                let row_bytes = match type_id {
                    2 => (dim / 32) * 18, // Q4_0
                    8 => (dim / 32) * 34, // Q8_0
                    30 => dim * 2,        // BF16
                    other => bail!("unsupported per_layer_token_embd.weight type_id {other}"),
                };
                if row_bytes > MAX_PLE_ROW_BYTES {
                    bail!("gguf PLE row_bytes {row_bytes} exceeds MAX_PLE_ROW_BYTES {MAX_PLE_ROW_BYTES}");
                }
                let need = total_rows
                    .checked_mul(row_bytes as u64)
                    .ok_or_else(|| anyhow!("gguf PLE byte span overflow"))?;
                let rel_end = rel_off
                    .checked_add(t_bytes)
                    .ok_or_else(|| anyhow!("gguf PLE offset+bytes overflow"))?;
                if need > t_bytes || rel_end > gguf_sec.bytes {
                    bail!(
                        "gguf PLE table ({total_rows}x{row_bytes}={need} B) out of bounds for tensor/gguf"
                    );
                }
                let file_offset = gguf_sec
                    .offset
                    .checked_add(rel_off)
                    .ok_or_else(|| anyhow!("gguf PLE file_offset overflow"))?;
                let layer_idx = kv
                    .get("qwen4exp.ple.layers")
                    .and_then(|v| v.as_array())
                    .and_then(|a| a.first())
                    .and_then(|x| x.as_u64())
                    .map(|x| x as usize)
                    .unwrap_or(1);
                Some(PleTableSpec {
                    section: "gguf".to_string(),
                    file_offset,
                    total_rows,
                    dim,
                    row_bytes,
                    layer_idx,
                    ngram_size: get_qu("ple.ngram_size").unwrap_or(3),
                    heads_per_ngram: get_qu("ple.heads_per_ngram").unwrap_or(8),
                    conv_kernel: get_qu("ple.conv_kernel").unwrap_or(4),
                    conv_dilation: get_qu("ple.conv_dilation").unwrap_or(3),
                    multipliers: ple_multipliers,
                    offsets: ple_offsets,
                    vocab_sizes: ple_vocab_sizes,
                })
            } else {
                None
            };

            let model_name = meta
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("Qwen4-35B-A3B-Looped")
                .to_string();

            let indexer_compress_ratio = if is_exp {
                kv.get("qwen4exp.attention.compress_ratios")
                    .and_then(|v| v.as_array())
                    .and_then(|a| a.iter().filter_map(|x| x.as_u64()).find(|&c| c > 0))
                    .map(|c| c as usize)
                    .unwrap_or(4)
            } else {
                get_qu("indexer.compress_ratio").unwrap_or(4)
            };

            let bos_token_id = get_qu("bos_token_id")
                .ok()
                .or_else(|| {
                    kv.get("tokenizer.ggml.bos_token_id")
                        .and_then(|v| v.as_u64())
                        .map(|x| x as usize)
                })
                .unwrap_or(248044) as u32;
            let eos_token_id = get_qu("ple.eos_token_id")
                .ok()
                .or_else(|| get_qu("eos_token_id").ok())
                .or_else(|| {
                    kv.get("tokenizer.ggml.eos_token_id")
                        .and_then(|v| v.as_u64())
                        .map(|x| x as usize)
                })
                .unwrap_or(248044) as u32;

            let qg = Qwen4ModelGeometry {
                model_name: model_name.clone(),
                n_layers,
                n_embd,
                n_vocab,
                context_length,
                hc_count,
                hc_lowrank,
                n_head,
                n_head_kv,
                head_dim,
                rms_eps,
                full_pattern: full_pattern.clone(),
                rope_dim: get_qu("rope.dimension_count").unwrap_or(64),
                rope_theta: get_qf("rope.freq_base", 10_000_000.0),
                indexer_n_heads: if is_exp {
                    get_qu("attention.indexer.head_count").unwrap_or(4)
                } else {
                    get_qu("indexer.head_count").unwrap_or(4)
                },
                indexer_kv_heads: get_qu("indexer.head_count_kv").unwrap_or(1),
                indexer_head_dim: if is_exp {
                    get_qu("attention.indexer.key_length").unwrap_or(128)
                } else {
                    get_qu("indexer.head_dim").unwrap_or(128)
                },
                indexer_compress_ratio,
                indexer_budget: if is_exp {
                    get_qu("attention.indexer.top_k").unwrap_or(2048)
                } else {
                    get_qu("indexer.budget").unwrap_or(2048)
                },
                ssm_key_heads: if is_exp {
                    get_qu("ssm.group_count").unwrap_or(16)
                } else {
                    get_qu("ssm.key_head_count").unwrap_or(16)
                },
                ssm_val_heads: if is_exp {
                    get_qu("ssm.time_step_rank").unwrap_or(32)
                } else {
                    get_qu("ssm.value_head_count").unwrap_or(32)
                },
                ssm_head_dim: if is_exp {
                    get_qu("ssm.state_size").unwrap_or(128)
                } else {
                    get_qu("ssm.head_dim").unwrap_or(128)
                },
                ssm_conv_kernel: get_qu("ssm.conv_kernel").unwrap_or(4),
                n_expert,
                n_expert_used,
                n_ff_exp,
                n_ff_shared,
                bos_token_id,
                eos_token_id,
                image_token_id: kv
                    .get("qwen4_moe.image_token_id")
                    .or_else(|| kv.get("qwen4exp.ple.image_token_id"))
                    .and_then(|v| v.as_i64())
                    .map(|x| x as i32),
                loop_start,
                loop_end,
                loop_passes,
                loop_alpha,
                loop_blend,
                ple,
                visits: qvisits,
                num_linear_visits,
                num_full_visits,
            };

            let swa_pattern: Vec<bool> = full_pattern.iter().map(|&f| !f).collect();
            let (visits, fv, sv) = LoopModelGeometry::build_visits(
                n_layers,
                loop_start,
                loop_end,
                loop_passes,
                &swa_pattern,
            );
            let compat_geom = LoopModelGeometry {
                arch: ModelArch::Qwen4Moe,
                model_name,
                n_layers,
                n_embd,
                n_vocab,
                unpadded_vocab: n_vocab,
                n_head,
                n_head_kv,
                head_dim,
                sliding_window: 0,
                swa_pattern,
                rel_len: 0,
                rel_extent: 0,
                conv_len: qg.ssm_conv_kernel,
                attn_res_block_size: 0,
                qk_clip: 0.0,
                rel_clip: 0.0,
                log_floor: 0.0,
                log_alpha: 0.0,
                rms_eps,
                n_expert,
                n_expert_used,
                n_ff_exp,
                expert_scale: 1.0,
                gate_softcap: 0.0,
                up_softcap: 0.0,
                logit_softcap: 0.0,
                loop_start,
                loop_end,
                loop_passes,
                gate_rank: hc_lowrank,
                context_length,
                image_token_id: qg.image_token_id,
                visits,
                num_full_visits: fv,
                num_swa_visits: sv,
            };
            (compat_geom, Some(qg), None, n_layers)
        } else {
            let get_u = |suffix: &str| -> Result<usize> {
                let key = format!("inkling2.{suffix}");
                kv.get(&key)
                    .and_then(|v| v.as_u64())
                    .map(|x| x as usize)
                    .ok_or_else(|| anyhow!("missing gguf_kv '{key}'"))
            };
            let get_f = |suffix: &str, default: f32| -> f32 {
                let key = format!("inkling2.{suffix}");
                kv.get(&key)
                    .and_then(|v| v.as_f64())
                    .map(|x| x as f32)
                    .unwrap_or(default)
            };

            let n_layers = get_u("block_count")?;
            let n_embd = get_u("embedding_length")?;
            let n_head = get_u("attention.head_count")?;
            let n_head_kv = get_u("attention.head_count_kv")?;
            let head_dim = get_u("attention.key_length")?;
            let sliding_window = get_u("attention.sliding_window")?;
            let loop_start = get_u("loop.start")?;
            let loop_end = get_u("loop.end")?;
            let loop_passes = get_u("loop.count")?;
            let gate_rank = get_u("loop.gate_rank")?;
            let n_expert = get_u("expert_count")?;
            let n_expert_used = get_u("expert_used_count")?;
            let n_ff_exp = get_u("expert_feed_forward_length")?;
            let context_length = get_u("context_length")?;
            let n_vocab = get_u("vocab_size").unwrap_or(201024);
            let unpadded_vocab = kv
                .get("tokenizer.ggml.tokens")
                .and_then(|v| v.as_array())
                .map(|a| a.len())
                .unwrap_or(200058);

            let swa_pattern: Vec<bool> = kv
                .get("inkling2.attention.sliding_window_pattern")
                .and_then(|v| v.as_array())
                .ok_or_else(|| anyhow!("missing sliding_window_pattern"))?
                .iter()
                .map(|x| x.as_bool().unwrap_or_else(|| x.as_u64().unwrap_or(0) != 0))
                .collect();
            if swa_pattern.len() != n_layers {
                bail!(
                    "sliding_window_pattern length {} != n_layers {}",
                    swa_pattern.len(),
                    n_layers
                );
            }

            let (visits, num_full_visits, num_swa_visits) = LoopModelGeometry::build_visits(
                n_layers,
                loop_start,
                loop_end,
                loop_passes,
                &swa_pattern,
            );

            let model_name = meta
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("Inkling 2 Mini")
                .to_string();

            let geometry = LoopModelGeometry {
                arch: ModelArch::Inkling2Loop,
                model_name,
                n_layers,
                n_embd,
                n_vocab,
                unpadded_vocab,
                n_head,
                n_head_kv,
                head_dim,
                sliding_window,
                swa_pattern,
                rel_len: get_u("attention.relative_length").unwrap_or(16),
                rel_extent: get_u("attention.relative_extent").unwrap_or(1024),
                conv_len: get_u("shortconv.l_cache").unwrap_or(4),
                attn_res_block_size: get_u("attn_res.block_size").unwrap_or(6),
                qk_clip: get_f("attention.qk_clip", 22.627417),
                rel_clip: get_f("attention.relative_clip", 8.0),
                log_floor: get_f("attention.log_scale_floor", 8192.0),
                log_alpha: get_f("attention.log_scale_alpha", 0.1),
                rms_eps: get_f("attention.layer_norm_rms_epsilon", 1e-6),
                n_expert,
                n_expert_used,
                n_ff_exp,
                expert_scale: get_f("expert_weights_scale", 8.0),
                gate_softcap: get_f("expert_gate_softcap", 4.0),
                up_softcap: get_f("expert_up_softcap", 25.0),
                logit_softcap: get_f("final_logit_softcapping", 30.0),
                loop_start,
                loop_end,
                loop_passes,
                gate_rank,
                context_length,
                image_token_id: kv
                    .get("inkling2.image_token_id")
                    .and_then(|v| v.as_i64())
                    .map(|x| x as i32),
                visits,
                num_full_visits,
                num_swa_visits,
            };

            let dflash2 = if kv.contains_key("inkling2.dflash2.block_count") {
                Some(Dflash2Geometry {
                    block_count: get_u("dflash2.block_count")?,
                    block_size: get_u("dflash2.block_size").unwrap_or(8),
                    head_count: get_u("dflash2.attention.head_count").unwrap_or(32),
                    head_count_kv: get_u("dflash2.attention.head_count_kv").unwrap_or(8),
                    head_dim: get_u("dflash2.attention.key_length").unwrap_or(128),
                    feed_forward_length: get_u("dflash2.feed_forward_length").unwrap_or(6912),
                    sliding_window: get_u("dflash2.sliding_window").unwrap_or(2048),
                    mask_token_id: get_u("dflash2.mask_token_id").unwrap_or(200056) as u32,
                    selector_rank: get_u("dflash2.selector_rank").unwrap_or(256),
                    selector_top_k: get_u("dflash2.selector_top_k").unwrap_or(16),
                    conv_group: get_u("dflash2.conv_group").unwrap_or(16),
                    conv_kernel: get_u("dflash2.conv_kernel").unwrap_or(2),
                    rope_base: get_f("dflash2.rope.freq_base", 10000.0),
                    rms_eps: get_f("dflash2.attention.layer_norm_rms_epsilon", 1e-6),
                    logit_softcap: get_f("dflash2.logit_softcap", 30.0),
                    target_layers: kv
                        .get("inkling2.dflash2.target_layers")
                        .and_then(|v| v.as_array())
                        .map(|arr| {
                            arr.iter()
                                .filter_map(|x| x.as_u64().map(|u| u as usize))
                                .collect::<Vec<_>>()
                        })
                        .filter(|v| v.len() == 4)
                        .unwrap_or_else(|| vec![5, 23, 41, 48]),
                })
            } else {
                None
            };
            (geometry, None, dflash2, n_layers)
        };

        // Parse meta.tensors with strict section bounds & checked arithmetic
        let mut tensors = BTreeMap::new();
        if let Some(tmap) = meta.get("tensors").and_then(|v| v.as_object()) {
            for (name, val) in tmap {
                let sec_name = val
                    .get("section")
                    .and_then(|v| v.as_str())
                    .unwrap_or("gguf");
                let sec = sections.get(sec_name).ok_or_else(|| {
                    anyhow!("tensor '{name}' references unknown section '{sec_name}'")
                })?;
                let rel_off = val.get("offset").and_then(|v| v.as_u64()).unwrap_or(0);
                let bytes = val.get("bytes").and_then(|v| v.as_u64()).unwrap_or(0);
                let rel_end = rel_off
                    .checked_add(bytes)
                    .ok_or_else(|| anyhow!("tensor '{name}' offset+bytes overflow"))?;
                if rel_end > sec.bytes {
                    bail!(
                        "tensor '{name}' range {rel_off}..{rel_end} exceeds section '{sec_name}' size {}",
                        sec.bytes
                    );
                }
                let file_offset = sec
                    .offset
                    .checked_add(rel_off)
                    .ok_or_else(|| anyhow!("tensor '{name}' file_offset overflow"))?;
                let type_id = val.get("type_id").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
                let dtype_name = val
                    .get("type")
                    .and_then(|v| v.as_str())
                    .unwrap_or("UNKNOWN")
                    .to_string();
                let shape = val
                    .get("shape")
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().filter_map(|x| x.as_u64()).collect())
                    .unwrap_or_default();
                tensors.insert(
                    name.clone(),
                    TensorSpec {
                        name: name.clone(),
                        dtype_name,
                        type_id,
                        shape,
                        section: sec_name.to_string(),
                        file_offset,
                        bytes,
                    },
                );
            }
        }

        // Enumerate the optional vision tower from the `vision/mmproj` tensor
        // table (additive: packs without enumerated vision tensors load exactly
        // as before). Cross-check the merger output width against the Qwen4
        // embedding width when both are known.
        let vision_tensors: BTreeMap<String, TensorSpec> = tensors
            .iter()
            .filter(|(_, t)| t.section == VISION_SECTION)
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let vision = derive_vision_tower(&sections, &vision_tensors)?;
        if let (Some(vs), Some(qg)) = (&vision, &qwen4_geometry) {
            if vs.out_dim != qg.n_embd {
                bail!(
                    "vision merger output dim {} != Qwen4 embedding length {}",
                    vs.out_dim,
                    qg.n_embd
                );
            }
        }
        let vision_mmap = vision
            .as_ref()
            .and_then(|vs| MmapRegion::map_section(&file, vs.file_offset, vs.section_bytes));

        // Parse optional `meta.dense_i8.tensors` (per-row scaled int8 projections)
        let mut dense_i8_tensors = BTreeMap::new();
        if let Some(d8_obj) = meta.get("dense_i8").and_then(|v| v.as_object()) {
            let sec_name = d8_obj
                .get("section")
                .and_then(|v| v.as_str())
                .unwrap_or("dense_i8");
            if let (Some(sec), Some(tmap)) = (
                sections.get(sec_name),
                d8_obj.get("tensors").and_then(|v| v.as_object()),
            ) {
                for (name, val) in tmap {
                    let in_dim = val.get("in").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                    let out_dim = val.get("out").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                    let codes_rel = val.get("offset").and_then(|v| v.as_u64()).unwrap_or(0);
                    let scales_rel = val
                        .get("scales_offset")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0);
                    let codes_bytes = (in_dim as u64)
                        .checked_mul(out_dim as u64)
                        .ok_or_else(|| anyhow!("dense_i8 '{name}' codes byte length overflow"))?;
                    let scales_bytes = (out_dim as u64)
                        .checked_mul(4)
                        .ok_or_else(|| anyhow!("dense_i8 '{name}' scales byte length overflow"))?;
                    let codes_end = codes_rel
                        .checked_add(codes_bytes)
                        .ok_or_else(|| anyhow!("dense_i8 '{name}' codes end overflow"))?;
                    let scales_end = scales_rel
                        .checked_add(scales_bytes)
                        .ok_or_else(|| anyhow!("dense_i8 '{name}' scales end overflow"))?;
                    if codes_end > sec.bytes || scales_end > sec.bytes {
                        bail!(
                            "dense_i8 '{name}' exceeds section '{sec_name}' size {}",
                            sec.bytes
                        );
                    }
                    dense_i8_tensors.insert(
                        name.clone(),
                        DenseI8TensorSpec {
                            name: name.clone(),
                            in_dim,
                            out_dim,
                            codes_file_offset: sec.offset.checked_add(codes_rel).ok_or_else(
                                || anyhow!("dense_i8 '{name}' codes file_offset overflow"),
                            )?,
                            scales_file_offset: sec.offset.checked_add(scales_rel).ok_or_else(
                                || anyhow!("dense_i8 '{name}' scales file_offset overflow"),
                            )?,
                        },
                    );
                }
            }
        }

        // Parse experts.layout (SHA-256 verified + checked section bounds)
        let exp_sec = sections
            .get("experts")
            .ok_or_else(|| anyhow!("missing 'experts' section"))?;
        let layout_sec = sections
            .get("experts.layout")
            .ok_or_else(|| anyhow!("missing 'experts.layout' section"))?;
        let layout_buf = read_section_verified_file(&file, layout_sec, MAX_METADATA_SECTION_BYTES)?;
        let layout_str = String::from_utf8(layout_buf).context("decoding experts.layout")?;
        let n_expert_u64 = geometry.n_expert as u64;
        let mut experts = vec![None; n_layers];
        for line in layout_str.lines() {
            let t = line.trim();
            if t.is_empty() || t.starts_with('#') {
                continue;
            }
            let parts: Vec<&str> = t.split_whitespace().collect();
            if parts.len() < 5 {
                bail!("malformed experts.layout line: '{t}'");
            }
            let layer: usize = parts[0].parse()?;
            let gu_type: i32 = parts[1].parse()?;
            let d_type: i32 = parts[2].parse()?;
            let section_offset: u64 = parts[3].parse()?;
            let blob_bytes: u64 = parts[4].parse()?;
            if layer >= n_layers {
                bail!("experts.layout layer {layer} out of range");
            }
            if experts[layer].is_some() {
                bail!("duplicate layer {layer} in experts.layout");
            }
            let layer_bytes = n_expert_u64
                .checked_mul(blob_bytes)
                .ok_or_else(|| anyhow!("experts.layout layer {layer} byte span overflow"))?;
            let sec_end = section_offset
                .checked_add(layer_bytes)
                .ok_or_else(|| anyhow!("experts.layout layer {layer} section end overflow"))?;
            if sec_end > exp_sec.bytes {
                bail!(
                    "experts.layout layer {layer} range {section_offset}..{sec_end} exceeds 'experts' section size {}",
                    exp_sec.bytes
                );
            }
            let file_offset = exp_sec
                .offset
                .checked_add(section_offset)
                .ok_or_else(|| anyhow!("experts.layout layer {layer} file_offset overflow"))?;
            experts[layer] = Some(ExpertLayerSpec {
                layer,
                gu_type,
                d_type,
                section_offset,
                file_offset,
                blob_bytes,
            });
        }
        let experts: Vec<ExpertLayerSpec> = experts
            .into_iter()
            .enumerate()
            .map(|(l, e)| e.ok_or_else(|| anyhow!("experts.layout missing layer {l}")))
            .collect::<Result<_>>()?;

        let rsi_patch_tag = meta
            .pointer("/rsi_patch/tag")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        let ple_prewarm_stop = Arc::new(AtomicBool::new(false));
        let ple_ram = Arc::new(OnceLock::new());
        let ple_mmap = qwen4_geometry
            .as_ref()
            .and_then(|qg| qg.ple.as_ref())
            .and_then(|ple_spec| {
                let ple_bytes = ple_spec.total_rows.checked_mul(ple_spec.row_bytes as u64)?;
                Some(Arc::new(MmapRegion::map_section(
                    &file,
                    ple_spec.file_offset,
                    ple_bytes,
                )?))
            });

        let token_embd_mmap = tensors
            .get("token_embd.weight")
            .and_then(|spec| MmapRegion::map_section(&file, spec.file_offset, spec.bytes));

        // Optional NVMe-backed PLE n-gram table: `BARBATOS_QWEN4_PLE_NVME_FILE=<path>`.
        // The file is a raw row-major table (`total_rows` rows) streamed on demand so the
        // table occupies neither VRAM nor anonymous RAM.
        let ple_nvme = match std::env::var(ENV_QWEN4_PLE_NVME_FILE) {
            Ok(p) if !p.trim().is_empty() => {
                let p = p.trim().to_string();
                let ple_spec = qwen4_geometry
                    .as_ref()
                    .and_then(|qg| qg.ple.as_ref())
                    .ok_or_else(|| {
                        anyhow!(
                            "{ENV_QWEN4_PLE_NVME_FILE}={p} set, but pack has no Qwen4 PLE geometry"
                        )
                    })?;
                let reader = PleNvmeReader::open(Path::new(&p), ple_spec.total_rows, ple_spec.dim)?;
                Some(Arc::new(reader))
            }
            _ => None,
        };

        Ok(Self {
            path,
            file,
            file_bytes,
            sections,
            geometry,
            qwen4_geometry,
            dflash2,
            tensors,
            dense_i8_tensors,
            experts,
            rsi_patch_tag,
            ple_mmap,
            ple_ram,
            ple_nvme,
            token_embd_mmap,
            vision,
            vision_tensors,
            vision_mmap,
            ple_prewarm_stop,
            ple_ram_started: AtomicBool::new(false),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn file(&self) -> &File {
        &self.file
    }

    pub fn file_bytes(&self) -> u64 {
        self.file_bytes
    }

    pub fn sections(&self) -> &BTreeMap<String, SectionEntry> {
        &self.sections
    }

    /// Release OS page cache for non-PLE weight sections (`experts`, `gguf`, `vision/mmproj`)
    /// after uploading them to VRAM so the mmap'd `ple` table stays hot in host RAM.
    /// Carefully preserves the exact byte range of the PLE table even when embedded inside `"gguf"`.
    pub fn drop_weights_page_cache(&self) {
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::io::AsRawFd;
            extern "C" {
                fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
            }
            const POSIX_FADV_DONTNEED: i32 = 4;
            let fd = self.file.as_raw_fd();
            // Compute protected byte range for host-resident PLE table (aligned outward to 4 KiB).
            let ple_range: Option<(u64, u64)> = self
                .qwen4_geometry
                .as_ref()
                .and_then(|qg| qg.ple.as_ref())
                .and_then(|p| {
                    let bytes = p.total_rows.checked_mul(p.row_bytes as u64)?;
                    let start = p.file_offset & !4095u64;
                    let end = p.file_offset.checked_add(bytes)?.saturating_add(4095) & !4095u64;
                    Some((start, end))
                });
            let fadvise_drop = |start: u64, end: u64| {
                if end > start && (end - start) >= (1 << 20) {
                    unsafe {
                        let _ = posix_fadvise(
                            fd,
                            start as i64,
                            (end - start) as i64,
                            POSIX_FADV_DONTNEED,
                        );
                    }
                }
            };
            for (name, sec) in &self.sections {
                if name == "ple" || sec.bytes < (1 << 20) {
                    continue;
                }
                let s0 = sec.offset;
                let s1 = sec.offset.saturating_add(sec.bytes);
                if let Some((p0, p1)) = ple_range {
                    if s1 <= p0 || s0 >= p1 {
                        fadvise_drop(s0, s1);
                    } else {
                        if s0 < p0 {
                            fadvise_drop(s0, p0);
                        }
                        if s1 > p1 {
                            fadvise_drop(p1, s1);
                        }
                    }
                } else {
                    fadvise_drop(s0, s1);
                }
            }
        }
    }

    /// Asynchronously loads the offloaded Qwen4 PLE table into anonymous host RAM (`AnonRegion`)
    /// so random per-step PLE gathers never suffer NVMe page faults or `kswapd` clean file-cache
    /// eviction under high-order allocation pressure. Called once after GPU weights finish loading.
    ///
    /// Controlled by `BARBATOS_PLE_RAM`:
    /// - `"0"` / `"false"`: disabled (stays on `ple_mmap`)
    /// - `"1"` / `"true"`: forced on
    /// - unset (default): auto-enabled on Linux when `MemAvailable >= ple_bytes + 12 GiB`
    ///
    /// Streams the raw offloaded Qwen4 PLE table (`"ple"` section) sequentially in `chunk_bytes`
    /// slices to `on_chunk(byte_offset, bytes)`, evicting each chunk from Linux page cache via
    /// `POSIX_FADV_DONTNEED` immediately after read so uploading the 10.73 GiB table straight to
    /// GPU VRAM keeps peak host RAM at ~1 chunk (~16 MiB).
    pub fn stream_ple_section_chunks<F>(&self, chunk_bytes: usize, mut on_chunk: F) -> Result<usize>
    where
        F: FnMut(usize, &[u8]) -> Result<()>,
    {
        let ple_spec = self
            .qwen4_geometry
            .as_ref()
            .and_then(|qg| qg.ple.as_ref())
            .ok_or_else(|| anyhow!("pack has no offloaded 'ple' section"))?;
        let ple_bytes_u64 = ple_spec
            .total_rows
            .checked_mul(ple_spec.row_bytes as u64)
            .ok_or_else(|| anyhow!("PLE table byte size overflow"))?;
        let ple_bytes =
            usize::try_from(ple_bytes_u64).map_err(|_| anyhow!("PLE table size exceeds usize"))?;
        let end = ple_spec
            .file_offset
            .checked_add(ple_bytes_u64)
            .ok_or_else(|| anyhow!("PLE file offset overflow"))?;
        if end > self.file_bytes {
            bail!(
                "PLE section range {}..{} exceeds container size {}",
                ple_spec.file_offset,
                end,
                self.file_bytes
            );
        }
        let step = chunk_bytes.max(1024 * 1024);
        let mut buf = vec![0u8; step.min(ple_bytes.max(1))];
        let mut pos = 0usize;
        while pos < ple_bytes {
            let take = (ple_bytes - pos).min(buf.len());
            let foff = ple_spec.file_offset + pos as u64;
            file_read_exact_at(&self.file, &mut buf[..take], foff)?;
            on_chunk(pos, &buf[..take])?;
            #[cfg(target_os = "linux")]
            {
                use std::os::unix::io::AsRawFd;
                extern "C" {
                    fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
                }
                const POSIX_FADV_DONTNEED: i32 = 4;
                unsafe {
                    let _ = posix_fadvise(
                        self.file.as_raw_fd(),
                        foff as i64,
                        take as i64,
                        POSIX_FADV_DONTNEED,
                    );
                }
            }
            pos += take;
        }
        Ok(ple_bytes)
    }

    /// True when the PLE table is streamed on demand from `BARBATOS_QWEN4_PLE_NVME_FILE`.
    pub fn ple_nvme_active(&self) -> bool {
        self.ple_nvme.is_some()
    }

    /// NVMe PLE table stats `(rows_read, cache_hits)` when the NVMe reader is active.
    pub fn ple_nvme_stats(&self) -> Option<(u64, u64)> {
        self.ple_nvme
            .as_ref()
            .map(|r| (r.rows_read(), r.cache_hits()))
    }

    pub fn start_ple_ram_cache(&self) {
        if self.ple_nvme.is_some() {
            // NVMe-backed table: never load the pack's PLE section into anonymous RAM.
            return;
        }
        if self.ple_ram_started.swap(true, Ordering::AcqRel) {
            return;
        }
        let Some(ple_spec) = self.qwen4_geometry.as_ref().and_then(|qg| qg.ple.as_ref()) else {
            return;
        };
        let Some(ple_bytes_u64) = ple_spec.total_rows.checked_mul(ple_spec.row_bytes as u64) else {
            return;
        };
        let Ok(ple_bytes) = usize::try_from(ple_bytes_u64) else {
            return;
        };
        let mode = std::env::var("BARBATOS_PLE_RAM").ok();
        let enable = match mode.as_deref() {
            Some("0") | Some("false") | Some("FALSE") => false,
            Some("1") | Some("true") | Some("TRUE") => true,
            _ => {
                if cfg!(target_os = "linux") {
                    const HEADROOM: u64 = 12 * 1024 * 1024 * 1024;
                    linux_mem_available_bytes()
                        .is_some_and(|avail| avail >= ple_bytes_u64.saturating_add(HEADROOM))
                } else {
                    false
                }
            }
        };
        if !enable {
            return;
        }
        let Ok(file_clone) = self.file.try_clone() else {
            return;
        };
        let ple_off = ple_spec.file_offset;
        let stop = Arc::clone(&self.ple_prewarm_stop);
        let ple_ram = Arc::clone(&self.ple_ram);
        let _ = std::thread::Builder::new()
            .name("barbatos-ple-ram".to_string())
            .spawn(move || {
                let t0 = std::time::Instant::now();
                let Some(mut buf) = AnonRegion::alloc(ple_bytes) else {
                    eprintln!("[ple-ram] AnonRegion::alloc({ple_bytes}) failed; staying on mmap");
                    return;
                };
                let dst = buf.as_mut_slice();
                const CHUNK: usize = 16 * 1024 * 1024;
                let mut pos = 0usize;
                while pos < ple_bytes {
                    if stop.load(Ordering::Relaxed) {
                        return;
                    }
                    let take = (ple_bytes - pos).min(CHUNK);
                    let foff = ple_off + pos as u64;
                    if let Err(e) = file_read_exact_at(&file_clone, &mut dst[pos..pos + take], foff) {
                        eprintln!("[ple-ram] read failed at +{pos}: {e}; staying on mmap");
                        return;
                    }
                    // Immediately drop the file's page-cache copy of this chunk so peak host RAM
                    // stays strictly 1x ple_bytes (10.7 GiB), never 2x!
                    #[cfg(target_os = "linux")]
                    {
                        use std::os::unix::io::AsRawFd;
                        extern "C" {
                            fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
                        }
                        const POSIX_FADV_DONTNEED: i32 = 4;
                        unsafe {
                            let _ = posix_fadvise(
                                file_clone.as_raw_fd(),
                                foff as i64,
                                take as i64,
                                POSIX_FADV_DONTNEED,
                            );
                        }
                    }
                    pos += take;
                }
                if !stop.load(Ordering::Relaxed) {
                    let secs = t0.elapsed().as_secs_f64();
                    let gib = ple_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
                    let _ = ple_ram.set(buf);
                    eprintln!(
                        "[ple-ram] cached {gib:.2} GiB PLE table in anonymous RAM in {secs:.2}s ({:.2} GiB/s)",
                        gib / secs.max(1e-6)
                    );
                }
            });
    }

    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    /// Vision tower spec when the pack enumerates a `vision/mmproj` tower.
    pub fn vision_tower(&self) -> Option<&VisionTowerSpec> {
        self.vision.as_ref()
    }

    /// Tensor table restricted to the `vision/mmproj` section (empty without a tower).
    pub fn vision_tensors(&self) -> &BTreeMap<String, TensorSpec> {
        &self.vision_tensors
    }

    pub fn vision_tensor(&self, name: &str) -> Option<&TensorSpec> {
        self.vision_tensors.get(name)
    }

    /// Read-only mmap over the whole `vision/mmproj` section, when mapped.
    pub fn vision_mmap(&self) -> Option<&MmapRegion> {
        self.vision_mmap.as_ref()
    }

    pub fn rsi_patch_tag(&self) -> Option<&str> {
        self.rsi_patch_tag.as_deref()
    }

    pub fn read_section(&self, name: &str) -> Result<Vec<u8>> {
        let sec = self
            .sections
            .get(name)
            .ok_or_else(|| anyhow!("missing section '{name}'"))?;
        let len = usize::try_from(sec.bytes)
            .map_err(|_| anyhow!("section '{name}' size {} overflows usize", sec.bytes))?;
        let mut buf = vec![0u8; len];
        file_read_exact_at(&self.file, &mut buf, sec.offset)?;
        Ok(buf)
    }

    fn read_section_verified(&self, name: &str, max_bytes: u64) -> Result<Vec<u8>> {
        let sec = self
            .sections
            .get(name)
            .ok_or_else(|| anyhow!("missing section '{name}'"))?;
        read_section_verified_file(&self.file, sec, max_bytes)
    }

    /// Streams a section in 8 MiB chunks and checks its SHA-256 against the container TOC.
    pub fn verify_section_sha256(&self, name: &str) -> Result<bool> {
        let sec = self
            .sections
            .get(name)
            .ok_or_else(|| anyhow!("missing section '{name}'"))?;
        let mut hasher = Sha256::new();
        let mut chunk = vec![0u8; 8 * 1024 * 1024];
        let mut remaining = sec.bytes;
        let mut off = sec.offset;
        while remaining > 0 {
            let take = remaining.min(chunk.len() as u64) as usize;
            file_read_exact_at(&self.file, &mut chunk[..take], off)?;
            hasher.update(&chunk[..take]);
            off += take as u64;
            remaining -= take as u64;
        }
        let digest: [u8; 32] = hasher.finalize().into();
        Ok(digest == sec.sha256)
    }

    pub fn read_exact_at(&self, file_offset: u64, dst: &mut [u8]) -> Result<()> {
        file_read_exact_at(&self.file, dst, file_offset)
            .with_context(|| format!("reading {} bytes at offset {file_offset}", dst.len()))
    }

    pub fn dense_i8_tensor(&self, name: &str) -> Option<&DenseI8TensorSpec> {
        self.dense_i8_tensors.get(name)
    }

    /// Read a per-row scaled `dense_i8` tensor directly into Q8_0 SoA `[qs_all | ds_all]`.
    pub fn read_dense_i8_as_q8_0_soa(&self, name: &str) -> Result<Vec<u8>> {
        let spec = self
            .dense_i8_tensors
            .get(name)
            .ok_or_else(|| anyhow!("dense_i8 tensor '{name}' not found"))?;
        if spec.in_dim == 0 || spec.in_dim % 32 != 0 {
            bail!(
                "dense_i8 tensor '{name}' in_dim={} must be a positive multiple of 32",
                spec.in_dim
            );
        }
        let blocks_per_row = spec.in_dim / 32;
        let qs_total = spec
            .out_dim
            .checked_mul(spec.in_dim)
            .ok_or_else(|| anyhow!("dense_i8 '{name}' qs_total overflow"))?;
        let ds_total = spec
            .out_dim
            .checked_mul(blocks_per_row)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| anyhow!("dense_i8 '{name}' ds_total overflow"))?;
        let mut soa = vec![0u8; qs_total + ds_total];
        let (qs_dst, ds_dst) = soa.split_at_mut(qs_total);
        self.read_exact_at(spec.codes_file_offset, qs_dst)?;
        let mut scales_raw = vec![0u8; spec.out_dim * 4];
        self.read_exact_at(spec.scales_file_offset, &mut scales_raw)?;
        for r in 0..spec.out_dim {
            let s = f32::from_le_bytes(scales_raw[r * 4..(r + 1) * 4].try_into().unwrap());
            let d16 = f32_to_f16_bits(s).to_le_bytes();
            let row_ds = &mut ds_dst[r * blocks_per_row * 2..(r + 1) * blocks_per_row * 2];
            for b in 0..blocks_per_row {
                row_ds[b * 2] = d16[0];
                row_ds[b * 2 + 1] = d16[1];
            }
        }
        Ok(soa)
    }

    /// Host-side gather & dequantize for `token_embd.weight` (supports Q8_0 and BF16 with 0 VRAM!).
    pub fn read_token_embd_rows_f32(&self, token_ids: &[u32], dst_f32: &mut [f32]) -> Result<()> {
        let spec = self
            .tensors
            .get("token_embd.weight")
            .ok_or_else(|| anyhow!("tensor 'token_embd.weight' not found"))?;
        let h_dim = self.geometry.n_embd;
        let n_vocab = self.geometry.n_vocab;
        if dst_f32.len() != token_ids.len() * h_dim {
            bail!(
                "token_embd dst_f32 len {} != {} * {}",
                dst_f32.len(),
                token_ids.len(),
                h_dim
            );
        }
        let (row_bytes, is_q8) = match spec.type_id {
            8 => ((h_dim / 32) * 34, true),
            30 => (h_dim * 2, false),
            other => bail!("unsupported token_embd.weight type_id {other}"),
        };
        let mmap_bytes = self.token_embd_mmap.as_ref().map(|m| m.as_slice());
        let mut scratch = if mmap_bytes.is_none() {
            vec![0u8; row_bytes]
        } else {
            Vec::new()
        };
        for (i, &tid) in token_ids.iter().enumerate() {
            let t = (tid as usize).min(n_vocab.saturating_sub(1));
            let rel = t * row_bytes;
            let src: &[u8] = if let Some(mb) = mmap_bytes {
                if rel + row_bytes > mb.len() {
                    bail!("token_embd row {t} out of mmap bounds");
                }
                &mb[rel..rel + row_bytes]
            } else {
                self.read_exact_at(spec.file_offset + rel as u64, &mut scratch)?;
                &scratch
            };
            let out = &mut dst_f32[i * h_dim..(i + 1) * h_dim];
            if is_q8 {
                for b in 0..(h_dim / 32) {
                    let blk = &src[b * 34..(b + 1) * 34];
                    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    let base = b * 32;
                    for j in 0..32 {
                        out[base + j] = (blk[2 + j] as i8) as f32 * d;
                    }
                }
            } else {
                for j in 0..h_dim {
                    let u = u16::from_le_bytes([src[j * 2], src[j * 2 + 1]]);
                    out[j] = f32::from_bits((u as u32) << 16);
                }
            }
        }
        Ok(())
    }
}

#[inline]
fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (14 - e);
        return sign | ((m + 1) >> 1) as u16;
    }
    let m = (mant + 0x0000_1000) >> 13;
    if m >= 0x0400 {
        return sign | (((e + 1) as u16) << 10);
    }
    sign | ((e as u16) << 10) | (m as u16)
}

#[inline]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as i32;
    let frac = (bits & 0x03ff) as u32;
    let f_bits = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            let mut m = frac;
            let mut e = -14i32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            (sign << 31) | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xff << 23) | (frac << 13)
    } else {
        (sign << 31) | (((exp - 15 + 127) as u32) << 23) | (frac << 13)
    };
    f32::from_bits(f_bits)
}

impl ModelPack for BasaltContainer {
    fn arch(&self) -> ModelArch {
        self.geometry.arch
    }

    fn geometry(&self) -> &LoopModelGeometry {
        &self.geometry
    }

    fn qwen4_geometry(&self) -> Option<&Qwen4ModelGeometry> {
        self.qwen4_geometry.as_ref()
    }

    fn vision_tower(&self) -> Option<&VisionTowerSpec> {
        self.vision.as_ref()
    }

    fn dflash2_geometry(&self) -> Option<&Dflash2Geometry> {
        self.dflash2.as_ref()
    }

    fn tensor_meta(&self, name: &str) -> Option<&TensorSpec> {
        self.tensors.get(name)
    }

    fn expert_layer(&self, layer: usize) -> Option<&ExpertLayerSpec> {
        self.experts.get(layer)
    }

    fn read_tensor_into(&self, name: &str, dst: &mut [u8]) -> Result<()> {
        let spec = self
            .tensors
            .get(name)
            .ok_or_else(|| anyhow!("tensor '{name}' not found"))?;
        if dst.len() as u64 != spec.bytes {
            bail!(
                "tensor '{name}' buffer size {} != expected {}",
                dst.len(),
                spec.bytes
            );
        }
        self.read_exact_at(spec.file_offset, dst)
    }

    fn read_expert_blob_into(&self, layer: usize, expert: usize, dst: &mut [u8]) -> Result<()> {
        let spec = self
            .experts
            .get(layer)
            .ok_or_else(|| anyhow!("layer {layer} out of range"))?;
        if expert >= self.geometry.n_expert {
            bail!(
                "expert {expert} out of range (n_expert={})",
                self.geometry.n_expert
            );
        }
        if dst.len() as u64 != spec.blob_bytes {
            bail!(
                "expert ({layer},{expert}) buffer size {} != expected {}",
                dst.len(),
                spec.blob_bytes
            );
        }
        let delta = (expert as u64)
            .checked_mul(spec.blob_bytes)
            .ok_or_else(|| anyhow!("expert ({layer},{expert}) offset overflow"))?;
        let off = spec
            .file_offset
            .checked_add(delta)
            .ok_or_else(|| anyhow!("expert ({layer},{expert}) file_offset overflow"))?;
        let end = off
            .checked_add(spec.blob_bytes)
            .ok_or_else(|| anyhow!("expert ({layer},{expert}) end offset overflow"))?;
        if end > self.file_bytes {
            bail!(
                "expert ({layer},{expert}) range {off}..{end} exceeds container size {}",
                self.file_bytes
            );
        }
        self.read_exact_at(off, dst)
    }

    fn read_ple_rows_q4_0(&self, row_ids: &[u64], dst_f32: &mut [f32]) -> Result<()> {
        if let Some(ref nvme) = self.ple_nvme {
            return nvme.read_rows_f32(row_ids, dst_f32);
        }
        let qg = self
            .qwen4_geometry
            .as_ref()
            .ok_or_else(|| anyhow!("not a qwen4_moe pack"))?;
        let ple = qg
            .ple
            .as_ref()
            .ok_or_else(|| anyhow!("pack has no offloaded 'ple' section"))?;
        let dim = ple.dim; // 128
        let row_bytes = ple.row_bytes; // 72 (Q4_0) or 136 (Q8_0)
        if dim == 0 || dim % 32 != 0 {
            bail!("invalid PLE dim {dim} (must be positive multiple of 32)");
        }
        let q4_row_bytes = (dim / 32)
            .checked_mul(18)
            .ok_or_else(|| anyhow!("PLE Q4_0 row bytes overflow"))?;
        let q8_row_bytes = (dim / 32)
            .checked_mul(34)
            .ok_or_else(|| anyhow!("PLE Q8_0 row bytes overflow"))?;
        let bf16_row_bytes = dim
            .checked_mul(2)
            .ok_or_else(|| anyhow!("PLE BF16 row bytes overflow"))?;
        if row_bytes == 0
            || row_bytes > MAX_PLE_ROW_BYTES
            || (row_bytes != q4_row_bytes
                && row_bytes != q8_row_bytes
                && row_bytes != bf16_row_bytes)
        {
            bail!(
                "invalid PLE row_bytes {row_bytes} (expected {q4_row_bytes} for Q4_0, {q8_row_bytes} for Q8_0, or {bf16_row_bytes} for BF16)"
            );
        }
        let is_bf16 = row_bytes == bf16_row_bytes;
        let is_q8 = row_bytes == q8_row_bytes;
        let expected_dst = row_ids
            .len()
            .checked_mul(dim)
            .ok_or_else(|| anyhow!("PLE dst_f32 length overflow"))?;
        if dst_f32.len() != expected_dst {
            bail!(
                "PLE dst_f32 len {} != {} * {}",
                dst_f32.len(),
                row_ids.len(),
                dim
            );
        }
        let mmap_bytes = self
            .ple_ram
            .get()
            .map(|r| r.as_slice())
            .or_else(|| self.ple_mmap.as_ref().map(|m| m.as_slice()));
        let decode_slice = |rids: &[u64], out_slice: &mut [f32]| -> Result<()> {
            let mut raw = [0u8; MAX_PLE_ROW_BYTES];
            for (i, &rid) in rids.iter().enumerate() {
                if rid >= ple.total_rows {
                    bail!("PLE row_id {rid} >= total_rows {}", ple.total_rows);
                }
                #[cfg(target_arch = "x86_64")]
                if let Some(mb) = mmap_bytes {
                    if i + 8 < rids.len() {
                        let next_rid = rids[i + 8];
                        if next_rid < ple.total_rows {
                            if let Some(next_rel) = usize::try_from(next_rid)
                                .ok()
                                .and_then(|r| r.checked_mul(row_bytes))
                            {
                                if next_rel
                                    .checked_add(row_bytes)
                                    .is_some_and(|end| end <= mb.len())
                                {
                                    unsafe {
                                        core::arch::x86_64::_mm_prefetch(
                                            mb.as_ptr().add(next_rel) as *const i8,
                                            core::arch::x86_64::_MM_HINT_T0,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
                let src: &[u8] = if let Some(mb) = mmap_bytes {
                    let rel = usize::try_from(rid)
                        .ok()
                        .and_then(|r| r.checked_mul(row_bytes))
                        .ok_or_else(|| anyhow!("PLE row_id {rid} offset overflow"))?;
                    let rel_end = rel
                        .checked_add(row_bytes)
                        .ok_or_else(|| anyhow!("PLE row_id {rid} end offset overflow"))?;
                    if rel_end > mb.len() {
                        bail!(
                            "PLE row_id {rid} slice {rel}..{rel_end} out of bounds for mmap len {}",
                            mb.len()
                        );
                    }
                    &mb[rel..rel_end]
                } else {
                    let row_off = rid
                        .checked_mul(row_bytes as u64)
                        .ok_or_else(|| anyhow!("PLE row_id {rid} byte offset overflow"))?;
                    let off = ple
                        .file_offset
                        .checked_add(row_off)
                        .ok_or_else(|| anyhow!("PLE file_offset overflow for row_id {rid}"))?;
                    let off_end = off
                        .checked_add(row_bytes as u64)
                        .ok_or_else(|| anyhow!("PLE read end overflow for row_id {rid}"))?;
                    if off_end > self.file_bytes {
                        bail!(
                            "PLE row_id {rid} range {off}..{off_end} exceeds container size {}",
                            self.file_bytes
                        );
                    }
                    file_read_exact_at(&self.file, &mut raw[..row_bytes], off)?;
                    &raw[..row_bytes]
                };
                let out = &mut out_slice[i * dim..(i + 1) * dim];
                if is_bf16 {
                    for j in 0..dim {
                        let bits = u16::from_le_bytes([src[j * 2], src[j * 2 + 1]]);
                        out[j] = f32::from_bits((bits as u32) << 16);
                    }
                } else if is_q8 {
                    for b in 0..(dim / 32) {
                        let blk = &src[b * 34..(b + 1) * 34];
                        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                        let base = b * 32;
                        for j in 0..32 {
                            out[base + j] = (blk[2 + j] as i8) as f32 * d;
                        }
                    }
                } else {
                    for b in 0..(dim / 32) {
                        let blk = &src[b * 18..(b + 1) * 18];
                        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                        let base = b * 32;
                        for j in 0..16 {
                            let byte = blk[2 + j];
                            let lo = ((byte & 0x0f) as i32) - 8;
                            let hi = ((byte >> 4) as i32) - 8;
                            out[base + j] = (lo as f32) * d;
                            out[base + j + 16] = (hi as f32) * d;
                        }
                    }
                }
            }
            Ok(())
        };
        if row_ids.len() >= 1024 {
            let n_threads = std::thread::available_parallelism()
                .map(|n| n.get().min(16))
                .unwrap_or(8);
            let chunk_rows = row_ids.len().div_ceil(n_threads);
            let mut results: Vec<Result<()>> = Vec::with_capacity(n_threads);
            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(n_threads);
                let mut out_rem = dst_f32;
                let mut idx = 0usize;
                while idx < row_ids.len() {
                    let take = (row_ids.len() - idx).min(chunk_rows);
                    let r_chunk = &row_ids[idx..idx + take];
                    let (o_chunk, o_next) = out_rem.split_at_mut(take * dim);
                    out_rem = o_next;
                    idx += take;
                    handles.push(s.spawn(move || decode_slice(r_chunk, o_chunk)));
                }
                for h in handles {
                    results.push(
                        h.join()
                            .map_err(|_| anyhow!("PLE parallel reader thread panicked"))
                            .and_then(|r| r),
                    );
                }
            });
            for r in results {
                r?;
            }
        } else {
            decode_slice(row_ids, dst_f32)?;
        }
        Ok(())
    }

    fn tokenizer_assets(&self) -> Result<TokenizerAssets> {
        let read_req = |name: &str| -> Result<String> {
            let bytes = self.read_section_verified(name, MAX_METADATA_SECTION_BYTES)?;
            String::from_utf8(bytes).with_context(|| format!("invalid UTF-8 in '{name}'"))
        };
        let read_opt = |name: &str| -> Result<Option<String>> {
            if !self.sections.contains_key(name) {
                return Ok(None);
            }
            Ok(Some(read_req(name)?))
        };

        let tokenizer_json = read_req("tokenizer/tokenizer.json")?;
        let vocab_json = read_req("tokenizer/vocab.json")?;
        let merges_txt = read_req("tokenizer/merges.txt")?;
        let token_type_json = read_opt("tokenizer/token_type.json")?;
        let chat_template_jinja = read_opt("tokenizer/chat_template.jinja")?.unwrap_or_default();
        let tiktoken_model = read_opt("tokenizer/tiktoken.model")?;
        let tokenizer_config_json = read_opt("tokenizer/tokenizer_config.json")?;
        Ok(TokenizerAssets {
            tokenizer_json,
            vocab_json,
            merges_txt,
            token_type_json,
            chat_template_jinja,
            tiktoken_model,
            tokenizer_config_json,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::atomic::AtomicU64;

    fn unique_tmp_basalt(tag: &str) -> PathBuf {
        static CTR: AtomicU64 = AtomicU64::new(0);
        let id = CTR.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "barbatos_loader_{}_{}_{}.basalt",
            std::process::id(),
            tag,
            id
        ))
    }

    fn write_synthetic_basalt(
        path: &Path,
        sections: &[(&str, Vec<u8>)],
        tamper_section: Option<&str>,
    ) {
        let mut file_bytes = Vec::new();
        // Reserve header + TOC rounded up to 2 MiB alignment
        let mut cursor = SECTION_ALIGN as usize;
        let mut entries = Vec::new();
        for (name, data) in sections {
            let off = cursor as u64;
            let mut sha: [u8; 32] = Sha256::digest(data).into();
            if tamper_section == Some(*name) {
                sha[0] ^= 0xff;
            }
            entries.push((*name, off, data.len() as u64, sha));
            let padded =
                (data.len() + (SECTION_ALIGN as usize) - 1) & !((SECTION_ALIGN as usize) - 1);
            cursor += padded.max(SECTION_ALIGN as usize);
        }
        file_bytes.resize(cursor, 0u8);
        file_bytes[0..8].copy_from_slice(BASALTMF_MAGIC);
        file_bytes[8..12].copy_from_slice(&BASALTMF_VERSION.to_le_bytes());
        file_bytes[12..16].copy_from_slice(&(sections.len() as u32).to_le_bytes());
        let total_len = file_bytes.len() as u64;
        file_bytes[16..24].copy_from_slice(&total_len.to_le_bytes());
        for (i, (name, off, len, sha)) in entries.iter().enumerate() {
            let base = HEADER_SIZE + i * SECTION_ENTRY_SIZE;
            let nb = name.as_bytes();
            file_bytes[base..base + nb.len()].copy_from_slice(nb);
            file_bytes[base + 64..base + 72].copy_from_slice(&off.to_le_bytes());
            file_bytes[base + 72..base + 80].copy_from_slice(&len.to_le_bytes());
            file_bytes[base + 80..base + 112].copy_from_slice(sha);
            let data = &sections[i].1;
            file_bytes[*off as usize..(*off as usize) + data.len()].copy_from_slice(data);
        }
        let mut f = File::create(path).unwrap();
        f.write_all(&file_bytes).unwrap();
    }

    #[test]
    fn open_verifies_meta_sha256_and_ple_bounds() {
        let meta_good_ple = serde_json::json!({
            "arch": "qwen4_moe",
            "name": "test-qwen4",
            "gguf_kv": {
                "qwen4_moe.block_count": 1,
                "qwen4_moe.embedding_length": 64,
                "qwen4_moe.attention.head_count": 4,
                "qwen4_moe.attention.head_count_kv": 2,
                "qwen4_moe.attention.key_length": 16,
                "qwen4_moe.attention.full_pattern": [true],
                "qwen4_moe.expert_count": 2,
                "qwen4_moe.ple.total_rows": 100,
                "qwen4_moe.ple.row_bytes": 72,
                "qwen4_moe.ple.embed_dim": 2048
            }
        });
        let layout = b"0 40 40 0 64\n".to_vec();
        let experts = vec![0u8; 128];

        // 1. Tampered `meta` SHA-256 must fail automatically inside open().
        let p_tamper = unique_tmp_basalt("tamper_meta");
        write_synthetic_basalt(
            &p_tamper,
            &[
                ("meta", serde_json::to_vec(&meta_good_ple).unwrap()),
                ("experts.layout", layout.clone()),
                ("experts", experts.clone()),
                ("ple", vec![0u8; 100 * 72]),
            ],
            Some("meta"),
        );
        let err = BasaltContainer::open(&p_tamper)
            .err()
            .expect("tampered meta must fail");
        assert!(
            err.to_string().contains("SHA-256"),
            "unexpected error: {err}"
        );
        let _ = std::fs::remove_file(&p_tamper);

        // 2. Out-of-bounds PLE total_rows * row_bytes > ple section bytes must fail at open().
        let p_ple_oob = unique_tmp_basalt("ple_oob");
        write_synthetic_basalt(
            &p_ple_oob,
            &[
                ("meta", serde_json::to_vec(&meta_good_ple).unwrap()),
                ("experts.layout", layout.clone()),
                ("experts", experts.clone()),
                ("ple", vec![0u8; 10 * 72]), // only 10 rows, meta claims 100!
            ],
            None,
        );
        let err = BasaltContainer::open(&p_ple_oob)
            .err()
            .expect("OOB PLE must fail");
        assert!(
            err.to_string().contains("PLE table size"),
            "unexpected error: {err}"
        );
        let _ = std::fs::remove_file(&p_ple_oob);

        // 3. PLE row_bytes > 72 must fail at open() (preventing stack buffer OOB).
        let mut meta_bad_rb = meta_good_ple.clone();
        meta_bad_rb["gguf_kv"]["qwen4_moe.ple.row_bytes"] = serde_json::json!(128);
        let p_ple_rb = unique_tmp_basalt("ple_rb");
        write_synthetic_basalt(
            &p_ple_rb,
            &[
                ("meta", serde_json::to_vec(&meta_bad_rb).unwrap()),
                ("experts.layout", layout),
                ("experts", experts),
                ("ple", vec![0u8; 100 * 128]),
            ],
            None,
        );
        let err = BasaltContainer::open(&p_ple_rb)
            .err()
            .expect("row_bytes > 72 must fail");
        assert!(
            err.to_string().contains("row_bytes"),
            "unexpected error: {err}"
        );
        let _ = std::fs::remove_file(&p_ple_rb);
    }

    #[test]
    fn loop_build_visits_handles_zero_passes_and_clamps_bounds() {
        let swa = vec![false; 4];
        let (visits, full, swa_cnt) = LoopModelGeometry::build_visits(4, 10, 20, 0, &swa);
        assert_eq!(visits.len(), 4);
        assert_eq!(full, 4);
        assert_eq!(swa_cnt, 0);
    }

    #[test]
    fn open_live_inkling2_pack_and_verify_geometry() {
        let Ok(live_pack) = std::env::var("BARBATOS_TEST_PACK") else {
            return;
        };
        if !Path::new(&live_pack).exists() {
            return;
        }
        let pack = BasaltContainer::open(&live_pack).expect("open live BASALTMF v2 pack");
        let g = pack.geometry();
        assert_eq!(g.n_layers, 24);
        assert_eq!(g.n_embd, 2304);
        assert_eq!(g.n_head, 24);
        assert_eq!(g.n_head_kv, 8);
        assert_eq!(g.head_dim, 128);
        assert_eq!(g.loop_start, 6);
        assert_eq!(g.loop_end, 18);
        assert_eq!(g.loop_passes, 3);
        assert_eq!(g.visits.len(), 48);
        assert_eq!(g.num_full_visits, 8);
        assert_eq!(g.num_swa_visits, 40);
        assert_eq!(g.full_kv_bytes_per_token_fp8(), 16 * 1024);

        // Verify loop anchor mapping: L11 p0/p1 -> L11 p2, L17 p0/p1 -> L17 p2
        let full_visits: Vec<_> = g.visits.iter().filter(|v| !v.is_swa).collect();
        assert_eq!(full_visits.len(), 8);
        assert_eq!(full_visits[0].layer, 5);
        assert_eq!(full_visits[0].anchor_full_visit_idx, None);
        assert_eq!(full_visits[1].layer, 11); // pass 0
        assert_eq!(full_visits[1].anchor_full_visit_idx, Some(5)); // pass 2 of L11
        assert_eq!(full_visits[2].layer, 17); // pass 0
        assert_eq!(full_visits[2].anchor_full_visit_idx, Some(6)); // pass 2 of L17
        assert_eq!(full_visits[7].layer, 23);

        // Verify NVFP4 L0-19 & Q8_0 L20-23 expert layout
        assert_eq!(pack.expert_layer(0).unwrap().gu_type, 40);
        assert_eq!(pack.expert_layer(0).unwrap().blob_bytes, 4_478_992);
        assert_eq!(pack.expert_layer(20).unwrap().gu_type, 8);
        assert_eq!(pack.expert_layer(20).unwrap().blob_bytes, 8_460_288);

        // Verify SHA-256 on metadata & tokenizer sections (fast)
        for sec in [
            "meta",
            "experts.layout",
            "tokenizer/chat_template.jinja",
            "tokenizer/tokenizer.json",
        ] {
            assert!(
                pack.verify_section_sha256(sec).unwrap(),
                "SHA-256 mismatch on {sec}"
            );
        }

        // Verify reading one expert blob & one dense tensor works
        let mut exp0 = vec![0u8; 4_478_992];
        pack.read_expert_blob_into(0, 0, &mut exp0).unwrap();
        let mut norm0 = vec![0u8; 2304 * 4];
        pack.read_tensor_into("blk.0.attn_norm.weight", &mut norm0)
            .unwrap();
        assert!(pack.dflash2_geometry().is_some());
    }

    #[test]
    fn open_qwen4_looped_pack_and_verify_ple_and_sha256() {
        let Ok(qwen_pack) = std::env::var("BARBATOS_TEST_QWEN4_PACK") else {
            return;
        };
        if !Path::new(&qwen_pack).exists() {
            return;
        }
        let pack = BasaltContainer::open(&qwen_pack).expect("open Qwen4 BASALTMF v2 pack");
        assert_eq!(pack.arch(), ModelArch::Qwen4Moe);
        let qg = pack.qwen4_geometry().expect("qwen4_geometry");
        assert_eq!(qg.n_layers, 40);
        assert_eq!(qg.n_embd, 2048);
        assert_eq!(qg.hc_count, 4);
        assert_eq!(qg.hc_lowrank, 256);
        assert_eq!(qg.n_expert, 256);
        assert_eq!(qg.n_expert_used, 8);
        assert_eq!(qg.n_ff_exp, 512);
        assert_eq!(qg.loop_start, 16);
        assert_eq!(qg.loop_end, 24);
        assert_eq!(qg.loop_passes, 2);
        assert!((qg.loop_alpha - 0.35).abs() < 1e-6);
        assert_eq!(qg.visits.len(), 48);
        assert_eq!(qg.num_linear_visits, 36);
        assert_eq!(qg.num_full_visits, 12);

        // Verify NVFP4 L0..35 & Q8_0 L36..39
        assert_eq!(pack.expert_layer(0).unwrap().gu_type, 40);
        assert_eq!(pack.expert_layer(0).unwrap().blob_bytes, 1_769_488);
        assert_eq!(pack.expert_layer(36).unwrap().gu_type, 8);
        assert_eq!(pack.expert_layer(36).unwrap().blob_bytes, 3_342_336);

        // Verify SHA-256 on metadata, experts.layout, and tokenizer sections
        for sec in [
            "meta",
            "experts.layout",
            "tokenizer/tiktoken.model",
            "tokenizer/tokenizer_config.json",
        ] {
            assert!(
                pack.verify_section_sha256(sec).unwrap(),
                "SHA-256 mismatch on {sec}"
            );
        }

        // Verify offloaded PLE Q4_0 row read (16 rows = 2048 floats, 0 VRAM!)
        let mut ple_vec = vec![0.0f32; 16 * 128];
        let row_ids: [u64; 16] = [
            0,
            1,
            42,
            1000,
            123456,
            999999,
            5_000_000,
            10_000_000,
            25_000_000,
            50_000_000,
            75_000_000,
            100_000_000,
            120_000_000,
            140_000_000,
            155_000_000,
            160_003_583,
        ];
        pack.read_ple_rows_q4_0(&row_ids, &mut ple_vec).unwrap();
        assert!(ple_vec.iter().all(|v| v.is_finite()));
        assert!(ple_vec.iter().any(|&v| v.abs() > 1e-5));

        // Verify tokenizer loads cleanly from pack sections
        let assets = pack.tokenizer_assets().unwrap();
        let tok = crate::Qwen4Tokenizer::from_assets(&assets).unwrap();
        assert_eq!(tok.vocab_size(), 248_320);
    }

    /// (name, stored shape) pairs for a synthetic Qwen3-VL tower with `n_blocks` blocks.
    fn vision_tensor_shapes(n_blocks: usize) -> Vec<(String, Vec<u64>)> {
        let mut v: Vec<(String, Vec<u64>)> = Vec::new();
        v.push((
            "model.visual.patch_embed.proj.weight".to_string(),
            vec![16, 16, 2, 3, 1152],
        ));
        v.push(("model.visual.patch_embed.proj.bias".to_string(), vec![1152]));
        v.push((
            "model.visual.pos_embed.weight".to_string(),
            vec![1152, 2304],
        ));
        for i in 0..n_blocks {
            let p = format!("model.visual.blocks.{i}");
            v.push((format!("{p}.attn.qkv.weight"), vec![1152, 3456]));
            v.push((format!("{p}.attn.qkv.bias"), vec![3456]));
            v.push((format!("{p}.attn.proj.weight"), vec![1152, 1152]));
            v.push((format!("{p}.attn.proj.bias"), vec![1152]));
            v.push((format!("{p}.mlp.linear_fc1.weight"), vec![1152, 4304]));
            v.push((format!("{p}.mlp.linear_fc1.bias"), vec![4304]));
            v.push((format!("{p}.mlp.linear_fc2.weight"), vec![4304, 1152]));
            v.push((format!("{p}.mlp.linear_fc2.bias"), vec![1152]));
            v.push((format!("{p}.norm1.weight"), vec![1152]));
            v.push((format!("{p}.norm1.bias"), vec![1152]));
            v.push((format!("{p}.norm2.weight"), vec![1152]));
            v.push((format!("{p}.norm2.bias"), vec![1152]));
        }
        v.push(("model.visual.merger.norm.weight".to_string(), vec![1152]));
        v.push(("model.visual.merger.norm.bias".to_string(), vec![1152]));
        v.push((
            "model.visual.merger.linear_fc1.weight".to_string(),
            vec![4608, 4608],
        ));
        v.push((
            "model.visual.merger.linear_fc1.bias".to_string(),
            vec![4608],
        ));
        v.push((
            "model.visual.merger.linear_fc2.weight".to_string(),
            vec![4608, 2048],
        ));
        v.push((
            "model.visual.merger.linear_fc2.bias".to_string(),
            vec![2048],
        ));
        v
    }

    fn synthetic_qwen4_meta(with_vision: bool, drop_tensor: Option<&str>) -> serde_json::Value {
        let mut meta = serde_json::json!({
            "arch": "qwen4_moe",
            "name": "test-qwen4-vision",
            "gguf_kv": {
                "qwen4_moe.block_count": 1,
                "qwen4_moe.embedding_length": 2048,
                "qwen4_moe.attention.head_count": 4,
                "qwen4_moe.attention.head_count_kv": 2,
                "qwen4_moe.attention.key_length": 16,
                "qwen4_moe.attention.full_pattern": [true],
                "qwen4_moe.expert_count": 2,
                "qwen4_moe.ple.total_rows": 100,
                "qwen4_moe.ple.row_bytes": 72,
                "qwen4_moe.ple.embed_dim": 2048
            }
        });
        if with_vision {
            let mut tmap = serde_json::Map::new();
            let mut off = 0u64;
            for (name, shape) in vision_tensor_shapes(2) {
                if Some(name.as_str()) == drop_tensor {
                    continue;
                }
                tmap.insert(
                    name,
                    serde_json::json!({
                        "section": "vision/mmproj",
                        "offset": off,
                        "bytes": 16,
                        "type_id": 30,
                        "type": "BF16",
                        "shape": shape,
                    }),
                );
                off += 16;
            }
            meta["tensors"] = serde_json::Value::Object(tmap);
        }
        meta
    }

    fn write_synthetic_vision_pack(path: &Path, meta: &serde_json::Value, with_vision: bool) {
        let mut sections: Vec<(&str, Vec<u8>)> = vec![
            ("meta", serde_json::to_vec(meta).unwrap()),
            ("experts.layout", b"0 40 40 0 64\n".to_vec()),
            ("experts", vec![0u8; 128]),
            ("ple", vec![0u8; 100 * 72]),
        ];
        if with_vision {
            sections.push(("vision/mmproj", vec![0u8; 4096]));
        }
        write_synthetic_basalt(path, &sections, None);
    }

    #[test]
    fn open_synthetic_qwen4_pack_with_vision_tower() {
        let meta = synthetic_qwen4_meta(true, None);
        let path = unique_tmp_basalt("vision_ok");
        write_synthetic_vision_pack(&path, &meta, true);
        let pack = BasaltContainer::open(&path).expect("open synthetic vision pack");
        // Text path is unaffected by the tower's presence.
        assert_eq!(pack.arch(), ModelArch::Qwen4Moe);
        assert!(pack.qwen4_geometry().is_some());

        let vs = pack.vision_tower().expect("vision tower spec");
        assert_eq!(vs.section, "vision/mmproj");
        assert_eq!(vs.section_bytes, 4096);
        assert_eq!(vs.tensor_count, 33);
        assert_eq!(vs.n_blocks, 2);
        assert_eq!(vs.hidden_size, 1152);
        assert_eq!(vs.mlp_size, 4304);
        assert_eq!(vs.patch_size, 16);
        assert_eq!(vs.temporal_patch, 2);
        assert_eq!(vs.in_channels, 3);
        assert_eq!(vs.pos_embed_len, 2304);
        assert_eq!(vs.spatial_merge, 2);
        assert_eq!(vs.merger_inner, 4608);
        assert_eq!(vs.out_dim, 2048);
        assert_eq!(vs.dtype_name, "BF16");

        // The ModelPack trait surface agrees with the inherent accessors.
        let via_trait: &dyn ModelPack = &pack;
        assert_eq!(via_trait.vision_tower().unwrap().n_blocks, 2);

        // Tensor table: dedicated map, correct section + absolute file offsets.
        assert_eq!(pack.vision_tensors().len(), 33);
        let sec_off = pack.sections().get("vision/mmproj").unwrap().offset;
        let qkv = pack
            .vision_tensor("model.visual.blocks.1.attn.qkv.weight")
            .expect("block 1 qkv tensor");
        assert_eq!(qkv.section, "vision/mmproj");
        assert_eq!(qkv.shape, vec![1152, 3456]);
        assert!(qkv.file_offset >= sec_off && qkv.file_offset < sec_off + 4096);

        // The generic tensor read path resolves vision tensors too.
        let mut buf = vec![0u8; 16];
        pack.read_tensor_into("model.visual.merger.linear_fc2.bias", &mut buf)
            .unwrap();

        // The section is mmap'd read-only where the platform supports it.
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        {
            let mm = pack.vision_mmap().expect("vision section mmap");
            assert_eq!(mm.len(), 4096);
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn open_synthetic_qwen4_pack_without_vision_is_text_only() {
        let meta = synthetic_qwen4_meta(false, None);
        let path = unique_tmp_basalt("vision_absent");
        write_synthetic_vision_pack(&path, &meta, false);
        let pack = BasaltContainer::open(&path).expect("open synthetic text-only pack");
        assert_eq!(pack.arch(), ModelArch::Qwen4Moe);
        assert!(pack.qwen4_geometry().is_some());
        assert!(pack.vision_tower().is_none());
        assert!(pack.vision_tensors().is_empty());
        assert!(pack.vision_mmap().is_none());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn open_synthetic_pack_with_partial_vision_tower_fails() {
        let meta = synthetic_qwen4_meta(true, Some("model.visual.blocks.1.mlp.linear_fc2.bias"));
        let path = unique_tmp_basalt("vision_partial");
        write_synthetic_vision_pack(&path, &meta, true);
        let err = BasaltContainer::open(&path)
            .err()
            .expect("partial vision tower must fail");
        assert!(
            err.to_string().contains("vision"),
            "unexpected error: {err}"
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn open_live_qwen4_pack_vision_tower_matches_inventory() {
        let Ok(live_pack) = std::env::var("BARBATOS_TEST_VISION_PACK") else {
            return;
        };
        if !Path::new(&live_pack).exists() {
            return;
        }
        let pack = BasaltContainer::open(&live_pack).expect("open live Qwen4 pack");
        let vs = pack.vision_tower().expect("vision tower on live pack");
        assert_eq!(vs.tensor_count, 333);
        assert_eq!(vs.n_blocks, 27);
        assert_eq!(vs.hidden_size, 1152);
        assert_eq!(vs.mlp_size, 4304);
        assert_eq!(vs.patch_size, 16);
        assert_eq!(vs.temporal_patch, 2);
        assert_eq!(vs.in_channels, 3);
        assert_eq!(vs.pos_embed_len, 2304);
        assert_eq!(vs.spatial_merge, 2);
        assert_eq!(vs.merger_inner, 4608);
        assert_eq!(vs.out_dim, 2048);
        assert_eq!(vs.dtype_name, "BF16");
        assert_eq!(vs.section_bytes, 893_575_168);
        let fc2 = pack
            .vision_tensor("model.visual.merger.linear_fc2.weight")
            .expect("merger fc2");
        assert_eq!(fc2.shape, vec![4608, 2048]);
        assert_eq!(fc2.bytes, 18_874_368);
        assert!(pack.verify_section_sha256("vision/mmproj").unwrap());
    }

    #[test]
    fn open_live_pack_without_vision_tensors_has_no_tower() {
        let Ok(live_pack) = std::env::var("BARBATOS_TEST_NOVISION_PACK") else {
            return;
        };
        if !Path::new(&live_pack).exists() {
            return;
        }
        // The archived Inkling RSI-v3 pack carries a `vision/mmproj` section
        // but enumerates zero vision tensors: it must open with its text path
        // unchanged and report no tower.
        let pack = BasaltContainer::open(&live_pack)
            .expect("open live pack without enumerated vision tensors");
        assert!(pack.vision_tower().is_none());
        assert!(pack.vision_tensors().is_empty());
    }

    #[test]
    fn ple_nvme_reader_roundtrip_bf16() {
        let path = unique_tmp_basalt("ple_nvme");
        let total_rows = 37u64;
        let dim = 32usize;
        let mut bytes = Vec::new();
        for r in 0..total_rows {
            for j in 0..dim {
                let v = (r as u16).wrapping_mul(131).wrapping_add(j as u16);
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        std::fs::write(&path, &bytes).unwrap();
        let reader = PleNvmeReader::open(&path, total_rows, dim).unwrap();
        assert_eq!(reader.row_bytes(), dim * 2);
        let ids = [0u64, 36, 17, 5, 17, 36, 0, 2];
        let mut out = vec![0.0f32; ids.len() * dim];
        reader.read_rows_f32(&ids, &mut out).unwrap();
        for (i, &rid) in ids.iter().enumerate() {
            for j in 0..dim {
                let v = (rid as u16).wrapping_mul(131).wrapping_add(j as u16);
                let expect = f32::from_bits((v as u32) << 16);
                assert_eq!(out[i * dim + j].to_bits(), expect.to_bits());
            }
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn ple_nvme_cache_no_po2_truncation_and_inline_hit_fastpath() {
        let dim = 128usize;
        let total_rows = 200u64;

        // 1. Q8_0 (136 B/row) and Q4_0 (72 B/row) cache capacity must not lose ~44-47% to Po2 truncation.
        for (tag, row_bytes) in [("q8", 136usize), ("q4", 72usize)] {
            let path = unique_tmp_basalt(&format!("ple_nvme_{tag}"));
            let mut bytes = vec![0u8; total_rows as usize * row_bytes];
            for r in 0..total_rows as usize {
                // Valid f16 scale = 1.0 (0x3C00) in each block so decoded values are finite & distinct.
                let blk_bytes = if row_bytes == 136 { 34 } else { 18 };
                for b in 0..4usize {
                    let off = r * row_bytes + b * blk_bytes;
                    bytes[off] = 0x00;
                    bytes[off + 1] = 0x3C;
                    for j in 2..blk_bytes {
                        bytes[off + j] = ((r * 13 + b * 7 + j) & 0x7f) as u8;
                    }
                }
            }
            std::fs::write(&path, &bytes).unwrap();
            let cache_mib = 4u64;
            let reader =
                PleNvmeReader::open_with_cache_mib(&path, total_rows, dim, cache_mib).unwrap();
            let entry_bytes = row_bytes + std::mem::size_of::<u64>();
            let budget = (cache_mib as usize) * 1024 * 1024;
            let actual_bytes = reader.cache_capacity_rows() * entry_bytes;
            assert!(
                actual_bytes * 100 >= budget * 98,
                "{tag} cache utilized only {actual_bytes}/{budget} B (Po2 truncation regression)"
            );

            // Cold batch of 80 rows (exercises >= 64 misses fan-out).
            let ids_cold: Vec<u64> = (0..80).collect();
            let mut out_cold = vec![0.0f32; ids_cold.len() * dim];
            reader.read_rows_f32(&ids_cold, &mut out_cold).unwrap();
            let reads_after_cold = reader.rows_read();
            assert_eq!(reads_after_cold, 80);

            // Warm batch of 64 rows (all hits -> inline cache fast-path, zero disk reads).
            let ids_warm: Vec<u64> = (0..64).collect();
            let mut out_warm = vec![0.0f32; ids_warm.len() * dim];
            let hits_before = reader.cache_hits();
            reader.read_rows_f32(&ids_warm, &mut out_warm).unwrap();
            assert_eq!(
                reader.rows_read(),
                reads_after_cold,
                "warm cache must perform 0 disk reads"
            );
            assert_eq!(reader.cache_hits(), hits_before + 64);
            assert_eq!(&out_warm[..], &out_cold[..64 * dim]);

            // Mixed hits + misses (128 rows: even indices warm 0..64, odd indices cold 80..144).
            let mut ids_mix = Vec::with_capacity(128);
            for i in 0..64u64 {
                ids_mix.push(i);
                ids_mix.push(80 + i);
            }
            let mut out_mix = vec![0.0f32; ids_mix.len() * dim];
            reader.read_rows_f32(&ids_mix, &mut out_mix).unwrap();
            assert_eq!(reader.rows_read(), reads_after_cold + 64);
            // Verify every row in mixed output matches single-row reference read with cache disabled.
            let uncached = PleNvmeReader::open_with_cache_mib(&path, total_rows, dim, 0).unwrap();
            let mut out_ref = vec![0.0f32; ids_mix.len() * dim];
            uncached.read_rows_f32(&ids_mix, &mut out_ref).unwrap();
            assert_eq!(out_mix, out_ref);

            let _ = std::fs::remove_file(&path);
        }

        // Verify thread-cap scaling for >= 64 misses is not throttled to 4 when host has > 4 cores.
        let nproc = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        assert_eq!(PleNvmeReader::miss_thread_count(1), 1);
        assert_eq!(PleNvmeReader::miss_thread_count(7), 1);
        assert_eq!(PleNvmeReader::miss_thread_count(64), nproc.min(16));
    }

    #[test]
    fn ple_nvme_reader_real_file_matches_plain_read() {
        let Ok(path) = std::env::var("BARBATOS_PLE_NVME_TEST_FILE") else {
            return;
        };
        let path = PathBuf::from(path);
        let meta = std::fs::metadata(&path).unwrap();
        let dim = 128usize;
        let row_bytes = 256usize;
        let total_rows = meta.len() / row_bytes as u64;
        let reader = PleNvmeReader::open(&path, total_rows, dim).unwrap();
        let f = File::open(&path).unwrap();
        let ids = [
            0u64,
            1,
            15999,
            total_rows / 2,
            total_rows - 2,
            total_rows - 1,
            777_777,
            42,
        ];
        let mut out = vec![0.0f32; ids.len() * dim];
        reader.read_rows_f32(&ids, &mut out).unwrap();
        use std::os::unix::fs::FileExt;
        let mut buf = vec![0u8; row_bytes];
        for (i, &rid) in ids.iter().enumerate() {
            f.read_exact_at(&mut buf, rid * row_bytes as u64).unwrap();
            for j in 0..dim {
                let bits = u16::from_le_bytes([buf[j * 2], buf[j * 2 + 1]]);
                let expect = f32::from_bits((bits as u32) << 16);
                assert_eq!(out[i * dim + j].to_bits(), expect.to_bits());
            }
        }
    }
}
