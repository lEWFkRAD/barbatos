//! NVMe-backed streaming reader for Qwen4 per-layer n-gram embedding (PLE) tables.

use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use anyhow::{anyhow, bail, Context, Result};

use super::{
    f16_to_f32, ENV_QWEN4_PLE_NVME_CACHE_MIB, ENV_QWEN4_PLE_NVME_FILE, MAX_PLE_ROW_BYTES,
};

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

/// One shard of the direct-mapped row cache (fixed capacity, tag + raw row bytes).
struct PleRowCacheShard {
    tags: Vec<u64>,
    rows: Vec<u8>,
    mask: usize,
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
        let meta = std::fs::metadata(path)
            .with_context(|| format!("reading metadata for {ENV_QWEN4_PLE_NVME_FILE}={}", path.display()))?;
        let file_bytes = meta.len();
        if total_rows == 0 {
            bail!("{ENV_QWEN4_PLE_NVME_FILE}: PLE total_rows is 0");
        }
        if dim == 0 || dim % 32 != 0 {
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

        let cache_mib: u64 = std::env::var(ENV_QWEN4_PLE_NVME_CACHE_MIB)
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(512);
        let n_shards = 16usize;
        let cache_bytes = cache_mib.saturating_mul(1024 * 1024) as usize;
        let per_shard_rows = (cache_bytes / n_shards / row_bytes.max(1)).max(16);
        let cache = if cache_bytes >= row_bytes * 64 {
            let mut cap = 1usize;
            while cap * 2 <= per_shard_rows {
                cap *= 2;
            }
            (0..n_shards)
                .map(|_| {
                    Mutex::new(PleRowCacheShard {
                        tags: vec![u64::MAX; cap],
                        rows: vec![0u8; cap * row_bytes],
                        mask: cap - 1,
                    })
                })
                .collect()
        } else {
            Vec::new()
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
            "[ple-nvme] streaming PLE n-gram table from {} ({} rows x {} B = {:.2} GiB, dim={}, direct_io={}, row_cache={} MiB)",
            path.display(),
            total_rows,
            row_bytes,
            file_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            dim,
            direct,
            if cache_mib == 0 || reader.cache.is_empty() { 0 } else { cache_mib as usize }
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
        let idx = ((h >> 32) as usize) & g.mask;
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
        let idx = ((h >> 32) as usize) & g.mask;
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
        if self.direct && read_len % PLE_NVME_SECTOR == 0 {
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

    fn decode_row_to_f32(
        src: &[u8],
        dim: usize,
        row_bytes: usize,
        out: &mut [f32],
    ) {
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

    fn decode_slice(&self, row_ids: &[u64], dst_f32: &mut [f32]) -> Result<()> {
        let dim = self.dim;
        let row_bytes = self.row_bytes;
        let mut scratch = AlignedIoBuf::new(PLE_NVME_IO_BYTES)?;
        let mut raw = [0u8; MAX_PLE_ROW_BYTES];
        for (i, &rid) in row_ids.iter().enumerate() {
            self.read_raw_row(rid, &mut scratch, &mut raw)?;
            Self::decode_row_to_f32(
                &raw[..row_bytes],
                dim,
                row_bytes,
                &mut dst_f32[i * dim..(i + 1) * dim],
            );
        }
        Ok(())
    }

    /// Gather `row_ids` (each `dim` f32s) from the NVMe table. Small decode batches fan out
    /// over a few threads so the per-token sector reads overlap; large prefill batches use up
    /// to 16 threads.
    pub fn read_rows_f32(&self, row_ids: &[u64], dst_f32: &mut [f32]) -> Result<()> {
        let dim = self.dim;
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
        let n_threads = if total >= 512 {
            std::thread::available_parallelism()
                .map(|n| n.get().min(16))
                .unwrap_or(8)
                .min(total)
        } else if total >= 8 {
            (total / 4).min(4).max(2)
        } else {
            1
        };
        if n_threads <= 1 {
            return self.decode_slice(row_ids, dst_f32);
        }
        let chunk_rows = (total + n_threads - 1) / n_threads;
        let mut results: Vec<Result<()>> = Vec::with_capacity(n_threads);
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            let mut out_rem = dst_f32;
            let mut idx = 0usize;
            while idx < total {
                let take = (total - idx).min(chunk_rows);
                let r_chunk = &row_ids[idx..idx + take];
                let (o_chunk, o_next) = out_rem.split_at_mut(take * dim);
                out_rem = o_next;
                idx += take;
                handles.push(s.spawn(move || self.decode_slice(r_chunk, o_chunk)));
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
