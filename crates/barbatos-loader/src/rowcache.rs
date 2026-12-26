//! Shared O_DIRECT positional row I/O and sharded row cache for offloaded
//! NVMe-resident embedding tables (Qwen4 PLE and DeepSeek-V4.1 Engram).
//!
//! [`DirectRowFile`] opens a file with `O_DIRECT` when the filesystem accepts
//! an aligned probe read, and transparently falls back to buffered positional
//! reads otherwise. Every read goes through a sector-aligned bounce buffer
//! ([`AlignedIoBuf`]) and retries `EINTR`, so callers only deal with
//! `(byte_offset, len) -> bytes` semantics.
//!
//! [`NvmeRowCache`] is a fixed-capacity, sharded direct-mapped cache keyed by
//! row id, with hit/miss/put statistics. It is safe to share across reader
//! threads (`&self`, per-shard `Mutex`).

use std::fs::{File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use anyhow::{anyhow, bail, Context, Result};

/// Default NVMe logical sector size used for aligned direct reads.
pub const DEFAULT_SECTOR_BYTES: usize = 512;
/// Alignment required for `O_DIRECT` heap buffers.
pub const BOUNCE_ALIGN: usize = 4096;

fn round_up(n: usize, align: usize) -> usize {
    (n + align - 1) & !(align - 1)
}

/// Positional exact read (`pread`) that retries `EINTR` until `dst` is full.
pub fn pread_exact_at(file: &File, dst: &mut [u8], offset: u64) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        let mut done = 0usize;
        while done < dst.len() {
            let off = offset.checked_add(done as u64).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "pread offset overflow")
            })?;
            match file.read_at(&mut dst[done..], off) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "failed to fill whole buffer via pread",
                    ))
                }
                Ok(n) => done += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut done = 0usize;
        while done < dst.len() {
            let off = offset.checked_add(done as u64).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "pread offset overflow")
            })?;
            match file.seek_read(&mut dst[done..], off) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "failed to fill whole buffer via seek_read",
                    ))
                }
                Ok(n) => done += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }
}

/// Aligned heap buffer for `O_DIRECT` positional reads.
pub struct AlignedIoBuf {
    ptr: *mut u8,
    layout: std::alloc::Layout,
}

// The buffer owns its allocation exclusively; sharing it across threads is safe.
unsafe impl Send for AlignedIoBuf {}

impl AlignedIoBuf {
    /// Allocate a zeroed buffer of `len` bytes aligned to [`BOUNCE_ALIGN`].
    pub fn new(len: usize) -> Result<Self> {
        let len = len.max(1);
        let layout = std::alloc::Layout::from_size_align(len, BOUNCE_ALIGN)
            .map_err(|e| anyhow!("aligned bounce buffer layout: {e}"))?;
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            bail!("out of memory allocating {len}-byte aligned bounce buffer");
        }
        Ok(Self { ptr, layout })
    }

    pub fn len(&self) -> usize {
        self.layout.size()
    }

    pub fn is_empty(&self) -> bool {
        false
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.layout.size()) }
    }

    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.layout.size()) }
    }
}

impl Drop for AlignedIoBuf {
    fn drop(&mut self) {
        unsafe { std::alloc::dealloc(self.ptr, self.layout) };
    }
}

/// Byte layout of one sector-aligned read window covering a requested range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowWindow {
    /// Sector-aligned file offset of the start of the read.
    pub aligned_offset: u64,
    /// Offset of the first requested byte inside the aligned window.
    pub within: usize,
    /// Number of sector-aligned bytes to read from `aligned_offset`.
    pub read_len: usize,
}

/// A positional row file with an `O_DIRECT` fast path and buffered fallback.
///
/// `read_bytes` returns the requested bytes from a caller-supplied
/// [`AlignedIoBuf`] (sized with [`DirectRowFile::bounce_len_for`]); the data is
/// valid until the scratch buffer is reused or dropped.
pub struct DirectRowFile {
    path: PathBuf,
    direct_file: Option<File>,
    plain_file: File,
    file_bytes: u64,
    sector: usize,
}

impl std::fmt::Debug for DirectRowFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DirectRowFile")
            .field("path", &self.path)
            .field("direct", &self.direct_file.is_some())
            .field("file_bytes", &self.file_bytes)
            .field("sector", &self.sector)
            .finish()
    }
}

impl DirectRowFile {
    /// Open `path` with `O_DIRECT` when an aligned probe read succeeds,
    /// otherwise with buffered positional reads. `sector_bytes` must be a
    /// non-zero power of two (typically [`DEFAULT_SECTOR_BYTES`]).
    pub fn open(path: &Path, sector_bytes: usize) -> Result<Self> {
        if sector_bytes == 0 || !sector_bytes.is_power_of_two() {
            bail!("invalid sector size {sector_bytes} (must be a non-zero power of two)");
        }
        let meta = std::fs::metadata(path)
            .with_context(|| format!("reading metadata for {}", path.display()))?;
        let file_bytes = meta.len();

        let direct_file = Self::open_direct(path, sector_bytes);
        let plain_file = File::open(path).with_context(|| format!("opening {}", path.display()))?;

        Ok(Self {
            path: path.to_path_buf(),
            direct_file,
            plain_file,
            file_bytes,
            sector: sector_bytes,
        })
    }

    /// Open `O_DIRECT` and probe with a real aligned read of the first sector.
    #[cfg(target_os = "linux")]
    fn open_direct(path: &Path, sector_bytes: usize) -> Option<File> {
        use std::os::unix::fs::OpenOptionsExt;
        const O_DIRECT_FLAG: i32 = 0o40000;
        let f = OpenOptions::new()
            .read(true)
            .custom_flags(O_DIRECT_FLAG)
            .open(path)
            .ok()?;
        let mut probe = AlignedIoBuf::new(sector_bytes).ok()?;
        pread_exact_at(&f, &mut probe.as_mut_slice()[..sector_bytes], 0).ok()?;
        Some(f)
    }

    #[cfg(not(target_os = "linux"))]
    fn open_direct(_path: &Path, _sector_bytes: usize) -> Option<File> {
        None
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn file_bytes(&self) -> u64 {
        self.file_bytes
    }

    pub fn sector_bytes(&self) -> usize {
        self.sector
    }

    /// True when reads use `O_DIRECT` rather than buffered positional reads.
    pub fn direct(&self) -> bool {
        self.direct_file.is_some()
    }

    /// Scratch-buffer size needed to read any `payload_len`-byte range.
    pub fn bounce_len_for(&self, payload_len: usize) -> usize {
        round_up(self.sector - 1 + payload_len.max(1), self.sector)
    }

    /// Plan the sector-aligned read window covering `offset..offset+len`.
    pub fn plan_window(&self, offset: u64, len: usize) -> Result<RowWindow> {
        if len == 0 {
            bail!("zero-length row read at offset {offset}");
        }
        let end = offset
            .checked_add(len as u64)
            .ok_or_else(|| anyhow!("read end offset overflow at {offset} + {len}"))?;
        if end > self.file_bytes {
            bail!(
                "read range {offset}..{end} exceeds file size {} ({})",
                self.file_bytes,
                self.path.display()
            );
        }
        let sector = self.sector as u64;
        let aligned_offset = offset / sector * sector;
        let within = (offset - aligned_offset) as usize;
        let sectors = (within + len).div_ceil(self.sector);
        let read_len = sectors
            .checked_mul(self.sector)
            .ok_or_else(|| anyhow!("read window length overflow"))?;
        Ok(RowWindow {
            aligned_offset,
            within,
            read_len,
        })
    }

    /// Read one sector-aligned window into `scratch`, trying `O_DIRECT` first
    /// and falling back to the buffered handle.
    fn fill_window(&self, window: &RowWindow, scratch: &mut AlignedIoBuf) -> Result<()> {
        if scratch.len() < window.read_len {
            bail!(
                "bounce buffer {} B is smaller than aligned window {} B",
                scratch.len(),
                window.read_len
            );
        }
        let read_len = window
            .read_len
            .min((self.file_bytes - window.aligned_offset) as usize);
        if read_len < window.within {
            bail!(
                "aligned read window {} B at {} is past end of file ({} B)",
                window.read_len,
                window.aligned_offset,
                self.file_bytes
            );
        }
        let buf = &mut scratch.as_mut_slice()[..read_len];
        let mut done = false;
        if let Some(direct) = &self.direct_file {
            if read_len.is_multiple_of(self.sector)
                && pread_exact_at(direct, buf, window.aligned_offset).is_ok()
            {
                done = true;
            }
        }
        if !done {
            pread_exact_at(&self.plain_file, buf, window.aligned_offset).with_context(|| {
                format!(
                    "reading {} bytes at offset {} from {}",
                    read_len,
                    window.aligned_offset,
                    self.path.display()
                )
            })?;
        }
        Ok(())
    }

    /// Read `len` bytes at `offset` and return the slice inside `scratch`.
    ///
    /// The returned slice is valid until `scratch` is reused or dropped.
    pub fn read_bytes<'a>(
        &self,
        offset: u64,
        len: usize,
        scratch: &'a mut AlignedIoBuf,
    ) -> Result<&'a [u8]> {
        let window = self.plan_window(offset, len)?;
        self.fill_window(&window, scratch)?;
        let scratch_slice = scratch.as_slice();
        Ok(&scratch_slice[window.within..window.within + len])
    }

    /// Copy `out.len()` bytes starting at `offset` into `out` via the aligned
    /// direct-read path (buffered fallback when `O_DIRECT` is unavailable).
    pub fn read_into(&self, offset: u64, scratch: &mut AlignedIoBuf, out: &mut [u8]) -> Result<()> {
        if out.is_empty() {
            return Ok(());
        }
        let data = self.read_bytes(offset, out.len(), scratch)?;
        out.copy_from_slice(data);
        Ok(())
    }

    /// Buffered positional read of the whole range into `out` (bypasses the
    /// aligned bounce buffer; used for large sequential copies).
    pub fn read_buffered(&self, offset: u64, out: &mut [u8]) -> Result<()> {
        pread_exact_at(&self.plain_file, out, offset).with_context(|| {
            format!(
                "reading {} bytes at offset {offset} from {}",
                out.len(),
                self.path.display()
            )
        })
    }
}

fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

const CACHE_SHARDS: usize = 16;

/// One shard of the direct-mapped row cache (fixed capacity, tag + raw row bytes).
struct RowCacheShard {
    tags: Vec<u64>,
    rows: Vec<u8>,
    mask: usize,
}

/// Sharded direct-mapped row cache with hit/miss/put statistics.
///
/// Rows are keyed by `rid` (`0..total_rows`); every row is `row_bytes` bytes.
/// A `NvmeRowCache` with no shards (`with_mib(_, 0)`) is disabled and all
/// lookups miss.
pub struct NvmeRowCache {
    row_bytes: usize,
    shards: Vec<Mutex<RowCacheShard>>,
    shard_mask: usize,
    hits: AtomicU64,
    misses: AtomicU64,
    puts: AtomicU64,
}

impl std::fmt::Debug for NvmeRowCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NvmeRowCache")
            .field("row_bytes", &self.row_bytes)
            .field("enabled", &self.is_enabled())
            .field("capacity_rows", &self.capacity_rows())
            .finish()
    }
}

impl NvmeRowCache {
    /// Build a cache of `row_bytes`-byte rows sized to `cache_mib` MiB.
    ///
    /// Cache allocation is skipped (disabled) when `cache_mib == 0` or the
    /// budget cannot hold at least 64 rows. Per-shard capacity is rounded down
    /// to a power of two (minimum 16 rows per shard).
    pub fn with_mib(row_bytes: usize, cache_mib: u64) -> Self {
        let n_shards = CACHE_SHARDS;
        let cache_bytes = (cache_mib.saturating_mul(1024 * 1024)) as usize;
        if row_bytes == 0 || cache_bytes < row_bytes.saturating_mul(64) {
            return Self::disabled(row_bytes);
        }
        let per_shard_rows = (cache_bytes / n_shards / row_bytes).max(16);
        let mut cap = 1usize;
        while cap * 2 <= per_shard_rows {
            cap *= 2;
        }
        let shards = (0..n_shards)
            .map(|_| {
                Mutex::new(RowCacheShard {
                    tags: vec![u64::MAX; cap],
                    rows: vec![0u8; cap * row_bytes],
                    mask: cap - 1,
                })
            })
            .collect();
        Self {
            row_bytes,
            shards,
            shard_mask: n_shards - 1,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            puts: AtomicU64::new(0),
        }
    }

    /// An empty, permanently-missing cache.
    pub fn disabled(row_bytes: usize) -> Self {
        Self {
            row_bytes,
            shards: Vec::new(),
            shard_mask: 0,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            puts: AtomicU64::new(0),
        }
    }

    pub fn is_enabled(&self) -> bool {
        !self.shards.is_empty()
    }

    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    /// Total row slots across all shards (0 when disabled).
    pub fn capacity_rows(&self) -> usize {
        self.shards
            .iter()
            .map(|s| s.lock().map(|g| g.mask + 1).unwrap_or(0))
            .sum()
    }

    pub fn hits(&self) -> u64 {
        self.hits.load(Ordering::Relaxed)
    }

    pub fn misses(&self) -> u64 {
        self.misses.load(Ordering::Relaxed)
    }

    pub fn puts(&self) -> u64 {
        self.puts.load(Ordering::Relaxed)
    }

    /// Look up `rid`; on hit copies the row into `out[..row_bytes]`.
    pub fn get(&self, rid: u64, out: &mut [u8]) -> bool {
        if self.shards.is_empty() || out.len() < self.row_bytes {
            return false;
        }
        let h = mix64(rid);
        let shard = &self.shards[(h as usize) & self.shard_mask];
        let g = match shard.lock() {
            Ok(g) => g,
            Err(_) => return false,
        };
        let idx = ((h >> 32) as usize) & g.mask;
        if g.tags[idx] == rid {
            out[..self.row_bytes]
                .copy_from_slice(&g.rows[idx * self.row_bytes..(idx + 1) * self.row_bytes]);
            self.hits.fetch_add(1, Ordering::Relaxed);
            return true;
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        false
    }

    /// Insert or replace row `rid` from `row[..row_bytes]`.
    pub fn put(&self, rid: u64, row: &[u8]) {
        if self.shards.is_empty() || row.len() < self.row_bytes {
            return;
        }
        let h = mix64(rid);
        let shard = &self.shards[(h as usize) & self.shard_mask];
        let mut g = match shard.lock() {
            Ok(g) => g,
            Err(_) => return,
        };
        let idx = ((h >> 32) as usize) & g.mask;
        g.tags[idx] = rid;
        g.rows[idx * self.row_bytes..(idx + 1) * self.row_bytes]
            .copy_from_slice(&row[..self.row_bytes]);
        self.puts.fetch_add(1, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn unique_tmp(tag: &str) -> PathBuf {
        static CTR: AtomicU64 = AtomicU64::new(0);
        let id = CTR.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "barbatos_rowcache_{}_{}_{}.bin",
            std::process::id(),
            tag,
            id
        ))
    }

    fn pattern(len: usize, seed: u8) -> Vec<u8> {
        (0..len)
            .map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed))
            .collect()
    }

    #[test]
    fn aligned_reads_across_sector_boundaries() {
        let path = unique_tmp("aligned");
        let data = pattern(20_000, 7);
        let mut f = File::create(&path).unwrap();
        f.write_all(&data).unwrap();
        drop(f);

        let rf = DirectRowFile::open(&path, DEFAULT_SECTOR_BYTES).unwrap();
        assert_eq!(rf.file_bytes(), data.len() as u64);
        let mut scratch = AlignedIoBuf::new(rf.bounce_len_for(300)).unwrap();
        for &(off, len) in &[
            (0usize, 1usize),
            (0, 512),
            (17, 72),
            (509, 136),
            (1023, 257),
            (4096, 300),
            (19_700, 300),
        ] {
            let got = rf
                .read_bytes(off as u64, len, &mut scratch)
                .unwrap()
                .to_vec();
            assert_eq!(got, data[off..off + len], "offset {off} len {len}");
            let mut out = vec![0u8; len];
            rf.read_into(off as u64, &mut scratch, &mut out).unwrap();
            assert_eq!(out, data[off..off + len]);
        }
        // Bounds check.
        assert!(rf.read_bytes(19_999, 2, &mut scratch).is_err());
        assert!(rf.plan_window(19_999, 2).is_err());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn bounce_len_matches_sector_window() {
        let path = unique_tmp("bounce");
        let mut f = File::create(&path).unwrap();
        f.write_all(&pattern(4096, 1)).unwrap();
        drop(f);
        let rf = DirectRowFile::open(&path, DEFAULT_SECTOR_BYTES).unwrap();
        assert_eq!(rf.bounce_len_for(72), 1024);
        assert_eq!(rf.bounce_len_for(136), 1024);
        assert_eq!(rf.bounce_len_for(256), 1024);
        assert_eq!(rf.bounce_len_for(512), 1024);
        let w = rf.plan_window(509, 136).unwrap();
        assert_eq!(w.aligned_offset, 0);
        assert_eq!(w.within, 509);
        assert_eq!(w.read_len, 1024);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn row_cache_hits_misses_and_puts() {
        let cache = NvmeRowCache::with_mib(72, 8);
        assert!(cache.is_enabled());
        assert!(cache.capacity_rows() >= 64);
        let mut out = [0u8; 72];
        assert!(!cache.get(5, &mut out));
        assert_eq!(cache.misses(), 1);
        let row = pattern(72, 3);
        cache.put(5, &row);
        assert_eq!(cache.puts(), 1);
        assert!(cache.get(5, &mut out));
        assert_eq!(&out[..], &row[..]);
        assert_eq!(cache.hits(), 1);
        assert_eq!(cache.misses(), 1);
        // Wrong-sized destination never hits.
        let mut small = [0u8; 8];
        assert!(!cache.get(5, &mut small));

        let disabled = NvmeRowCache::with_mib(72, 0);
        assert!(!disabled.is_enabled());
        assert!(!disabled.get(5, &mut out));
        disabled.put(5, &row);
        assert_eq!(disabled.puts(), 0);
    }
}
