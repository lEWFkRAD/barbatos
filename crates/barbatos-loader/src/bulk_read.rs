//! Read many ranges of one file with a few threads, straight into buffers the caller owns.
//!
//! Made for loading weights: the caller hands out page-locked buffers and copies each piece to the
//! GPU, so a byte is read once and never passes through a second host buffer.
//!
//! On Linux the reads skip the page cache (`O_DIRECT`) when the file system takes them, which
//! costs much less CPU and leaves other programs' cached files alone. Any read the file system
//! refuses, or answers only in part, is done again as an ordinary read.

use std::fs::File;
use std::io;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use anyhow::{anyhow, bail, Context, Result};

/// Most bytes one read asks for, and the size of the buffer a [`PieceSink`] must hand out.
pub const PIECE_BYTES: usize = 8 << 20;
/// Alignment of file offsets, lengths and buffer addresses for reads past the page cache.
pub const PIECE_ALIGN: usize = 4096;

/// Positional reads, as `pread`: may return fewer bytes than asked, and 0 at the end of the file.
pub trait PositionedRead: Sync {
    fn read_at(&self, buf: &mut [u8], offset: u64) -> io::Result<usize>;
}

impl PositionedRead for File {
    fn read_at(&self, buf: &mut [u8], offset: u64) -> io::Result<usize> {
        #[cfg(unix)]
        return std::os::unix::fs::FileExt::read_at(self, buf, offset);
        #[cfg(windows)]
        return std::os::windows::fs::FileExt::seek_read(self, buf, offset);
    }
}

/// One file, with a handle for reads past the page cache when there is one.
pub struct BulkReader<R> {
    plain: R,
    direct: Option<R>,
    direct_refused: AtomicBool,
}

impl BulkReader<File> {
    /// Read from the file behind `file`, even if its path has been replaced since it was opened.
    pub fn for_file(file: &File) -> Result<Self> {
        let plain = file.try_clone().context("opening a second file handle")?;
        Ok(Self::new(plain, open_direct(file)))
    }
}

/// Open the same file again for reads past the page cache. `None` where that is not possible.
#[cfg(target_os = "linux")]
fn open_direct(file: &File) -> Option<File> {
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::OpenOptionsExt;
    #[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
    const O_DIRECT: i32 = 0o200000;
    #[cfg(not(any(target_arch = "aarch64", target_arch = "arm")))]
    const O_DIRECT: i32 = 0o40000;
    // Through the open handle and not the path, so both handles are the file that was checked.
    File::options()
        .read(true)
        .custom_flags(O_DIRECT)
        .open(format!("/proc/self/fd/{}", file.as_raw_fd()))
        .ok()
}

#[cfg(not(target_os = "linux"))]
fn open_direct(_file: &File) -> Option<File> {
    None
}

impl<R: PositionedRead> BulkReader<R> {
    pub fn new(plain: R, direct: Option<R>) -> Self {
        Self {
            plain,
            direct,
            direct_refused: AtomicBool::new(false),
        }
    }

    /// True while reads skip the page cache.
    pub fn direct(&self) -> bool {
        self.direct.is_some() && !self.direct_refused.load(Ordering::Relaxed)
    }

    /// Read `len` bytes at `offset` into `buf` and return where in `buf` they start.
    fn read_piece(&self, buf: &mut [u8], offset: u64, len: usize) -> Result<usize> {
        let start = (offset % PIECE_ALIGN as u64) as usize;
        let window = (start + len).next_multiple_of(PIECE_ALIGN);
        if window > buf.len() {
            bail!("a {}-byte buffer cannot hold {window} bytes", buf.len());
        }
        if self.direct() && buf.as_ptr().addr().is_multiple_of(PIECE_ALIGN) {
            if let Some(direct) = &self.direct {
                match retry_interrupted(|| {
                    direct.read_at(&mut buf[..window], offset - start as u64)
                }) {
                    Ok(n) if n >= start + len => return Ok(start),
                    // Short: the ordinary read below fills it, or finds the real end of the file.
                    Ok(_) => {}
                    Err(e)
                        if matches!(
                            e.kind(),
                            io::ErrorKind::InvalidInput | io::ErrorKind::Unsupported
                        ) =>
                    {
                        self.direct_refused.store(true, Ordering::Relaxed);
                    }
                    Err(e) => return Err(e.into()),
                }
            }
        }
        let mut done = 0;
        while done < len {
            let dst = &mut buf[start + done..start + len];
            let n = retry_interrupted(|| self.plain.read_at(dst, offset + done as u64))?;
            if n == 0 {
                bail!("the file ends {} bytes too early", len - done);
            }
            done += n;
        }
        Ok(start)
    }
}

fn retry_interrupted(mut read: impl FnMut() -> io::Result<usize>) -> io::Result<usize> {
    loop {
        match read() {
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            other => return other,
        }
    }
}

/// A named run of bytes in the file. The name is for error messages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReadRange {
    pub name: String,
    pub file_offset: u64,
    pub len: usize,
}

/// Where one reader thread puts what it reads. Each thread has its own.
pub trait PieceSink {
    /// A buffer of at least [`PIECE_BYTES`] that nothing uses any more. Reads past the page cache
    /// need it aligned to [`PIECE_ALIGN`].
    fn buffer(&mut self) -> Result<&mut [u8]>;
    /// `len` bytes from `start` in the buffer last handed out are bytes `at..at + len` of
    /// `ranges[range]`.
    fn take(&mut self, range: usize, at: usize, start: usize, len: usize) -> Result<()>;
    /// Wait until everything taken has arrived. Called once, after the last piece.
    fn finish(&mut self) -> Result<()>;
}

struct Piece {
    range: usize,
    at: usize,
    offset: u64,
    len: usize,
}

/// Cut the ranges so that the aligned window around each piece fits one buffer.
fn pieces(ranges: &[ReadRange]) -> Result<Vec<Piece>> {
    let mut out = Vec::new();
    for (range, r) in ranges.iter().enumerate() {
        r.file_offset
            .checked_add(r.len as u64)
            .ok_or_else(|| anyhow!("the file range of '{}' overflows", r.name))?;
        let mut at = 0;
        while at < r.len {
            let offset = r.file_offset + at as u64;
            let room = PIECE_BYTES - (offset % PIECE_ALIGN as u64) as usize;
            let len = room.min(r.len - at);
            out.push(Piece {
                range,
                at,
                offset,
                len,
            });
            at += len;
        }
    }
    Ok(out)
}

/// Tells the other readers to stop, also when this one panics.
struct StopOnDrop<'a>(&'a AtomicBool, bool);

impl Drop for StopOnDrop<'_> {
    fn drop(&mut self) {
        if self.1 {
            self.0.store(true, Ordering::Relaxed);
        }
    }
}

/// Read every byte of `ranges` with up to `threads` threads, each into a sink of its own.
///
/// `Ok` means every byte was read, taken and finished. After the first error the other threads
/// stop at their next piece. All threads have ended when this returns.
pub fn read_ranges<R, S, F>(
    reader: &BulkReader<R>,
    ranges: &[ReadRange],
    threads: usize,
    new_sink: F,
) -> Result<()>
where
    R: PositionedRead,
    S: PieceSink,
    F: Fn() -> Result<S> + Sync,
{
    let pieces = pieces(ranges)?;
    let next = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let work = || -> Result<usize> {
        let mut on_exit = StopOnDrop(&stop, true);
        let mut sink = new_sink().context("preparing a reader thread")?;
        let mut bytes = 0;
        while !stop.load(Ordering::Relaxed) {
            let Some(p) = pieces.get(next.fetch_add(1, Ordering::Relaxed)) else {
                break;
            };
            let name = &ranges[p.range].name;
            let buf = sink.buffer().context("waiting for earlier copies")?;
            let start = reader
                .read_piece(buf, p.offset, p.len)
                .with_context(|| format!("reading '{name}' at file offset {}", p.offset))?;
            sink.take(p.range, p.at, start, p.len)
                .with_context(|| format!("copying '{name}'"))?;
            bytes += p.len;
        }
        sink.finish().context("waiting for the last copies")?;
        on_exit.1 = false;
        Ok(bytes)
    };
    let results: Vec<Result<usize>> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for i in 0..threads.clamp(1, pieces.len().max(1)) {
            let started = std::thread::Builder::new()
                .name(format!("barbatos-read-{i}"))
                .spawn_scoped(scope, work);
            match started {
                Ok(h) => handles.push(Ok(h)),
                Err(e) => {
                    stop.store(true, Ordering::Relaxed);
                    handles.push(Err(anyhow!(e).context("starting a reader thread")));
                    break;
                }
            }
        }
        handles
            .into_iter()
            .map(|h| match h?.join() {
                Ok(result) => result,
                Err(_) => Err(anyhow!("a reader thread panicked")),
            })
            .collect()
    });
    let mut read = 0;
    for r in results {
        read += r?;
    }
    let want: usize = ranges.iter().map(|r| r.len).sum();
    if read != want {
        bail!("read {read} of {want} bytes");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use std::time::Duration;

    /// Not a multiple of any alignment, and spread so that a shifted copy never compares equal.
    fn content(len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| ((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 56) as u8)
            .collect()
    }

    /// A file in memory that misbehaves on request.
    #[derive(Default)]
    struct Fake {
        data: Vec<u8>,
        /// Return at most this many bytes per read.
        at_most: Option<usize>,
        /// Fail reads that touch this offset.
        fail_at: Option<(u64, io::ErrorKind)>,
        interrupts: AtomicUsize,
        delay: Duration,
        reads: AtomicUsize,
        misaligned: AtomicUsize,
    }

    impl PositionedRead for Fake {
        fn read_at(&self, buf: &mut [u8], offset: u64) -> io::Result<usize> {
            self.reads.fetch_add(1, Ordering::Relaxed);
            std::thread::sleep(self.delay);
            let aligned = |n: usize| n.is_multiple_of(PIECE_ALIGN);
            if !(aligned(buf.as_ptr().addr()) && aligned(buf.len()) && aligned(offset as usize)) {
                self.misaligned.fetch_add(1, Ordering::Relaxed);
            }
            let left = self.interrupts.load(Ordering::Relaxed);
            if left > 0 {
                self.interrupts.store(left - 1, Ordering::Relaxed);
                return Err(io::ErrorKind::Interrupted.into());
            }
            if let Some((at, kind)) = self.fail_at {
                if (offset..offset + buf.len() as u64).contains(&at) {
                    return Err(kind.into());
                }
            }
            let from = (offset as usize).min(self.data.len());
            let n = buf
                .len()
                .min(self.data.len() - from)
                .min(self.at_most.unwrap_or(usize::MAX));
            buf[..n].copy_from_slice(&self.data[from..from + n]);
            Ok(n)
        }
    }

    /// Two aligned buffers used in turn, as the GPU sink does. A piece lands in `out` only when
    /// its buffer comes round again or at the end, so reusing a buffer too early shows up.
    struct Memory<'a> {
        out: &'a Mutex<Vec<Vec<u8>>>,
        bufs: [Vec<u8>; 2],
        waiting: [Option<(usize, usize, usize, usize)>; 2],
        turn: usize,
        skew: usize,
        fail_range: Option<usize>,
        panic_range: Option<usize>,
    }

    impl<'a> Memory<'a> {
        fn new(out: &'a Mutex<Vec<Vec<u8>>>) -> Self {
            let buf = || vec![0; PIECE_BYTES + 2 * PIECE_ALIGN];
            Self {
                out,
                bufs: [buf(), buf()],
                waiting: [None, None],
                turn: 0,
                skew: 0,
                fail_range: None,
                panic_range: None,
            }
        }

        fn base(&self, i: usize) -> usize {
            self.bufs[i].as_ptr().align_offset(PIECE_ALIGN) + self.skew
        }

        fn land(&mut self, i: usize) {
            if let Some((range, at, start, len)) = self.waiting[i].take() {
                let from = self.base(i) + start;
                self.out.lock().unwrap()[range][at..at + len]
                    .copy_from_slice(&self.bufs[i][from..from + len]);
            }
        }
    }

    impl PieceSink for Memory<'_> {
        fn buffer(&mut self) -> Result<&mut [u8]> {
            self.turn ^= 1;
            self.land(self.turn);
            let base = self.base(self.turn);
            Ok(&mut self.bufs[self.turn][base..base + PIECE_BYTES])
        }
        fn take(&mut self, range: usize, at: usize, start: usize, len: usize) -> Result<()> {
            assert_ne!(self.panic_range, Some(range), "asked to panic");
            if self.fail_range == Some(range) {
                bail!("the copy failed");
            }
            self.waiting[self.turn] = Some((range, at, start, len));
            Ok(())
        }
        fn finish(&mut self) -> Result<()> {
            self.land(0);
            self.land(1);
            Ok(())
        }
    }

    /// Ranges as a pack has them: tiny and huge, aligned and not, one empty, the last one ending
    /// with the file, and not in file order.
    fn ranges(file_len: usize) -> Vec<ReadRange> {
        let p = PIECE_BYTES;
        [
            (p + 5, 2 * p + 777),
            (0, 4096),
            (4096, 26_624),
            (40_000, 3),
            (4095, 2),
            (50_000, 0),
            (8192, p),
            (file_len - 9001, 9001),
            (3 * p + 1000, p - 1000),
        ]
        .iter()
        .enumerate()
        .map(|(i, &(offset, len))| ReadRange {
            name: format!("t{i}"),
            file_offset: offset as u64,
            len,
        })
        .collect()
    }

    const FILE_LEN: usize = 4 * PIECE_BYTES + 12_345;

    fn load<R: PositionedRead>(
        reader: &BulkReader<R>,
        threads: usize,
        change: impl Fn(&mut Memory) + Sync,
    ) -> Result<Vec<Vec<u8>>> {
        let ranges = ranges(FILE_LEN);
        let out = Mutex::new(ranges.iter().map(|r| vec![0; r.len]).collect());
        read_ranges(reader, &ranges, threads, || {
            let mut sink = Memory::new(&out);
            change(&mut sink);
            Ok(sink)
        })?;
        Ok(out.into_inner().unwrap())
    }

    /// What the one-by-one loader reads: each range with `read_exact_at`.
    fn one_by_one(data: &[u8]) -> Vec<Vec<u8>> {
        ranges(FILE_LEN)
            .iter()
            .map(|r| data[r.file_offset as usize..r.file_offset as usize + r.len].to_vec())
            .collect()
    }

    fn fake(change: impl FnOnce(&mut Fake)) -> Fake {
        let mut f = Fake {
            data: content(FILE_LEN),
            ..Default::default()
        };
        change(&mut f);
        f
    }

    fn error<T>(r: Result<T>) -> String {
        match r {
            Ok(_) => panic!("expected an error"),
            Err(e) => format!("{e:#}"),
        }
    }

    #[test]
    fn a_real_file_reads_the_same_as_one_range_at_a_time() -> Result<()> {
        // The build directory is on a disk, /dev/shm is not: one of each kind of file system.
        let here = std::env::current_exe()?;
        let mut dirs = vec![here.parent().context("no parent")?.to_path_buf()];
        dirs.extend([std::env::temp_dir()]);
        if std::path::Path::new("/dev/shm").is_dir() {
            dirs.push("/dev/shm".into());
        }
        let data = content(FILE_LEN);
        for dir in dirs {
            let path = dir.join(format!("barbatos-bulk-read-{}", std::process::id()));
            std::fs::write(&path, &data)?;
            let file = File::open(&path)?;
            let reader = BulkReader::for_file(&file);
            // The reader keeps to the file it was given, not to whatever has its name now.
            std::fs::remove_file(&path)?;
            let reader = reader?;
            for threads in [1, 3, 8] {
                assert!(
                    load(&reader, threads, |_| {})? == one_by_one(&data),
                    "{} with {threads} threads",
                    dir.display()
                );
            }
        }
        Ok(())
    }

    #[test]
    fn direct_reads_are_aligned_and_need_no_ordinary_ones() -> Result<()> {
        let reader = BulkReader::new(fake(|_| {}), Some(fake(|_| {})));
        assert!(load(&reader, 4, |_| {})? == one_by_one(&content(FILE_LEN)));
        let direct = reader.direct.as_ref().context("no direct handle")?;
        assert_eq!(direct.misaligned.load(Ordering::Relaxed), 0);
        assert!(direct.reads.load(Ordering::Relaxed) > 0);
        assert_eq!(reader.plain.reads.load(Ordering::Relaxed), 0);
        assert!(reader.direct());
        Ok(())
    }

    #[test]
    fn a_file_system_that_refuses_direct_reads_gets_ordinary_ones() -> Result<()> {
        for kind in [io::ErrorKind::InvalidInput, io::ErrorKind::Unsupported] {
            let refuses = fake(|f| f.fail_at = Some((PIECE_BYTES as u64 + 5, kind)));
            let reader = BulkReader::new(fake(|_| {}), Some(refuses));
            assert!(load(&reader, 1, |_| {})? == one_by_one(&content(FILE_LEN)));
            assert!(!reader.direct());
            let direct = reader.direct.as_ref().context("no direct handle")?;
            assert_eq!(
                direct.reads.load(Ordering::Relaxed),
                1,
                "one refusal is enough"
            );
        }
        Ok(())
    }

    #[test]
    fn an_unaligned_buffer_is_filled_by_ordinary_reads() -> Result<()> {
        let reader = BulkReader::new(fake(|_| {}), Some(fake(|_| {})));
        assert!(load(&reader, 2, |s| s.skew = 512)? == one_by_one(&content(FILE_LEN)));
        let direct = reader.direct.as_ref().context("no direct handle")?;
        assert_eq!(direct.reads.load(Ordering::Relaxed), 0);
        Ok(())
    }

    #[test]
    fn short_and_interrupted_reads_are_carried_on() -> Result<()> {
        let slow = |f: &mut Fake| {
            f.at_most = Some(1_000_003);
            f.interrupts = AtomicUsize::new(5);
            f.delay = Duration::from_millis(1);
        };
        for direct in [None, Some(fake(slow))] {
            let reader = BulkReader::new(fake(slow), direct);
            assert!(load(&reader, 4, |_| {})? == one_by_one(&content(FILE_LEN)));
        }
        Ok(())
    }

    #[test]
    fn a_file_that_ends_early_is_an_error_that_names_the_tensor() {
        for with_direct in [false, true] {
            let cut = || fake(|f| f.data.truncate(FILE_LEN - 1));
            let reader = BulkReader::new(cut(), with_direct.then(cut));
            let e = error(load(&reader, 4, |_| {}));
            assert!(e.contains("'t7'") && e.contains("1 bytes too early"), "{e}");
        }
    }

    #[test]
    fn a_read_error_stops_every_thread_and_is_reported() {
        let first = PIECE_BYTES as u64 + 5;
        for in_direct in [false, true] {
            let bad = fake(|f| {
                f.fail_at = Some((first, io::ErrorKind::PermissionDenied));
                f.delay = Duration::from_millis(2);
            });
            let reader = if in_direct {
                BulkReader::new(fake(|_| {}), Some(bad))
            } else {
                BulkReader::new(bad, None)
            };
            let all = pieces(&ranges(FILE_LEN)).unwrap().len();
            let e = error(load(&reader, 2, |_| {}));
            assert!(e.contains("reading 't0'"), "{e}");
            let bad = reader.direct.as_ref().unwrap_or(&reader.plain);
            let reads = bad.reads.load(Ordering::Relaxed);
            assert!(reads < all, "{reads} of {all} pieces read after an error");
        }
    }

    #[test]
    fn a_failed_copy_a_failed_sink_and_a_panic_are_errors() {
        let reader = BulkReader::new(fake(|_| {}), None);
        let e = error(load(&reader, 4, |s| s.fail_range = Some(7)));
        assert!(
            e.contains("copying 't7'") && e.contains("the copy failed"),
            "{e}"
        );
        let e = error(load(&reader, 4, |s| s.panic_range = Some(2)));
        assert!(e.contains("panicked"), "{e}");

        let made = AtomicUsize::new(0);
        let out = Mutex::new(ranges(FILE_LEN).iter().map(|r| vec![0; r.len]).collect());
        let e = error(read_ranges(&reader, &ranges(FILE_LEN), 4, || {
            if made.fetch_add(1, Ordering::Relaxed) == 2 {
                bail!("no page-locked memory");
            }
            Ok(Memory::new(&out))
        }));
        assert!(e.contains("no page-locked memory"), "{e}");
    }

    #[test]
    fn nothing_to_read_is_fine() -> Result<()> {
        let reader = BulkReader::new(fake(|_| {}), None);
        let out = Mutex::new(Vec::new());
        read_ranges(&reader, &[], 8, || Ok(Memory::new(&out)))
    }

    #[test]
    fn a_range_past_the_largest_offset_is_refused() {
        let reader = BulkReader::new(fake(|_| {}), None);
        let out = Mutex::new(vec![Vec::new()]);
        let range = ReadRange {
            name: "far".into(),
            file_offset: u64::MAX - 3,
            len: 10,
        };
        let e = error(read_ranges(&reader, &[range], 1, || Ok(Memory::new(&out))));
        assert!(e.contains("'far' overflows"), "{e}");
    }
}
