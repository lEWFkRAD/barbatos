//! Idle chats that outlive a restart (`BARBATOS_GLIMMER_KEEP_CHATS_DIR`, Linux only).
//!
//! Without this, the first message of every open chat after a restart reads the whole chat again.
//! With it, a clean stop writes the cache of the idle chats to one file, and the next start puts
//! it back where it was. Running chats, chats with images and chats on a LoRA overlay are left out.
//!
//! The file holds what people wrote, so:
//!
//! * The directory must be in memory, belong to this user and be closed to everybody else.
//! * The file is unlinked at the start of the next start, before anything reads it. What a failed
//!   start or a killed save leaves behind goes the same way.
//! * Logs carry counts, sizes and times, never tokens or checksums.
//!
//! A file that is not exactly what this very engine would have written is not used at all.

use super::super::dflash2::{DF2_KV_DIM, DF2_RING_CAP};
use super::*;
use barbatos_cuda_sys::PinnedBuf;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::{File, Metadata, OpenOptions};
use std::io::ErrorKind;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{DirBuilderExt, FileExt, MetadataExt, OpenOptionsExt};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

const FILE: &str = "chats.kv";
const PARTIAL: &str = "chats.kv.partial";
/// Format name and version.
const MAGIC: &[u8; 8] = b"BBCHATS1";
/// Where the first chat starts. The header before it is written last.
const DATA_AT: u64 = 4096;
const HEADER_BYTES: usize = 56;

/// Older files are not used. Long enough for a restart that needs a second try, short enough that
/// chats don't come back after the engine was stopped on purpose.
const MAX_AGE: Duration = Duration::from_secs(600);
/// Saving ends after this long, with the chats that are complete by then. The service manager
/// kills an engine that takes 20 s to stop, and other parts need some of that.
const SAVE_LIMIT: Duration = Duration::from_secs(5);
/// Never more than this, so that stopping and starting stay quick.
const MAX_BYTES: u64 = 8 << 30;
const PIECE: usize = 8 << 20;
const THREADS: usize = 8;

type Sum = [u8; 32];

/// How much a save may write: a quarter of the memory the machine has left, and half of what the
/// directory has left, because other programs use both.
fn byte_limit(available: u64, dir_free: u64) -> u64 {
    (available / 4).min(dir_free / 2).min(MAX_BYTES)
}

fn available_memory() -> Result<u64> {
    let info = std::fs::read_to_string("/proc/meminfo")?;
    let line = info.lines().find_map(|l| l.strip_prefix("MemAvailable:"));
    let kib = line.and_then(|l| l.trim().trim_end_matches("kB").trim().parse::<u64>().ok());
    Ok(kib.context("no MemAvailable in /proc/meminfo")? << 10)
}

/// Only this user can get at it.
fn check_private(m: &Metadata, what: &str) -> Result<()> {
    // SAFETY: always succeeds and touches no memory.
    let me = unsafe { libc::geteuid() };
    anyhow::ensure!(m.uid() == me, "{what} belongs to another user");
    anyhow::ensure!(m.mode() & 0o077 == 0, "{what} is open to other users");
    Ok(())
}

/// The checked and locked directory, and the chats the last engine left in it.
pub struct ChatKeeper {
    /// Also holds the lock that keeps a second engine out.
    dir: File,
    packs: String,
    left: Option<File>,
}

impl ChatKeeper {
    /// Call this before the slow part of a start. The file of the last engine has no name any
    /// more afterwards, so it is gone as soon as this value is, however the start ends.
    pub fn open(dir: &Path, packs: &[&Path]) -> Result<Self> {
        let created = match std::fs::DirBuilder::new().mode(0o700).create(dir) {
            Ok(()) => true,
            Err(e) if e.kind() == ErrorKind::AlreadyExists => false,
            Err(e) => return Err(e).context("creating the directory"),
        };
        let keeper = Self::open_existing(dir, packs);
        if created && keeper.is_err() {
            std::fs::remove_dir(dir).context("removing the directory again")?;
        }
        keeper
    }

    fn open_existing(dir: &Path, packs: &[&Path]) -> Result<Self> {
        let dir = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW)
            .open(dir)
            .context("opening the directory")?;
        check_private(&dir.metadata()?, "the directory")?;
        let mut keeper = Self {
            dir,
            packs: String::new(),
            left: None,
        };
        let kind = keeper.file_system()?.f_type as i64;
        const RAMFS_MAGIC: i64 = 0x8584_58f6;
        if kind != libc::TMPFS_MAGIC as i64 && kind != RAMFS_MAGIC {
            bail!("the directory is not in memory (tmpfs or ramfs)");
        }
        // SAFETY: a plain call on an open descriptor.
        if unsafe { libc::flock(keeper.dir.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
            bail!("another engine uses the directory");
        }
        for pack in packs {
            let m = std::fs::metadata(pack)?;
            let (len, dev, ino) = (m.len(), m.dev(), m.ino());
            let (s, ns) = (m.mtime(), m.mtime_nsec());
            keeper.packs += &format!("{len}:{dev}:{ino}:{s}.{ns};");
        }
        let left = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(keeper.path(FILE));
        keeper.remove(PARTIAL)?;
        keeper.remove(FILE)?;
        match left {
            Ok(file) => match check_left(&file.metadata()?) {
                Ok(()) => keeper.left = Some(file),
                Err(e) => tracing::warn!("saved chats not used: {e:#}"),
            },
            Err(e) if e.kind() == ErrorKind::NotFound => {}
            Err(e) => tracing::warn!("saved chats not used: {e}"),
        }
        Ok(keeper)
    }

    /// A name in the directory that was checked, even if its path leads elsewhere by now.
    fn path(&self, name: &str) -> PathBuf {
        format!("/proc/self/fd/{}/{name}", self.dir.as_raw_fd()).into()
    }

    fn remove(&self, name: &str) -> Result<()> {
        match std::fs::remove_file(self.path(name)) {
            Err(e) if e.kind() != ErrorKind::NotFound => Err(e).context("deleting old chats"),
            _ => Ok(()),
        }
    }

    fn file_system(&self) -> Result<libc::statfs> {
        // SAFETY: all zeros is a valid `statfs`, and the call only fills it in.
        let mut st: libc::statfs = unsafe { std::mem::zeroed() };
        if unsafe { libc::fstatfs(self.dir.as_raw_fd(), &mut st) } != 0 {
            return Err(std::io::Error::last_os_error()).context("reading the file system type");
        }
        Ok(st)
    }

    fn free_bytes(&self) -> Result<u64> {
        let st = self.file_system()?;
        // A file system without a size limit reports no blocks at all.
        let unlimited = st.f_blocks == 0;
        let free = (st.f_bavail as u64).saturating_mul(st.f_bsize as u64);
        Ok(if unlimited { u64::MAX } else { free })
    }

    /// Everything the cached rows depend on, by name. Chats only go back to an engine where all
    /// of it is the same.
    fn identity(&self, layout: &GlimmerKvLayout, rings: usize) -> Result<Vec<(String, String)>> {
        let program = std::fs::read("/proc/self/exe").context("reading the engine's own file")?;
        let mut settings: Vec<_> = std::env::vars_os()
            .filter(|(k, _)| k.as_encoded_bytes().starts_with(b"BARBATOS_"))
            .collect();
        settings.sort();
        let hash = |b: &[u8]| format!("{:x}", Sha256::digest(b));
        let layout = format!("{layout:?} rings={rings}x{DF2_RING_CAP}x{DF2_KV_DIM}");
        Ok([
            ("engine build", hash(&program)),
            ("model files", self.packs.clone()),
            ("settings", hash(format!("{settings:?}").as_bytes())),
            ("cache layout", layout),
        ]
        .map(|(k, v)| (k.to_string(), v))
        .to_vec())
    }

    /// Write `chats` under a temporary name and give the file its real one once it is complete.
    /// Returns how many chats it holds.
    fn write<C: Copier>(
        &self,
        meta: Meta,
        memory: &Memory,
        deadline: Instant,
        copier: impl Fn() -> Result<C> + Sync,
    ) -> Result<(usize, u64)> {
        let write = || {
            let file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .custom_flags(libc::O_NOFOLLOW)
                .open(self.path(PARTIAL))
                .context("creating the file")?;
            let written = write_chats(&file, meta, memory, deadline, copier)?;
            if written.0 > 0 {
                std::fs::rename(self.path(PARTIAL), self.path(FILE)).context("naming the file")?;
            }
            Ok(written)
        };
        let written = write();
        if !matches!(written, Ok((1.., _))) {
            self.remove(PARTIAL)?;
        }
        written
    }
}

fn check_left(m: &Metadata) -> Result<()> {
    anyhow::ensure!(m.is_file(), "not a plain file");
    check_private(m, "the file")?;
    let age = m
        .modified()?
        .elapsed()
        .context("the file is from the future")?;
    anyhow::ensure!(age <= MAX_AGE, "too old ({} s)", age.as_secs());
    Ok(())
}

/// What the engine knows about an idle chat, besides its rows.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Chat {
    slot: usize,
    tokens: Vec<i32>,
    window_from: usize,
    last_used_seq: u64,
    /// Where its checkpoints are, first to last.
    checkpoints: Vec<usize>,
    turn_at: usize,
    /// Committed length of the drafter's ring, for slots that have one.
    drafted: Option<usize>,
    drafter_synced: bool,
    /// One checksum per [`Piece`] of its rows.
    sums: Vec<Sum>,
}

#[derive(Serialize, Deserialize)]
struct Meta {
    identity: Vec<(String, String)>,
    use_seq: u64,
    /// Newest first.
    chats: Vec<Chat>,
}

impl Chat {
    /// `None` for a slot that has nothing to keep, or that must not be kept.
    fn of(s: &GlimmerSlotRuntime) -> Option<Self> {
        let tokens = s.kv_tokens();
        let plain = s.overlay_id == 0
            && s.overlay_handle.is_none()
            && s.vision_embeddings.is_none()
            && !tokens.contains(&(GLIMMER_IMAGE_TOKEN_ID as i32));
        let idle = s.state == GlimmerSlotState::Finished;
        // Shorter ones are never reused.
        let useful = tokens.len() > GLIMMER_MIN_PREFIX_REUSE && tokens.len() == s.kv_len();
        (idle && plain && useful).then(|| Self {
            slot: s.slot_id,
            window_from: s.window_from,
            last_used_seq: s.last_used_seq,
            checkpoints: s.checkpoints.iter().map(|c| c.pos).collect(),
            // Past the end if the turn was cancelled while its prompt was still being read.
            turn_at: s.turn_at.min(tokens.len()),
            drafted: None,
            drafter_synced: true,
            sums: Vec::new(),
            tokens,
        })
    }

    /// `buffers` hold the rows of its checkpoints, in their order.
    fn put_into(self, s: &mut GlimmerSlotRuntime, buffers: Vec<Arc<u64>>) {
        s.reset();
        s.prefix_hash = prefix_hash(&self.tokens);
        s.prompt_cursor = self.tokens.len();
        s.pos = self.tokens.len() as i32;
        s.prompt = self.tokens;
        s.window_from = self.window_from;
        s.last_used_seq = self.last_used_seq;
        s.turn_at = self.turn_at;
        for (p, buf) in self.checkpoints.into_iter().zip(buffers) {
            checkpoint::add(s, p, buf);
        }
        s.stop_reason = Some(GlimmerStopReason::Cancelled);
        s.state = GlimmerSlotState::Finished;
    }
}

/// Where the rows of all slots are.
struct Memory<'a> {
    layout: &'a GlimmerKvLayout,
    global: [u64; 2],
    swa: [u64; 2],
    /// Keys and values of each drafter layer.
    rings: Vec<u64>,
    ring_slots: usize,
    /// Buffers of the checkpoints of each slot, in their order.
    snapshots: HashMap<usize, Vec<u64>>,
}

impl Memory<'_> {
    /// Address and size of every row that a later turn may read of this chat, and nothing else:
    /// the rings can still hold rows of a chat that used the slot before.
    fn regions(&self, c: &Chat) -> Result<Vec<(u64, usize)>> {
        let (l, len, slot) = (self.layout, c.tokens.len(), c.slot as u64);
        let fits = c.slot < l.max_slots && len <= l.max_ctx && c.window_from <= len;
        let inside = |p: &usize| l.sliding_window <= *p && *p <= len;
        let checkpoint_fits = c.checkpoints.iter().all(inside)
            && c.checkpoints.windows(2).all(|p| p[0] < p[1])
            && c.turn_at <= len;
        let has_ring = c.slot < self.ring_slots;
        if !fits || !checkpoint_fits || c.drafted.is_some() != has_ring {
            bail!("a chat does not fit its slot");
        }
        let mut out = Vec::new();
        for side in self.global {
            for layer in 0..l.n_global as u64 {
                let base = side + layer * l.global_layer_bytes + slot * l.global_slot_layer_bytes;
                out.push((base, len * l.global_tok_bytes as usize));
            }
        }
        // As in `GlimmerSlotRuntime::ring_start`.
        let from = (c.window_from).max((len + DF2_MAX_DRAFT_K).saturating_sub(l.swa_cap));
        let ranges = l.ring_ranges(from, len.saturating_sub(from));
        for side in self.swa {
            for layer in 0..l.n_swa as u64 {
                let base = side + layer * l.swa_layer_bytes + slot * l.swa_slot_layer_bytes;
                for &(row, count) in &ranges {
                    let at = base + row as u64 * l.swa_tok_bytes;
                    out.push((at, count * l.swa_tok_bytes as usize));
                }
            }
        }
        if let Some(drafted) = c.drafted {
            let row = DF2_KV_DIM * 2;
            for ring in &self.rings {
                let base = ring + slot * (DF2_RING_CAP * row) as u64;
                out.push((base, drafted.min(DF2_RING_CAP) * row));
            }
        }
        if !c.checkpoints.is_empty() {
            let at = self.snapshots.get(&c.slot);
            let at = at.filter(|at| at.len() == c.checkpoints.len());
            let at = at.context("no checkpoint buffer")?;
            out.extend(at.iter().map(|&at| (at, checkpoint::buffer_bytes(l))));
        }
        Ok(out)
    }
}

/// Up to [`PIECE`] bytes of one chat: together in the file, scattered in GPU memory.
#[derive(Default)]
struct Piece {
    at: u64,
    bytes: usize,
    copies: Vec<(u64, usize)>,
}

fn pieces(regions: &[(u64, usize)], mut at: u64) -> Vec<Piece> {
    let mut out: Vec<Piece> = Vec::new();
    for &(mut addr, mut left) in regions {
        while left > 0 {
            if out.last().is_none_or(|p| p.bytes == PIECE) {
                out.push(Piece {
                    at,
                    ..Default::default()
                });
            }
            let p = out.last_mut().expect("just added");
            let n = left.min(PIECE - p.bytes);
            p.copies.push((addr, n));
            p.bytes += n;
            at += n as u64;
            addr += n as u64;
            left -= n;
        }
    }
    out
}

fn size(regions: &[(u64, usize)]) -> u64 {
    regions.iter().map(|r| r.1 as u64).sum()
}

/// Moves one piece between GPU memory and its own buffer. A trait so that tests need no GPU.
trait Copier {
    fn buf(&mut self) -> &mut [u8];
    fn copy(&mut self, copies: &[(u64, usize)], to_gpu: bool) -> Result<()>;
}

struct GpuCopier {
    stream: CudaStream,
    buf: PinnedBuf,
}

impl GpuCopier {
    fn new() -> Result<Self> {
        Ok(Self {
            stream: CudaStream::new()?,
            buf: PinnedBuf::alloc(PIECE)?,
        })
    }
}

impl Copier for GpuCopier {
    fn buf(&mut self) -> &mut [u8] {
        self.buf.as_mut_slice()
    }

    fn copy(&mut self, copies: &[(u64, usize)], to_gpu: bool) -> Result<()> {
        let mut rest = self.buf.as_mut_slice();
        let stream = self.stream.raw();
        for &(addr, n) in copies {
            let (host, after) = rest.split_at_mut(n);
            rest = after;
            // SAFETY: `host` holds `n` bytes, and `addr` comes from `Memory::regions`, which stays
            // inside buffers that the executor keeps alive. `sync` below ends the copies.
            check(unsafe {
                if to_gpu {
                    ffi::barbatos_cuda_memcpy_h2d_async(addr as _, host.as_ptr().cast(), n, stream)
                } else {
                    ffi::barbatos_cuda_memcpy_d2h_async(
                        host.as_mut_ptr().cast(),
                        addr as _,
                        n,
                        stream,
                    )
                }
            })?;
        }
        Ok(self.stream.sync()?)
    }
}

/// Copy all pieces between the file and the GPU, in order, on a few threads. With `expect`, from
/// the file, and every checksum must match. Without, to the file, until `deadline` or until the
/// directory is full: pieces that were not written have no checksum in the result.
fn copy_pieces<C: Copier>(
    file: &File,
    pieces: &[Piece],
    expect: Option<&[Sum]>,
    deadline: Option<Instant>,
    copier: impl Fn() -> Result<C> + Sync,
) -> Result<Vec<Option<Sum>>> {
    let next = AtomicUsize::new(0);
    let done: Vec<OnceLock<Sum>> = pieces.iter().map(|_| OnceLock::new()).collect();
    let one = |c: &mut C, i: usize, p: &Piece| -> Result<Sum> {
        let Some(expect) = expect else {
            c.copy(&p.copies, false)?;
            let bytes = &c.buf()[..p.bytes];
            file.write_all_at(bytes, p.at)?;
            return Ok(Sha256::digest(bytes).into());
        };
        let bytes = &mut c.buf()[..p.bytes];
        file.read_exact_at(bytes, p.at)
            .context("the file is cut short")?;
        let sum: Sum = Sha256::digest(&*bytes).into();
        anyhow::ensure!(expect.get(i) == Some(&sum), "a chat is damaged");
        c.copy(&p.copies, true)?;
        Ok(sum)
    };
    let work = || -> Result<()> {
        let mut c = copier()?;
        loop {
            let i = next.fetch_add(1, Relaxed);
            let Some(p) = pieces.get(i) else {
                return Ok(());
            };
            if deadline.is_some_and(|d| Instant::now() >= d) {
                return Ok(());
            }
            if let Err(e) = one(&mut c, i, p).map(|sum| done[i].set(sum)) {
                next.store(pieces.len(), Relaxed);
                let io = e.downcast_ref::<std::io::Error>().map(|e| e.kind());
                let full = expect.is_none() && io == Some(ErrorKind::StorageFull);
                return if full { Ok(()) } else { Err(e) };
            }
        }
    };
    std::thread::scope(|s| {
        let n = THREADS.min(pieces.len());
        let threads: Vec<_> = (0..n).map(|_| s.spawn(work)).collect();
        // All of them first: the scope panics for a panic that nobody asked about.
        let results: Vec<_> = threads.into_iter().map(|t| t.join()).collect();
        for r in results {
            r.map_err(|_| anyhow!("a copy thread stopped"))??;
        }
        anyhow::Ok(())
    })?;
    Ok(done.into_iter().map(OnceLock::into_inner).collect())
}

fn write_chats<C: Copier>(
    file: &File,
    mut meta: Meta,
    memory: &Memory,
    deadline: Instant,
    copier: impl Fn() -> Result<C> + Sync,
) -> Result<(usize, u64)> {
    let (mut all, mut ends, mut end) = (Vec::new(), Vec::new(), DATA_AT);
    for c in &meta.chats {
        let regions = memory.regions(c)?;
        all.extend(pieces(&regions, end));
        end += size(&regions);
        ends.push((all.len(), end));
    }
    let sums = copy_pieces(file, &all, None, Some(deadline), copier)?;
    // The chats before the first one that is not complete.
    let (mut complete, mut first, mut end) = (0, 0, DATA_AT);
    for (c, &(last, chat_end)) in meta.chats.iter_mut().zip(&ends) {
        let Some(own) = sums[first..last].iter().copied().collect() else {
            break;
        };
        c.sums = own;
        (complete, first, end) = (complete + 1, last, chat_end);
    }
    // Also gives back the space for the rest, if the directory is full.
    file.set_len(end)?;
    meta.chats.truncate(complete);
    if complete == 0 {
        return Ok((0, 0));
    }
    let text = serde_json::to_vec(&meta)?;
    file.write_all_at(&text, end)?;
    let mut header = MAGIC.to_vec();
    header.extend(end.to_le_bytes());
    header.extend((text.len() as u64).to_le_bytes());
    header.extend(Sha256::digest(&text));
    file.write_all_at(&header, 0)?;
    Ok((complete, end + text.len() as u64))
}

/// Read and check everything but the rows.
fn read_meta(file: &File, identity: &[(String, String)]) -> Result<Meta> {
    let mut header = [0; HEADER_BYTES];
    file.read_exact_at(&mut header, 0)
        .context("the file is cut short")?;
    let (magic, rest) = header.split_at(8);
    anyhow::ensure!(magic == MAGIC, "not a complete file of this format version");
    let number = |b: &[u8]| b.iter().rev().fold(0, |n, &b| n << 8 | b as u64);
    let (at, len) = (number(&rest[..8]), number(&rest[8..16]));
    let end = at.checked_add(len);
    anyhow::ensure!(
        end == Some(file.metadata()?.len()),
        "the file has the wrong size"
    );
    let mut text = vec![0; len as usize];
    file.read_exact_at(&mut text, at)?;
    anyhow::ensure!(
        Sha256::digest(&text)[..] == rest[16..],
        "the list of chats is damaged"
    );
    // The error of the parser could quote the text.
    let meta: Meta =
        serde_json::from_slice(&text).map_err(|_| anyhow!("unreadable list of chats"))?;
    for (i, (name, value)) in identity.iter().enumerate() {
        let same = meta
            .identity
            .get(i)
            .is_some_and(|(n, v)| n == name && v == value);
        anyhow::ensure!(same, "saved with another {name}");
    }
    let mut seen = std::collections::HashSet::new();
    anyhow::ensure!(
        meta.chats.iter().all(|c| seen.insert(c.slot)),
        "two chats in one slot"
    );
    Ok(meta)
}

/// Copy the rows of the chats in `slots` to the GPU, if every one of them is as it was saved.
fn read_rows<C: Copier>(
    file: &File,
    chats: &[Chat],
    slots: &[usize],
    mut memory: Memory,
    copier: impl Fn() -> Result<C> + Sync,
) -> Result<()> {
    let (mut all, mut sums, mut at) = (Vec::new(), Vec::new(), DATA_AT);
    for c in chats {
        let wanted = slots.contains(&c.slot);
        if !wanted {
            // It may have no checkpoint buffer. Only the size of its rows counts.
            let none = vec![0; c.checkpoints.len()];
            memory.snapshots.insert(c.slot, none);
        }
        let regions = memory.regions(c)?;
        let own = pieces(&regions, at);
        anyhow::ensure!(own.len() == c.sums.len(), "a chat has the wrong size");
        at += size(&regions);
        if wanted {
            all.extend(own);
            sums.extend_from_slice(&c.sums);
        }
    }
    copy_pieces(file, &all, Some(&sums), None, copier)?;
    Ok(())
}

impl GlimmerExecutor {
    fn chat_memory(&self) -> Memory<'_> {
        let kv = &self.kv_pool;
        let df2 = self.dflash2.as_ref();
        Memory {
            layout: &kv.layout,
            global: [kv.global_k.device_addr(), kv.global_v.device_addr()],
            swa: [kv.swa_k.device_addr(), kv.swa_v.device_addr()],
            rings: df2.map_or(Vec::new(), |d| d.ring_addrs()),
            ring_slots: df2.map_or(0, |d| d.ring_slots()),
            snapshots: (self.pool.slots.iter())
                .filter_map(|s| Some((s.slot_id, self.checkpoints.addrs(s)?)))
                .collect(),
        }
    }

    /// Write the idle chats for the next start. Only for a clean stop, between two steps.
    pub(super) fn save_chats(&mut self, keeper: &ChatKeeper) {
        let start = Instant::now();
        let idle = |s: &&GlimmerSlotRuntime| s.state == GlimmerSlotState::Finished;
        let idle = self.pool.slots.iter().filter(idle).count();
        match self.try_save_chats(keeper, start + SAVE_LIMIT) {
            Ok((chats, bytes)) => tracing::info!(
                chats,
                not_saved = idle - chats,
                mib = bytes >> 20,
                ms = start.elapsed().as_millis() as u64,
                "saved idle chats for the next start"
            ),
            Err(e) => tracing::warn!("could not save the idle chats: {e:#}"),
        }
    }

    fn try_save_chats(&mut self, keeper: &ChatKeeper, deadline: Instant) -> Result<(usize, u64)> {
        self.stream.sync()?;
        let memory = self.chat_memory();
        let mut chats: Vec<Chat> = self.pool.slots.iter().filter_map(Chat::of).collect();
        chats.retain(|c| self.kv_pool.covers(c.slot, c.tokens.len()));
        chats.sort_by_key(|c| std::cmp::Reverse(c.last_used_seq));
        for c in &mut chats {
            let df2 = self.dflash2.as_ref().filter(|d| c.slot < d.ring_slots());
            c.drafted = df2.map(|d| d.committed_len(c.slot));
            c.drafter_synced = self.slot_df2_synced[c.slot];
        }
        let mut left = byte_limit(available_memory()?, keeper.free_bytes()?);
        let mut chosen = Vec::new();
        for c in chats {
            // One chat that can't be saved must not cost the others.
            let bytes = match memory.regions(&c) {
                Ok(regions) => size(&regions),
                Err(e) => {
                    tracing::warn!(slot = c.slot, "idle chat not saved: {e:#}");
                    continue;
                }
            };
            if bytes <= left {
                left -= bytes;
                chosen.push(c);
            }
        }
        if chosen.is_empty() {
            return Ok((0, 0));
        }
        let meta = Meta {
            identity: keeper.identity(memory.layout, memory.ring_slots)?,
            use_seq: self.pool.use_seq,
            chats: chosen,
        };
        keeper.write(meta, &memory, deadline, GpuCopier::new)
    }

    /// Put back the chats of the last engine, and save this one's when it stops. Call it before
    /// the first turn. A file that can't be used leaves the engine as it was.
    pub fn keep_chats(&mut self, mut keeper: ChatKeeper) {
        if let Some(file) = keeper.left.take() {
            let start = Instant::now();
            let mut taken = Vec::new();
            match self.try_restore_chats(&keeper, &file, &mut taken) {
                Ok(no_room) => tracing::info!(
                    chats = taken.len(),
                    no_room,
                    ms = start.elapsed().as_millis() as u64,
                    "restored idle chats"
                ),
                Err(e) => {
                    tracing::warn!("saved chats not used: {e:#}");
                    for slot in taken {
                        if let Err(e) = self.kv_pool.trim_slot(slot, 0, &self.stream) {
                            tracing::warn!(slot, "could not give back KV pages: {e:#}");
                        }
                    }
                }
            }
        }
        self.keeper = Some(keeper);
    }

    /// Returns how many chats had no room. No slot changes before all rows are in place;
    /// `taken` are the slots that have memory for theirs.
    fn try_restore_chats(
        &mut self,
        keeper: &ChatKeeper,
        file: &File,
        taken: &mut Vec<usize>,
    ) -> Result<usize> {
        let rings = self.dflash2.as_ref().map_or(0, |d| d.ring_slots());
        let meta = read_meta(file, &keeper.identity(&self.kv_pool.layout, rings)?)?;
        let fresh = |s: &GlimmerSlotRuntime| s.state == GlimmerSlotState::Free;
        anyhow::ensure!(
            self.pool.slots.iter().all(fresh),
            "the engine already has chats"
        );
        // Holding a buffer keeps it from the next chat. After an error all of them are free again.
        let (mut held, mut snapshots) = (HashMap::new(), HashMap::new());
        for c in &meta.chats {
            anyhow::ensure!(c.slot < self.pool.max_slots, "a chat has no slot");
            let claimed = c.checkpoints.iter().map(|_| self.checkpoints.claim_addr());
            let Some(claimed) = claimed.collect::<Option<Vec<_>>>() else {
                continue;
            };
            if self.map_if_room(c.slot, c.tokens.len())? {
                taken.push(c.slot);
                let (ids, at): (Vec<_>, Vec<_>) = claimed.into_iter().unzip();
                held.insert(c.slot, ids);
                snapshots.insert(c.slot, at);
            }
        }
        // New pages are zeroed on this stream.
        self.stream.sync()?;
        let memory = Memory {
            snapshots,
            ..self.chat_memory()
        };
        read_rows(file, &meta.chats, taken, memory, GpuCopier::new)?;
        let found = meta.chats.len();
        for c in meta.chats {
            if !taken.contains(&c.slot) {
                continue;
            }
            if let (Some(df2), Some(n)) = (self.dflash2.as_mut(), c.drafted) {
                df2.restore_committed(c.slot, n)?;
            }
            self.slot_df2_synced[c.slot] = c.drafter_synced;
            let slot = c.slot;
            let buffers = held.remove(&slot).unwrap_or_default();
            c.put_into(&mut self.pool.slots[slot], buffers);
        }
        self.pool.use_seq = meta.use_seq;
        Ok(found - taken.len())
    }
}

#[cfg(test)]
mod tests;
