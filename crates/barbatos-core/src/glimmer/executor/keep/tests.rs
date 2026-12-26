use super::*;
use crate::glimmer::GlimmerGeometry;
use std::os::unix::fs::{symlink, PermissionsExt};

const SLOTS: usize = 4;
const RINGS: usize = 3;
const WINDOW: usize = 8;
const CTX: usize = 256;
const RING_ROW: usize = DF2_KV_DIM * 2;

/// A directory of its own in memory, removed at the end.
struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Self {
        let dir = PathBuf::from(format!(
            "/dev/shm/barbatos-keep-{}-{name}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        Self(dir)
    }
    fn open(&self) -> Result<ChatKeeper> {
        ChatKeeper::open(&self.0, &[])
    }
    fn names(&self) -> Vec<String> {
        let entries = std::fs::read_dir(&self.0).unwrap();
        let name = |e: std::io::Result<std::fs::DirEntry>| e.unwrap().file_name();
        let mut names: Vec<_> = entries.map(|e| name(e).into_string().unwrap()).collect();
        names.sort();
        names
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// GPU memory, played by host memory.
struct FakeGpu {
    layout: GlimmerKvLayout,
    /// Global K and V, sliding-window K and V, one drafter layer's K and V, then the
    /// buffers of the checkpoints.
    bufs: Vec<Vec<u8>>,
}

impl FakeGpu {
    fn new(seed: u64) -> Self {
        let mut geom = GlimmerGeometry::stock();
        geom.sliding_window = WINDOW;
        let mut l =
            GlimmerKvLayout::compute(&geom, &GlimmerKvPoolConfig::new(SLOTS, CTX, 8)).unwrap();
        l.swa_cap = 64;
        l.swa_slot_layer_bytes = l.swa_cap as u64 * l.swa_tok_bytes;
        l.swa_layer_bytes = SLOTS as u64 * l.swa_slot_layer_bytes;
        l.swa_side_bytes = l.n_swa as u64 * l.swa_layer_bytes;
        let (global, swa) = (l.global_side_bytes as usize, l.swa_side_bytes as usize);
        let ring = RINGS * DF2_RING_CAP * RING_ROW;
        let mut sizes = vec![global, global, swa, swa, ring, ring];
        sizes.extend([checkpoint::buffer_bytes(&l); 3]);
        let mut x = seed;
        let mut random = |n: usize| {
            let mut bytes = Vec::with_capacity(n + 8);
            while bytes.len() < n {
                x = x
                    .wrapping_mul(0x5851_f42d_4c95_7f2d)
                    .wrapping_add(0x1405_7b7e_f767_814f);
                bytes.extend((x ^ (x >> 29)).to_le_bytes());
            }
            bytes.truncate(n);
            bytes
        };
        let bufs = sizes.into_iter().map(&mut random).collect();
        Self { layout: l, bufs }
    }

    fn memory(&self) -> Memory<'_> {
        let at = |i: usize| self.bufs[i].as_ptr() as u64;
        Memory {
            layout: &self.layout,
            global: [at(0), at(1)],
            swa: [at(2), at(3)],
            rings: vec![at(4), at(5)],
            ring_slots: RINGS,
            snapshots: [(0, vec![at(6), at(7)]), (2, vec![at(8)])].into(),
        }
    }

    /// Every row the chat owns, read from the buffers.
    fn rows(&self, c: &Chat) -> Vec<u8> {
        let mut out = Vec::new();
        for (addr, n) in self.memory().regions(c).unwrap() {
            let inside = |b: &&Vec<u8>| {
                let start = b.as_ptr() as u64;
                start <= addr && addr + n as u64 <= start + b.len() as u64
            };
            let buf = self.bufs.iter().find(inside).expect("inside one buffer");
            let from = (addr - buf.as_ptr() as u64) as usize;
            out.extend_from_slice(&buf[from..from + n]);
        }
        out
    }
}

struct FakeCopier {
    buf: Vec<u8>,
    /// The directory is full when it comes to this row.
    full_at: Option<u64>,
}

fn copier(full_at: Option<u64>) -> impl Fn() -> Result<FakeCopier> + Sync {
    move || {
        Ok(FakeCopier {
            buf: vec![0; PIECE],
            full_at,
        })
    }
}

impl Copier for FakeCopier {
    fn buf(&mut self) -> &mut [u8] {
        &mut self.buf
    }
    fn copy(&mut self, copies: &[(u64, usize)], to_gpu: bool) -> Result<()> {
        if copies.iter().any(|c| Some(c.0) == self.full_at) {
            return Err(std::io::Error::from(ErrorKind::StorageFull).into());
        }
        let mut at = 0;
        for &(addr, n) in copies {
            let host = self.buf[at..at + n].as_mut_ptr();
            at += n;
            // SAFETY: `FakeGpu::rows` checks that the regions are inside its buffers, and no
            // two pieces overlap.
            unsafe {
                if to_gpu {
                    std::ptr::copy_nonoverlapping(host, addr as *mut u8, n);
                } else {
                    std::ptr::copy_nonoverlapping(addr as *const u8, host, n);
                }
            }
        }
        Ok(())
    }
}

/// Slot 0: longer than its ring, with two checkpoints. 1: short. 2: its ring starts late, and it
/// has a checkpoint. 3: beyond
/// the drafter's rings.
fn pool() -> GlimmerSlotPool {
    let mut pool = GlimmerSlotPool::new(SLOTS, CTX);
    for (slot, len, answer) in [(3, 90, 5), (0, 200, 31), (2, 60, 9), (1, 20, 4)] {
        let prompt: Vec<i32> = (0..len).map(|i| (slot * 1000 + i) as i32).collect();
        pool.admit_at(slot, &prompt, GlimmerSamplingParams::greedy(), 64, 0)
            .unwrap();
        let s = &mut pool.slots[slot];
        s.generated = (0..answer).map(|i| 7000 + i).collect();
        s.prompt_cursor = len;
        // The last token of an answer is never fed.
        s.pos = (len as i32) + answer - 1;
        pool.finish(slot, GlimmerStopReason::Eos);
    }
    pool.slots[0].turn_at = 160;
    for (slot, p) in [(0, 150), (0, 90), (2, 45)] {
        checkpoint::add(&mut pool.slots[slot], p, Arc::new(p as u64));
    }
    pool.slots[2].window_from = 33;
    pool
}

fn chats(pool: &GlimmerSlotPool) -> Vec<Chat> {
    let mut chats: Vec<Chat> = pool.slots.iter().filter_map(Chat::of).collect();
    chats.sort_by_key(|c| std::cmp::Reverse(c.last_used_seq));
    for c in &mut chats {
        // Also a drafter that is behind its chat, as after a crowded step.
        c.drafted = (c.slot < RINGS).then(|| c.tokens.len() - 3 * c.slot);
        c.drafter_synced = c.slot != 2;
    }
    chats
}

fn identity() -> Vec<(String, String)> {
    let own = |(a, b): (&str, &str)| (a.to_string(), b.to_string());
    [("engine build", "a"), ("settings", "b")].map(own).to_vec()
}

fn meta(pool: &GlimmerSlotPool) -> Meta {
    Meta {
        identity: identity(),
        use_seq: pool.use_seq,
        chats: chats(pool),
    }
}

fn later() -> Instant {
    Instant::now() + Duration::from_secs(600)
}

fn save(dir: &Dir, pool: &GlimmerSlotPool, gpu: &FakeGpu) -> usize {
    let keeper = dir.open().unwrap();
    keeper
        .write(meta(pool), &gpu.memory(), later(), copier(None))
        .unwrap()
        .0
}

fn restore(file: &File, gpu: &FakeGpu) -> Result<(GlimmerSlotPool, Vec<Chat>)> {
    let meta = read_meta(file, &identity())?;
    let slots: Vec<usize> = meta.chats.iter().map(|c| c.slot).collect();
    read_rows(file, &meta.chats, &slots, gpu.memory(), copier(None))?;
    let mut pool = GlimmerSlotPool::new(SLOTS, CTX);
    pool.use_seq = meta.use_seq;
    for c in meta.chats.clone() {
        let slot = c.slot;
        let buffers = c.checkpoints.iter().map(|&p| Arc::new(p as u64)).collect();
        c.put_into(&mut pool.slots[slot], buffers);
    }
    Ok((pool, meta.chats))
}

#[test]
fn a_restored_chat_is_the_saved_one() {
    let dir = Dir::new("same");
    let (before, gpu) = (pool(), FakeGpu::new(1));
    assert_eq!(save(&dir, &before, &gpu), 4);
    assert_eq!(dir.names(), [FILE]);
    let mode = std::fs::metadata(dir.0.join(FILE))
        .unwrap()
        .permissions()
        .mode();
    assert_eq!(mode & 0o777, 0o600);

    let mut keeper = dir.open().unwrap();
    // Nobody can open it any more, before a single byte is read.
    assert!(dir.names().is_empty());
    let other = FakeGpu::new(2);
    let (after, restored) = restore(&keeper.left.take().unwrap(), &other).unwrap();

    let saved = chats(&before);
    for (a, b) in saved.iter().zip(&restored) {
        let b = Chat {
            sums: Vec::new(),
            ..b.clone()
        };
        assert_eq!(a, &b);
        assert!(gpu.rows(a) == other.rows(&b), "rows of slot {}", a.slot);
    }
    assert_eq!(after.use_seq, before.use_seq);
    let cap = gpu.layout.swa_cap;
    for (a, b) in before.slots.iter().zip(&after.slots) {
        assert_eq!(a.kv_tokens(), b.kv_tokens());
        assert_eq!((a.state, a.kv_len(), a.pos), (b.state, b.kv_len(), b.pos));
        assert_eq!(a.ring_start(cap), b.ring_start(cap));
        assert_eq!((a.window_from, a.turn_at), (b.window_from, b.turn_at));
        let at = |s: &GlimmerSlotRuntime| s.checkpoints.iter().map(|c| c.pos).collect::<Vec<_>>();
        assert_eq!(at(a), at(b));
        assert_eq!(a.last_used_seq, b.last_used_seq);
    }
    // The same turns go to the same slots and reuse the same part: a follow-up, one that needs
    // the checkpoint, one that shares too little, and a new chat.
    for slot in 0..SLOTS {
        let text = before.slots[slot].kv_tokens();
        for shared in [text.len(), text.len() * 4 / 5, text.len() / 2, 0] {
            let mut prompt = text[..shared].to_vec();
            prompt.extend([9001; 30]);
            let plan = |p: &GlimmerSlotPool| {
                plan_prefix_admit(p, &prompt, false, true, Some(RINGS), WINDOW, cap, 16).unwrap()
            };
            assert_eq!(plan(&before), plan(&after), "slot {slot}, {shared} shared");
        }
    }
}

#[test]
fn only_the_rows_of_the_chat_go_into_the_file() {
    // A chat that took over the slot of a longer one: the old rows are still in the ring.
    let (p, gpu) = (pool(), FakeGpu::new(1));
    let c = chats(&p).into_iter().find(|c| c.slot == 2).unwrap();
    let l = &gpu.layout;
    let swa = 2 * l.n_swa * (68 - 33) * l.swa_tok_bytes as usize;
    let global = 2 * l.n_global * 68 * l.global_tok_bytes as usize;
    let drafter = 2 * (68 - 6) * RING_ROW;
    let snapshot = checkpoint::buffer_bytes(l);
    assert_eq!(gpu.rows(&c).len(), swa + global + drafter + snapshot);
}

#[test]
fn chats_that_must_not_be_kept_are_left_out() {
    let keep = |change: fn(&mut GlimmerSlotRuntime)| {
        let mut p = pool();
        change(&mut p.slots[1]);
        chats(&p).iter().any(|c| c.slot == 1)
    };
    assert!(keep(|_| {}));
    assert!(!keep(|s| s.state = GlimmerSlotState::Decode));
    assert!(!keep(|s| s.state = GlimmerSlotState::Prefill));
    assert!(!keep(|s| s.overlay_id = 7));
    assert!(!keep(|s| s.prompt[3] = GLIMMER_IMAGE_TOKEN_ID as i32));
    assert!(!keep(
        |s| s.vision_embeddings = GlimmerVisionEmbeddings::new(vec![0.5; 4], 4).ok()
    ));
    // Released on purpose: a failed step, a probe, or memory that another chat needed.
    assert!(!keep(|s| s.reset()));
}

#[test]
fn a_chat_cancelled_while_its_prompt_was_read_is_kept() {
    let mut p = GlimmerSlotPool::new(SLOTS, CTX);
    let prompt: Vec<i32> = (0..200).collect();
    p.admit_at(1, &prompt, GlimmerSamplingParams::greedy(), 64, 0)
        .unwrap();
    p.slots[1].prompt_cursor = 100;
    p.slots[1].pos = 100;
    p.slots[1].turn_at = 190;
    p.finish(1, GlimmerStopReason::Cancelled);
    let gpu = FakeGpu::new(1);
    let dir = Dir::new("cancelled");
    assert_eq!(chats(&p)[0].tokens.len(), 100);
    assert_eq!(save(&dir, &p, &gpu), 1);
    let file = dir.open().unwrap().left.take().unwrap();
    let (after, _) = restore(&file, &FakeGpu::new(2)).unwrap();
    assert_eq!(after.slots[1].kv_tokens(), prompt[..100]);
}

#[test]
fn a_damaged_file_is_not_used() {
    let dir = Dir::new("damaged");
    let (p, gpu) = (pool(), FakeGpu::new(1));
    save(&dir, &p, &gpu);
    let good = std::fs::read(dir.0.join(FILE)).unwrap();
    let file = |bytes: &[u8]| {
        std::fs::write(dir.0.join("test"), bytes).unwrap();
        File::open(dir.0.join("test")).unwrap()
    };
    let target = FakeGpu::new(2);
    assert!(restore(&file(&good), &target).is_ok());
    let end = u64::from_le_bytes(good[8..16].try_into().unwrap()) as usize;
    // The header, the first and last row, the list of chats.
    for at in [
        0,
        7,
        9,
        17,
        30,
        DATA_AT as usize,
        end - 1,
        end,
        good.len() - 1,
    ] {
        let mut bad = good.clone();
        bad[at] ^= 1;
        assert!(restore(&file(&bad), &target).is_err(), "byte {at}");
    }
    for len in [0, 8, 56, 5000, end, good.len() - 1] {
        assert!(
            restore(&file(&good[..len]), &target).is_err(),
            "{len} bytes"
        );
    }
    let mut longer = good.clone();
    longer.push(0);
    assert!(restore(&file(&longer), &target).is_err());
}

#[test]
fn another_build_or_other_settings_start_fresh() {
    let dir = Dir::new("identity");
    save(&dir, &pool(), &FakeGpu::new(1));
    let file = dir.open().unwrap().left.take().unwrap();
    assert!(read_meta(&file, &identity()).is_ok());
    for i in 0..2 {
        let mut other = identity();
        other[i].1.push('x');
        let e = read_meta(&file, &other).err().unwrap().to_string();
        assert_eq!(e, format!("saved with another {}", other[i].0));
    }
    // What the engine really compares.
    let keeper = dir.open();
    let keeper = keeper.unwrap();
    let mut layout = FakeGpu::new(1).layout;
    let id = keeper.identity(&layout, 3).unwrap();
    assert_eq!(id, keeper.identity(&layout, 3).unwrap());
    assert_ne!(id, keeper.identity(&layout, 4).unwrap());
    layout.format = GlimmerKvFormat::Bf16;
    assert_ne!(id, keeper.identity(&layout, 3).unwrap());
}

#[test]
fn a_save_that_must_stop_early_keeps_the_newest_complete_chats() {
    let dir = Dir::new("early");
    let (p, gpu) = (pool(), FakeGpu::new(1));
    let keeper = dir.open().unwrap();
    let write = |deadline, copier| keeper.write(meta(&p), &gpu.memory(), deadline, copier);
    assert_eq!(write(Instant::now(), copier(None)).unwrap(), (0, 0));
    assert!(dir.names().is_empty(), "no file without a chat");

    let third = &chats(&p)[2];
    let row = gpu.memory().regions(third).unwrap()[0].0;
    let (n, bytes) = write(later(), copier(Some(row))).unwrap();
    assert_eq!(n, 2);
    assert_eq!(dir.names(), [FILE]);
    drop(keeper);
    let file = dir.open().unwrap().left.take().unwrap();
    assert_eq!(file.metadata().unwrap().len(), bytes);
    let (_, restored) = restore(&file, &FakeGpu::new(2)).unwrap();
    let slots = |c: &[Chat]| c.iter().map(|c| c.slot).collect::<Vec<_>>();
    assert_eq!(slots(&restored), slots(&chats(&p)[..2]));
}

#[test]
fn a_failed_save_leaves_no_file() {
    let dir = Dir::new("failed");
    let (p, gpu) = (pool(), FakeGpu::new(1));
    let keeper = dir.open().unwrap();
    let no_gpu = || Err::<FakeCopier, _>(anyhow!("no GPU"));
    assert!(keeper
        .write(meta(&p), &gpu.memory(), later(), no_gpu)
        .is_err());
    assert!(dir.names().is_empty());
}

#[test]
fn the_directory_must_be_private_and_in_memory() {
    let dir = Dir::new("private");
    let refused = |dir: &Dir| dir.open().err().expect("refused").to_string();
    drop(dir.open().unwrap());
    let mode = std::fs::metadata(&dir.0).unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o700, "created for this user only");

    for mode in [0o750, 0o701, 0o777] {
        std::fs::set_permissions(&dir.0, std::fs::Permissions::from_mode(mode)).unwrap();
        assert_eq!(refused(&dir), "the directory is open to other users");
    }
    std::fs::set_permissions(&dir.0, std::fs::Permissions::from_mode(0o700)).unwrap();

    let link = Dir::new("link");
    symlink(&dir.0, &link.0).unwrap();
    assert_eq!(refused(&link), "opening the directory");
    std::fs::remove_file(&link.0).unwrap();

    let first = dir.open().unwrap();
    assert_eq!(refused(&dir), "another engine uses the directory");
    drop(first);
    dir.open().unwrap();

    let exe = std::env::current_exe().unwrap();
    let name = format!("keep-test-{}", std::process::id());
    let disk = Dir(exe.parent().unwrap().join(name));
    assert_eq!(
        refused(&disk),
        "the directory is not in memory (tmpfs or ramfs)"
    );
    assert!(!disk.0.exists());
}

#[test]
fn leftovers_are_deleted_and_old_chats_are_not_used() {
    let dir = Dir::new("leftovers");
    let (p, gpu) = (pool(), FakeGpu::new(1));

    // Killed in the middle of a save.
    drop(dir.open().unwrap());
    std::fs::write(dir.0.join(PARTIAL), b"half a chat").unwrap();
    assert!(dir.open().unwrap().left.is_none());
    assert!(dir.names().is_empty());

    save(&dir, &p, &gpu);
    let set_age = |secs| {
        let file = File::options().write(true).open(dir.0.join(FILE)).unwrap();
        file.set_modified(std::time::SystemTime::now() - Duration::from_secs(secs))
            .unwrap();
    };
    set_age(500);
    assert!(dir.open().unwrap().left.is_some());
    save(&dir, &p, &gpu);
    set_age(700);
    assert!(dir.open().unwrap().left.is_none());
    assert!(dir.names().is_empty());

    // Somebody else's file behind a link is neither read nor deleted.
    let target = dir.0.join("target");
    std::fs::write(&target, b"x").unwrap();
    symlink(&target, dir.0.join(FILE)).unwrap();
    assert!(dir.open().unwrap().left.is_none());
    assert_eq!(dir.names(), ["target"]);
}

#[test]
fn the_byte_limit_leaves_memory_for_others() {
    let gib = 1u64 << 30;
    assert_eq!(byte_limit(20 * gib, 32 * gib), 5 * gib);
    assert_eq!(byte_limit(20 * gib, 4 * gib), 2 * gib);
    assert_eq!(byte_limit(400 * gib, u64::MAX), 8 * gib);
    assert_eq!(byte_limit(0, gib), 0);
    assert!(available_memory().unwrap() > 0);
}
