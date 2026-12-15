//! CPU sidecar, per-scheduler speculative decode policy, and the live GPU
//! Top-32 NVFP4 DSpark drafter (`Dsv41DsparkGpu`).
use super::engram::SlotEngramState;
use anyhow::{anyhow, bail, Context, Result};
use barbatos_cuda_sys::{ffi, CudaStream, DeviceBuf, PinnedBuf};
use barbatos_loader::DeepSeek41ModelGeometry;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::ffi::c_void;
use std::{
    collections::BTreeMap,
    fs::File,
    io::{self, Read, Seek, SeekFrom},
    path::Path,
};

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid DSpark32 sidecar")
}
fn require(ok: bool) -> io::Result<()> {
    if ok {
        Ok(())
    } else {
        Err(invalid())
    }
}
fn num(s: &str) -> io::Result<usize> {
    s.parse().map_err(|_| invalid())
}
fn take<'a>(buf: &mut &'a [u8], n: usize) -> io::Result<&'a [u8]> {
    let (a, b) = buf.split_at_checked(n).ok_or_else(invalid)?;
    *buf = b;
    Ok(a)
}
fn word(b: &mut &[u8]) -> io::Result<u32> {
    Ok(u32::from_le_bytes(take(b, 4)?.try_into().unwrap()))
}
fn size(b: &mut &[u8]) -> io::Result<usize> {
    u64::from_le_bytes(take(b, 8)?.try_into().unwrap())
        .try_into()
        .map_err(|_| invalid())
}
fn text(b: &[u8]) -> io::Result<&str> {
    std::str::from_utf8(b).map_err(|_| invalid())
}
fn string<'a>(b: &mut &'a [u8]) -> io::Result<&'a str> {
    let n = size(b)?;
    text(take(b, n)?)
}
#[derive(Debug)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub kind: u32,
    pub offset: usize,
    pub bytes: usize,
}
fn gguf(data: &[u8]) -> io::Result<BTreeMap<String, Tensor>> {
    let mut b = data;
    require(take(&mut b, 4)? == b"GGUF" && word(&mut b)? == 3 && size(&mut b)? == 44)?;
    for _ in 0..size(&mut b)? {
        let k = string(&mut b)?;
        let mut ty = word(&mut b)?;
        let n = if ty == 9 {
            ty = word(&mut b)?;
            size(&mut b)?
        } else {
            1
        };
        match ty {
            8 => {
                for _ in 0..n {
                    let s = string(&mut b)?;
                    require(k != "general.architecture" || s == "dflash")?;
                }
            }
            7 => {
                take(&mut b, n)?;
            }
            4..=6 => {
                take(&mut b, n.checked_mul(4).ok_or_else(invalid)?)?;
            }
            _ => return Err(invalid()),
        }
    }
    let mut map = BTreeMap::new();
    let mut end = 0usize;
    for _ in 0..44 {
        let name = string(&mut b)?;
        let rank = word(&mut b)?;
        require((1..=4).contains(&rank))?;
        let shape = (0..rank)
            .map(|_| size(&mut b))
            .collect::<io::Result<Vec<_>>>()?;
        let kind = word(&mut b)?;
        let offset = size(&mut b)?;
        let bf = matches!(name, "markov_w1.weight" | "markov_w2.weight");
        require(kind == if bf { 30 } else { 0 } && offset == end.next_multiple_of(32))?;
        let bytes = shape
            .iter()
            .try_fold(if bf { 2usize } else { 4 }, |n, &v| n.checked_mul(v))
            .ok_or_else(invalid)?;
        end = offset.checked_add(bytes).ok_or_else(invalid)?;
        require(bytes > 0 && end <= data.len())?;
        require(
            map.insert(
                name.to_owned(),
                Tensor {
                    shape,
                    kind,
                    offset,
                    bytes,
                },
            )
            .is_none(),
        )?;
    }
    let base = (data.len() - b.len()).next_multiple_of(32);
    require(base + end == data.len() && map.values().filter(|t| t.kind == 30).count() == 2)?;
    for t in map.values_mut() {
        t.offset += base;
    }
    Ok(map)
}

const BLOB: usize = 19_906_576;
pub struct Dsv41DsparkSidecar {
    file: File,
    sections: BTreeMap<String, (usize, usize)>,
    pub meta: Value,
    pub tensors: BTreeMap<String, Tensor>,
    pub dense: BTreeMap<String, Tensor>,
    pub kept_experts: [[u8; 32]; 3],
    pub stage_offsets: [usize; 3],
}
impl Dsv41DsparkSidecar {
    /// Verify all payloads once, keeping only indexes and an open file handle.
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let mut file = File::open(path)?;
        let len = file.metadata()?.len();
        let mut header = [0; 832];
        file.read_exact(&mut header)?;
        let mut b = &header[..];
        require(
            take(&mut b, 8)? == b"BASALTMF"
                && word(&mut b)? == 2
                && word(&mut b)? == 6
                && size(&mut b)? as u64 == len,
        )?;
        take(&mut b, 40)?;
        let mut sections = BTreeMap::new();
        let mut hashes = BTreeMap::new();
        let mut buf = vec![0; 1 << 20];
        let mut end = 65536;
        for _ in 0..6 {
            let name = text(take(&mut b, 64)?)?.trim_end_matches('\0');
            let off = size(&mut b)?;
            let n = size(&mut b)?;
            let hash = take(&mut b, 32)?;
            take(&mut b, 16)?;
            require(
                off >= end
                    && off % (2 << 20) == 0
                    && n > 0
                    && match name {
                        "dspark/dense" => n == 599949312,
                        "dspark/experts" => n == 96 * BLOB,
                        "dspark/gguf" => n == 157515328,
                        "dspark/dense.layout" | "dspark/experts.layout" | "meta" => n <= 1 << 20,
                        _ => false,
                    },
            )?;
            end = off.checked_add(n).ok_or_else(invalid)?;
            require(end as u64 <= len && sections.insert(name.to_owned(), (off, n)).is_none())?;
            file.seek(SeekFrom::Start(off as u64))?;
            let mut h = Sha256::new();
            let mut left = n;
            while left > 0 {
                let chunk = left.min(buf.len());
                file.read_exact(&mut buf[..chunk])?;
                h.update(&buf[..chunk]);
                left -= chunk;
            }
            let actual = h.finalize();
            require(&actual[..] == hash)?;
            hashes.insert(name, format!("{actual:x}"));
        }
        require(end as u64 == len)?;
        let mut s = Self {
            file,
            sections,
            meta: Value::Null,
            tensors: BTreeMap::new(),
            dense: BTreeMap::new(),
            kept_experts: [[0; 32]; 3],
            stage_offsets: [0; 3],
        };
        s.meta = serde_json::from_slice(&s.section("meta")?)?;
        require(s.meta["format"] == "basalt" && s.meta["arch"] == "dspark32_sidecar")?;
        for (k, v) in hashes {
            require(k == "meta" || s.meta["sha256"][k] == v)?;
        }
        s.tensors = gguf(&s.section("dspark/gguf")?)?;
        let mut pos = 0usize;
        for (i, line) in text(&s.section("dspark/dense.layout")?)?
            .lines()
            .skip(1)
            .enumerate()
        {
            let f: Vec<_> = line.split_whitespace().collect();
            require(f.len() == 5)?;
            let (rows, cols, offset, bytes) = (num(f[1])?, num(f[2])?, num(f[3])?, num(f[4])?);
            require(
                rows > 0
                    && cols > 0
                    && cols % 32 == 0
                    && rows.checked_mul(cols / 32).and_then(|x| x.checked_mul(34)) == Some(bytes)
                    && offset == pos.next_multiple_of(256)
                    && s.meta["dense"]["tensors"][i]["name"] == f[0],
            )?;
            pos = offset.checked_add(bytes).ok_or_else(invalid)?;
            require(
                pos <= 599949312
                    && s.dense
                        .insert(
                            f[0].into(),
                            Tensor {
                                shape: vec![cols, rows],
                                kind: 8,
                                offset,
                                bytes,
                            },
                        )
                        .is_none(),
            )?;
        }
        require(pos == 599949312 && s.dense.len() == 25)?;
        let layout = s.section("dspark/experts.layout")?;
        let mut lines = text(&layout)?.lines().skip(1);
        for stage in 0..3 {
            let offset = stage * 32 * BLOB;
            require(lines.next() == Some(format!("{stage} 40 40 40 {offset} {BLOB}").as_str()))?;
            s.stage_offsets[stage] = offset;
            let ids = &s.meta["kept_experts"][stage];
            require(
                ids == &s.meta["experts"]["kept_experts"][stage]
                    && ids.as_array().is_some_and(|v| v.len() == 32),
            )?;
            for j in 0..32 {
                let id = ids[j].as_u64().ok_or_else(invalid)?;
                require(id < 128 && (j == 0 || id > s.kept_experts[stage][j - 1] as u64))?;
                s.kept_experts[stage][j] = id as u8;
            }
        }
        require(lines.next().is_none())?;
        Ok(s)
    }
    pub fn section(&self, key: &str) -> io::Result<Vec<u8>> {
        let &(_, n) = self.sections.get(key).ok_or_else(invalid)?;
        let mut data = vec![0; n];
        self.read_into(key, 0, &mut data)?;
        Ok(data)
    }
    pub fn read_into(&self, key: &str, offset: usize, out: &mut [u8]) -> io::Result<()> {
        use std::os::unix::fs::FileExt;
        let &(base, n) = self.sections.get(key).ok_or_else(invalid)?;
        require(offset <= n && out.len() <= n - offset)?;
        self.file.read_exact_at(out, (base + offset) as u64)
    }
}

pub const DSPARK_WARMUP_ROUNDS: u64 = 16;
pub const DSPARK_AUTO_OFF_SESSIONS: usize = 4;
/// Opt-in Rung-9 DSpark acceptance fixes (default OFF keeps base behavior).
pub const DSPARK_V2_ENV: &str = "BARBATOS_DSV41_DSPARK_V2";
/// Parse `BARBATOS_DSV41_DSPARK_V2` (unset/off/0 -> false).
pub fn dspark_v2_enabled() -> bool {
    match std::env::var(DSPARK_V2_ENV) {
        Err(_) => false,
        Ok(v) => {
            let t = v.trim();
            !(t.is_empty()
                || t == "0"
                || t.eq_ignore_ascii_case("false")
                || t.eq_ignore_ascii_case("off")
                || t.eq_ignore_ascii_case("no"))
        }
    }
}
#[derive(Default, Debug, Clone)]
pub struct Dsv41DsparkGate {
    pub auto_off: bool,
    pub auto_off_steps: u64,
    pub measured_rounds: u64,
    pub rolling_accept0: f64,
    pub committed_per_round: f64,
    pub draft_rounds: u64,
    pub drafted_tokens: u64,
    pub accepted_tokens: u64,
    pub mean_accept: f64,
    /// Per-position acceptance tallies for draft positions `0..4`.
    pub pos_accept: [u64; 5],
    pub pos_attempt: [u64; 5],
    /// Rounds observed at each draft cap `k = 1..=5` (index `k - 1`).
    pub rounds_by_k: [u64; 5],
    pub last_k: usize,
    pub last_batch: usize,
    pub guard: bool,
    pub off: bool,
    window: Option<usize>,
    pending: Option<(usize, usize)>,
    /// Rolling rings of the most recent round (committed, accepted) values.
    pub recent_committed_64: std::collections::VecDeque<f64>,
    pub recent_accept_64: std::collections::VecDeque<f64>,
    pub recent_committed_256: std::collections::VecDeque<f64>,
    pub recent_accept_256: std::collections::VecDeque<f64>,
}
impl Dsv41DsparkGate {
    pub fn new() -> Self {
        Self {
            window: std::env::var("BARBATOS_DSV41_DSPARK_SPEC")
                .ok()
                .and_then(|s| s.parse().ok())
                .filter(|x| (1..=6).contains(x)),
            ..Self::default()
        }
    }
    pub fn reset(&mut self) {
        self.measured_rounds = 0;
        self.rolling_accept0 = 0.;
        self.committed_per_round = 0.;
        self.guard = false;
        self.pending = None;
        self.last_k = 0;
        self.last_batch = 0;
    }
    /// Zero all phase counters (lifetime totals, per-position, per-k, rings)
    /// and reset the adaptive gate state. Used by bench harnesses between
    /// concurrency phases via `POST /v1/dspark/reset`.
    pub fn reset_phase(&mut self) {
        self.reset();
        self.auto_off_steps = 0;
        self.draft_rounds = 0;
        self.drafted_tokens = 0;
        self.accepted_tokens = 0;
        self.mean_accept = 0.;
        self.pos_accept = [0; 5];
        self.pos_attempt = [0; 5];
        self.rounds_by_k = [0; 5];
        self.recent_committed_64.clear();
        self.recent_accept_64.clear();
        self.recent_committed_256.clear();
        self.recent_accept_256.clear();
    }
    /// Lifetime accepted prefix tokens per draft round (excluding the anchor).
    pub fn mean_accepted_prefix(&self) -> f64 {
        if self.draft_rounds == 0 {
            0.
        } else {
            self.accepted_tokens as f64 / self.draft_rounds as f64
        }
    }
    /// Lifetime committed tokens per draft round (anchor + accepted prefix).
    pub fn mean_committed_tokens(&self) -> f64 {
        if self.draft_rounds == 0 {
            0.
        } else {
            1. + self.accepted_tokens as f64 / self.draft_rounds as f64
        }
    }
    /// Lifetime accepted prefix tokens per verify window (alias of
    /// `mean_accepted_prefix`, directly comparable to Basalt tokens/window).
    pub fn mean_accept_per_window(&self) -> f64 {
        self.mean_accepted_prefix()
    }
    pub fn set_off(&mut self, off: bool) {
        if self.off != off {
            self.reset();
            self.off = off;
        }
    }
    /// Call once per step. Each cap includes remaining context and output limits.
    pub fn n_drafts(&mut self, caps: &[usize], resident: bool, decode_only: bool) -> usize {
        let v2 = dspark_v2_enabled();
        let env_drafts = std::env::var("BARBATOS_DSV41_DSPARK_DRAFTS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&v| if v2 { (1..=5).contains(&v) } else { (1..=4).contains(&v) });
        let unsafe_override = if v2 {
            std::env::var("BARBATOS_DSV41_DSPARK_UNSAFE")
                .ok()
                .map(|v| {
                    let t = v.trim();
                    !(t.is_empty()
                        || t == "0"
                        || t.eq_ignore_ascii_case("false")
                        || t.eq_ignore_ascii_case("off")
                        || t.eq_ignore_ascii_case("no"))
                })
                .unwrap_or(false)
        } else {
            false
        };
        self.n_drafts_resolved(caps, resident, decode_only, v2, env_drafts, unsafe_override)
    }

    /// Pure policy kernel used by `n_drafts` and unit tests (no env reads).
    pub fn n_drafts_resolved(
        &mut self,
        caps: &[usize],
        resident: bool,
        decode_only: bool,
        v2: bool,
        env_drafts: Option<usize>,
        unsafe_override: bool,
    ) -> usize {
        self.pending = None;
        let b = caps.len();
        if b >= DSPARK_AUTO_OFF_SESSIONS {
            self.reset();
            self.auto_off = true;
            self.auto_off_steps += 1;
            return 0;
        }
        if self.auto_off {
            self.reset();
            self.auto_off = false;
        }
        if self.off || !resident || !decode_only || b == 0 || caps.contains(&0) {
            return 0;
        }
        let warm = self.measured_rounds < DSPARK_WARMUP_ROUNDS;
        let a = self.rolling_accept0;
        let limit = self.window.map(|w| w - 1).unwrap_or(5);
        let env_drafts = env_drafts.filter(|&v| if v2 { (1..=5).contains(&v) } else { (1..=4).contains(&v) });
        let k_auto = match b {
            3 => usize::from(!warm && !self.guard && a >= 0.70),
            2 if self.guard => 0,
            _ if warm || self.guard => 1,
            2 => {
                if a >= 0.90 && self.committed_per_round >= 2.5 {
                    3
                } else {
                    2
                }
            }
            _ => {
                if let Some(_) = self.window {
                    limit
                } else if a >= 0.95 && self.committed_per_round >= 2.9 {
                    5
                } else if a >= 0.90 && self.committed_per_round >= 2.7 {
                    4
                } else if a >= 0.80 && self.committed_per_round >= 2.5 {
                    3
                } else {
                    2
                }
            }
        };
        let k = if let Some(forced) = env_drafts {
            if v2 {
                // V2: the override is a debug cap, not a bypass of warmup,
                // guard, B=2/B=3 safety or the adaptive selection. Raw override
                // (including k=5 during warmup) needs explicit UNSAFE=1.
                if unsafe_override {
                    forced
                } else {
                    forced.min(k_auto.max(1))
                }
            } else {
                forced
            }
        } else {
            k_auto
        }
        .min(limit)
        .min(8 / b - 1)
        .min(*caps.iter().min().unwrap());
        if k > 0 {
            self.pending = Some((b, k));
        }
        k
    }
    /// One accepted prefix length per drafted lane, excluding the bonus.
    pub fn record(&mut self, accepted: &[usize]) -> Result<(), String> {
        let (b, k) = self.pending.ok_or("no draft round")?;
        if accepted.len() != b || accepted.iter().any(|&n| n > k) {
            return Err("invalid accepted counts".into());
        }
        self.pending = None;
        let sum = accepted.iter().sum::<usize>();
        self.draft_rounds += 1;
        self.measured_rounds += 1;
        self.drafted_tokens += (b * k) as u64;
        self.accepted_tokens += sum as u64;
        self.mean_accept = self.accepted_tokens as f64 / self.drafted_tokens as f64;
        self.last_k = k;
        self.last_batch = b;
        if k >= 1 && k <= 5 {
            self.rounds_by_k[k - 1] += 1;
        }
        for (i, slot) in self.pos_attempt.iter_mut().enumerate() {
            if i < k {
                *slot += b as u64;
            }
        }
        for &n in accepted {
            for i in 0..n.min(5) {
                self.pos_accept[i] += 1;
            }
        }
        let committed = 1. + sum as f64 / b as f64;
        let accept = sum as f64 / b as f64;
        let push_ring = |c: &mut std::collections::VecDeque<f64>, a: &mut std::collections::VecDeque<f64>, cap: usize| {
            if c.len() == cap {
                c.pop_front();
                a.pop_front();
            }
            c.push_back(committed);
            a.push_back(accept);
        };
        push_ring(&mut self.recent_committed_64, &mut self.recent_accept_64, 64);
        push_ring(&mut self.recent_committed_256, &mut self.recent_accept_256, 256);
        let ema = |old: f64, x: f64| {
            if self.measured_rounds == 1 {
                x
            } else {
                0.9 * old + 0.1 * x
            }
        };
        self.rolling_accept0 = ema(
            self.rolling_accept0,
            accepted.iter().filter(|&&n| n > 0).count() as f64 / b as f64,
        );
        self.committed_per_round = ema(self.committed_per_round, committed);
        if self.measured_rounds >= 64 && self.measured_rounds % 32 == 0 {
            self.guard = self.rolling_accept0 < 0.55 || self.committed_per_round < 1.25;
        }
        Ok(())
    }
}

/// Snapshot before consuming the anchor. Run a single causal forward on rows().
pub struct Dsv41SpecVerifyPlan {
    before: SlotEngramState,
    rows: Vec<i32>,
}
#[derive(Debug)]
pub struct VerifyCommit {
    pub emitted: Vec<i32>,
    pub accepted: usize,
    pub rewind_pos: usize,
    pub replay: Vec<i32>,
    pub pending: Option<i32>,
}
impl Dsv41SpecVerifyPlan {
    pub fn new(state: &SlotEngramState, anchor: i32, drafts: &[i32]) -> Result<Self, String> {
        if drafts.len() > 5 || state.next_pos.checked_add(drafts.len() + 1).is_none() {
            return Err("invalid verify window".into());
        }
        let mut rows = vec![anchor];
        rows.extend_from_slice(drafts);
        Ok(Self {
            before: state.clone(),
            rows,
        })
    }
    pub fn rows(&self) -> &[i32] {
        &self.rows
    }
    pub fn cancel(self, state: &mut SlotEngramState) -> usize {
        *state = self.before;
        state.next_pos
    }
    /// Sample target logits lazily, so rejected suffixes never advance target RNG.
    /// On a short commit restore the caller's KV/state journal and replay `replay`
    /// without emission. The final output remains the next unconsumed anchor.
    pub fn finish(
        self,
        state: &mut SlotEngramState,
        budget: usize,
        eos: Option<i32>,
        mut target: impl FnMut(usize) -> i32,
    ) -> Result<VerifyCommit, String> {
        let mut emitted = Vec::new();
        let mut accepted = 0;
        for i in 0..budget.min(self.rows.len()) {
            let token = target(i);
            emitted.push(token);
            if self.rows.get(i + 1) != Some(&token) {
                break;
            }
            accepted += 1;
            if Some(token) == eos {
                break;
            }
        }
        let keep = emitted.len();
        let replay = if keep < self.rows.len() {
            self.rows[..keep].to_vec()
        } else {
            vec![]
        };
        let mut retained = self.before;
        retained.commit(&self.rows[..keep])?;
        *state = retained;
        Ok(VerifyCommit {
            accepted,
            rewind_pos: state.next_pos,
            pending: emitted.last().copied(),
            emitted,
            replay,
        })
    }
}

// ===========================================================================
// Live GPU Top-32 NVFP4 DSpark drafter
// ===========================================================================

pub const DSPARK_N_EMBD: usize = 5120;
pub const DSPARK_N_FF: usize = 2304;
pub const DSPARK_LATENT: usize = 512;
pub const DSPARK_ROPE_DIM: usize = 64;
pub const DSPARK_HEADS: usize = 64;
pub const DSPARK_WINDOW_SLOTS: usize = 136;
pub const DSPARK_WINDOW: i64 = 128;
pub const DSPARK_BLOCK: usize = 5;
pub const DSPARK_TOP_K: usize = 3;
pub const DSPARK_KEPT: usize = 32;
pub const DSPARK_STAGES: usize = 3;
pub const DSPARK_FEATURE_DIM: usize = DSPARK_N_EMBD * DSPARK_STAGES;
pub const DSPARK_MASK_TOKEN_ID: i32 = 128_799;
/// Per-slot draft windows allocated on the GPU (B <= 3 drafting, plus slack).
pub const DSPARK_MAX_SLOTS: usize = 4;
/// DSpark hidden-state tap buffer stride per row: three target layers.
pub const DSPARK_TAP_STRIDE: usize = DSPARK_STAGES;
/// Row-major f32 offset into the `[rows][3][n_embd]` DSpark tap buffer.
#[inline]
pub fn dspark_tap_offset_floats(row: usize, slot: usize, n_embd: usize) -> usize {
    (row * DSPARK_TAP_STRIDE + slot) * n_embd
}
/// Resident DRAM/VRAM budget reserved for `IQ1_M + DSpark-32` fit planning.
pub const DSPARK_RESERVE_BYTES: u64 = 2_791_317_504; // 2.60 GiB
const DSPARK_ROPE_STEPS: usize = DSPARK_ROPE_DIM / 2;

const ROLE_BYTES: usize = 6_635_520;
const BLOB_BYTES: usize = 19_906_576;
const TAIL_OFFSET: usize = 19_906_560;

/// Default sidecar path used when `BARBATOS_DSV41_DSPARK` is a boolean-ish value.
pub const DSPARK_DEFAULT_SIDECAR_PATH: &str = "/data/packs/dspark32-nvfp4.basalt";

/// Parse `BARBATOS_DSV41_DSPARK`: unset / off / 0 / false -> `None`;
/// on / 1 / true / yes / auto -> the default sidecar path; any other value is
/// treated as an explicit sidecar path.
pub fn dspark_env_path() -> Option<std::path::PathBuf> {
    let v = std::env::var("BARBATOS_DSV41_DSPARK").ok()?;
    let t = v.trim();
    if t.is_empty() {
        return None;
    }
    match t.to_ascii_lowercase().as_str() {
        "0" | "false" | "off" | "no" | "none" => None,
        "1" | "true" | "on" | "yes" | "auto" => Some(std::path::PathBuf::from(DSPARK_DEFAULT_SIDECAR_PATH)),
        _ => Some(std::path::PathBuf::from(t)),
    }
}

fn dspark_q8_48(rows: usize, dim: usize) -> usize {
    rows * (dim / 32) * 48
}
fn dspark_q8_36(rows: usize, dim: usize) -> usize {
    rows * (dim / 32) * 36
}

fn upload_bytes(raw: &[u8], stream: &CudaStream) -> Result<DeviceBuf> {
    let mut buf = DeviceBuf::alloc(raw.len())?;
    buf.copy_from_host_async(raw, stream)?;
    stream.sync()?;
    Ok(buf)
}

fn upload_f32_slice(vals: &[f32], stream: &CudaStream) -> Result<DeviceBuf> {
    let raw = unsafe {
        std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4)
    };
    upload_bytes(raw, stream)
}

fn upload_dense(side: &Dsv41DsparkSidecar, name: &str, stream: &CudaStream) -> Result<DeviceBuf> {
    let t = side
        .dense
        .get(name)
        .ok_or_else(|| anyhow!("DSpark sidecar: missing dense tensor '{name}'"))?;
    let mut raw = vec![0u8; t.bytes];
    side.read_into("dspark/dense", t.offset, &mut raw)
        .with_context(|| format!("reading dense '{name}'"))?;
    upload_bytes(&raw, stream)
}

fn upload_f32_tensor(
    side: &Dsv41DsparkSidecar,
    name: &str,
    elems: usize,
    stream: &CudaStream,
) -> Result<DeviceBuf> {
    let t = side
        .tensors
        .get(name)
        .ok_or_else(|| anyhow!("DSpark sidecar: missing tensor '{name}'"))?;
    if t.kind != 0 || t.bytes != elems * 4 {
        bail!(
            "DSpark sidecar: tensor '{name}' kind {} bytes {} != F32 {}x4",
            t.kind,
            t.bytes,
            elems
        );
    }
    let mut raw = vec![0u8; t.bytes];
    side.read_into("dspark/gguf", t.offset, &mut raw)
        .with_context(|| format!("reading F32 '{name}'"))?;
    upload_bytes(&raw, stream)
}

fn upload_bf16_tensor(
    side: &Dsv41DsparkSidecar,
    name: &str,
    elems: usize,
    stream: &CudaStream,
) -> Result<DeviceBuf> {
    let t = side
        .tensors
        .get(name)
        .ok_or_else(|| anyhow!("DSpark sidecar: missing tensor '{name}'"))?;
    if t.kind != 30 || t.bytes != elems * 2 {
        bail!(
            "DSpark sidecar: tensor '{name}' kind {} bytes {} != BF16 {}x2",
            t.kind,
            t.bytes,
            elems
        );
    }
    let mut raw = vec![0u8; t.bytes];
    side.read_into("dspark/gguf", t.offset, &mut raw)
        .with_context(|| format!("reading BF16 '{name}'"))?;
    upload_bytes(&raw, stream)
}

fn upload_router_rows(
    side: &Dsv41DsparkSidecar,
    name: &str,
    kept: &[u8; 32],
    stream: &CudaStream,
) -> Result<DeviceBuf> {
    let t = side
        .tensors
        .get(name)
        .ok_or_else(|| anyhow!("DSpark sidecar: missing tensor '{name}'"))?;
    if t.kind != 0 || t.bytes != 128 * DSPARK_N_EMBD * 4 {
        bail!("DSpark sidecar: router '{name}' is not F32 [128][5120]");
    }
    let mut raw = vec![0u8; t.bytes];
    side.read_into("dspark/gguf", t.offset, &mut raw)?;
    let row = DSPARK_N_EMBD * 4;
    let mut out = vec![0u8; 32 * row];
    for (i, &id) in kept.iter().enumerate() {
        let s = id as usize * row;
        out[i * row..(i + 1) * row].copy_from_slice(&raw[s..s + row]);
    }
    upload_bytes(&out, stream)
}

fn upload_router_bias(
    side: &Dsv41DsparkSidecar,
    name: &str,
    kept: &[u8; 32],
    stream: &CudaStream,
) -> Result<DeviceBuf> {
    let t = side
        .tensors
        .get(name)
        .ok_or_else(|| anyhow!("DSpark sidecar: missing tensor '{name}'"))?;
    if t.kind != 0 || t.bytes != 128 * 4 {
        bail!("DSpark sidecar: router bias '{name}' is not F32 [128]");
    }
    let mut raw = vec![0u8; t.bytes];
    side.read_into("dspark/gguf", t.offset, &mut raw)?;
    let mut out = Vec::with_capacity(32 * 4);
    for &id in kept {
        let s = id as usize * 4;
        out.extend_from_slice(&raw[s..s + 4]);
    }
    upload_bytes(&out, stream)
}

struct DSparkStage {
    wq_a: DeviceBuf,
    wq_b: DeviceBuf,
    wkv: DeviceBuf,
    wo_a: DeviceBuf,
    wo_b: DeviceBuf,
    sh_gate: DeviceBuf,
    sh_up: DeviceBuf,
    sh_down: DeviceBuf,
    gate_exps: DeviceBuf,
    up_exps: DeviceBuf,
    down_exps: DeviceBuf,
    gate_gs: DeviceBuf,
    up_gs: DeviceBuf,
    down_gs: DeviceBuf,
    q_norm: DeviceBuf,
    kv_norm: DeviceBuf,
    sinks: DeviceBuf,
    attn_norm: DeviceBuf,
    ffn_norm: DeviceBuf,
    hc_attn_fn: DeviceBuf,
    hc_attn_scale: DeviceBuf,
    hc_attn_base: DeviceBuf,
    hc_ffn_fn: DeviceBuf,
    hc_ffn_scale: DeviceBuf,
    hc_ffn_base: DeviceBuf,
    router: DeviceBuf,
    router_bias: DeviceBuf,
}

struct DSparkScratch {
    emb5: DeviceBuf,
    x: DeviceBuf,
    x2: DeviceBuf,
    cur: DeviceBuf,
    normed: DeviceBuf,
    attn_o: DeviceBuf,
    ffn_sum: DeviceBuf,
    sh_out: DeviceBuf,
    hcout: DeviceBuf,
    coef_a: DeviceBuf,
    coef_f0: DeviceBuf,
    coef_f1: DeviceBuf,
    hc_ws: DeviceBuf,
    unit_pre: DeviceBuf,
    rlogits: DeviceBuf,
    route_ids: DeviceBuf,
    route_w: DeviceBuf,
    kvraw: DeviceBuf,
    blockkv: DeviceBuf,
    qr: DeviceBuf,
    qr_norm: DeviceBuf,
    q: DeviceBuf,
    attn: DeviceBuf,
    oa: DeviceBuf,
    sh_g: DeviceBuf,
    sh_u: DeviceBuf,
    sh_h: DeviceBuf,
    moe_h: DeviceBuf,
    moe_d: DeviceBuf,
    logits: DeviceBuf,
    mainx: DeviceBuf,
    mainxn: DeviceBuf,
    q8_ff: DeviceBuf,
    q8_h: DeviceBuf,
    q8_normed: DeviceBuf,
    q8_qr: DeviceBuf,
    q8_attn: DeviceBuf,
    q8_oa: DeviceBuf,
    q8_sh_h: DeviceBuf,
    q8_head: DeviceBuf,
    q8_routed_36: DeviceBuf,
    q8_moeh_36: DeviceBuf,
    meta_dev: DeviceBuf,
    meta_pinned: PinnedBuf,
    tokens_dev: DeviceBuf,
    tokens_pinned: PinnedBuf,
    out_tokens_dev: DeviceBuf,
    out_tokens_pinned: PinnedBuf,
    out_conf_dev: DeviceBuf,
    pos_dev: DeviceBuf,
    pos_pinned: PinnedBuf,
}

impl DSparkScratch {
    fn new(n_vocab: usize, stream: &CudaStream) -> Result<Self> {
        let hc_ws_floats =
            unsafe { ffi::dsv41_ops_hc_mixes_workspace_floats(DSPARK_BLOCK as i32) } as usize;
        let mut unit = vec![0f32; DSPARK_BLOCK * 24];
        for r in 0..DSPARK_BLOCK {
            for s in 0..4 {
                unit[r * 24 + s] = 0.25;
            }
        }
        let unit_pre = upload_f32_slice(&unit, stream)?;
        Ok(Self {
            emb5: DeviceBuf::alloc(DSPARK_BLOCK * DSPARK_N_EMBD * 4)?,
            x: DeviceBuf::alloc(DSPARK_BLOCK * 4 * DSPARK_N_EMBD * 4)?,
            x2: DeviceBuf::alloc(DSPARK_BLOCK * 4 * DSPARK_N_EMBD * 4)?,
            cur: DeviceBuf::alloc(DSPARK_BLOCK * DSPARK_N_EMBD * 4)?,
            normed: DeviceBuf::alloc(DSPARK_BLOCK * DSPARK_N_EMBD * 4)?,
            attn_o: DeviceBuf::alloc(DSPARK_BLOCK * DSPARK_N_EMBD * 4)?,
            ffn_sum: DeviceBuf::alloc(DSPARK_BLOCK * DSPARK_N_EMBD * 4)?,
            sh_out: DeviceBuf::alloc(DSPARK_BLOCK * DSPARK_N_EMBD * 4)?,
            hcout: DeviceBuf::alloc(DSPARK_BLOCK * DSPARK_N_EMBD * 4)?,
            coef_a: DeviceBuf::alloc(DSPARK_BLOCK * 24 * 4)?,
            coef_f0: DeviceBuf::alloc(DSPARK_BLOCK * 24 * 4)?,
            coef_f1: DeviceBuf::alloc(DSPARK_BLOCK * 24 * 4)?,
            hc_ws: DeviceBuf::alloc(hc_ws_floats * 4)?,
            unit_pre,
            rlogits: DeviceBuf::alloc(DSPARK_BLOCK * 32 * 4)?,
            route_ids: DeviceBuf::alloc(DSPARK_BLOCK * DSPARK_TOP_K * 4)?,
            route_w: DeviceBuf::alloc(DSPARK_BLOCK * DSPARK_TOP_K * 4)?,
            kvraw: DeviceBuf::alloc(8 * DSPARK_LATENT * 4)?,
            blockkv: DeviceBuf::alloc(DSPARK_BLOCK * DSPARK_LATENT * 4)?,
            qr: DeviceBuf::alloc(DSPARK_BLOCK * 1280 * 4)?,
            qr_norm: DeviceBuf::alloc(DSPARK_BLOCK * 1280 * 4)?,
            q: DeviceBuf::alloc(DSPARK_BLOCK * DSPARK_HEADS * DSPARK_LATENT * 4)?,
            attn: DeviceBuf::alloc(DSPARK_BLOCK * DSPARK_HEADS * DSPARK_LATENT * 4)?,
            oa: DeviceBuf::alloc(DSPARK_BLOCK * 8192 * 4)?,
            sh_g: DeviceBuf::alloc(DSPARK_BLOCK * DSPARK_N_FF * 4)?,
            sh_u: DeviceBuf::alloc(DSPARK_BLOCK * DSPARK_N_FF * 4)?,
            sh_h: DeviceBuf::alloc(DSPARK_BLOCK * DSPARK_N_FF * 4)?,
            moe_h: DeviceBuf::alloc(DSPARK_BLOCK * DSPARK_TOP_K * DSPARK_N_FF * 4)?,
            moe_d: DeviceBuf::alloc(DSPARK_BLOCK * DSPARK_TOP_K * DSPARK_N_EMBD * 4)?,
            logits: DeviceBuf::alloc(DSPARK_BLOCK * n_vocab * 4)?,
            mainx: DeviceBuf::alloc(8 * DSPARK_N_EMBD * 4)?,
            mainxn: DeviceBuf::alloc(8 * DSPARK_N_EMBD * 4)?,
            q8_ff: DeviceBuf::alloc(dspark_q8_48(8, DSPARK_FEATURE_DIM))?,
            q8_h: DeviceBuf::alloc(dspark_q8_48(8, DSPARK_N_EMBD))?,
            q8_normed: DeviceBuf::alloc(dspark_q8_48(DSPARK_BLOCK, DSPARK_N_EMBD))?,
            q8_qr: DeviceBuf::alloc(dspark_q8_48(DSPARK_BLOCK, 1280))?,
            q8_attn: DeviceBuf::alloc(dspark_q8_48(DSPARK_BLOCK, 8192))?,
            q8_oa: DeviceBuf::alloc(dspark_q8_48(DSPARK_BLOCK, 8192))?,
            q8_sh_h: DeviceBuf::alloc(dspark_q8_48(DSPARK_BLOCK, DSPARK_N_FF))?,
            q8_head: DeviceBuf::alloc(dspark_q8_48(DSPARK_BLOCK, DSPARK_N_EMBD))?,
            q8_routed_36: DeviceBuf::alloc(dspark_q8_36(DSPARK_BLOCK, DSPARK_N_EMBD))?,
            q8_moeh_36: DeviceBuf::alloc(dspark_q8_36(DSPARK_BLOCK * DSPARK_TOP_K, DSPARK_N_FF))?,
            meta_dev: DeviceBuf::alloc(64 * 4)?,
            meta_pinned: PinnedBuf::alloc(64 * 4)?,
            tokens_dev: DeviceBuf::alloc(DSPARK_BLOCK * 4)?,
            tokens_pinned: PinnedBuf::alloc(DSPARK_BLOCK * 4)?,
            out_tokens_dev: DeviceBuf::alloc(DSPARK_BLOCK * 4)?,
            out_tokens_pinned: PinnedBuf::alloc(DSPARK_BLOCK * 4)?,
            out_conf_dev: DeviceBuf::alloc(DSPARK_BLOCK * 4)?,
            pos_dev: DeviceBuf::alloc(8 * 4)?,
            pos_pinned: PinnedBuf::alloc(8 * 4)?,
        })
    }
}

/// Live GPU-resident Top-32 NVFP4 DSpark drafter.
pub struct Dsv41DsparkGpu {
    pub n_vocab: usize,
    pub mask_token_id: i32,
    main_output_head: u64,
    main_token_embd: u64,
    fc: DeviceBuf,
    enc_norm: DeviceBuf,
    out_norm: DeviceBuf,
    conf_w: DeviceBuf,
    markov_w1: DeviceBuf,
    markov_w2: DeviceBuf,
    rope_freq: DeviceBuf,
    stages: Vec<DSparkStage>,
    rings: DeviceBuf,
    scratch: DSparkScratch,
    ring_pos: Vec<Vec<i64>>,
    slot_window: Vec<Option<usize>>,
}

impl Dsv41DsparkGpu {
    /// Upload the `~2.50 GiB` top-32 NVFP4 DSpark sidecar onto the GPU.
    pub fn load(
        sidecar_path: impl AsRef<Path>,
        main_output_head_ptr: *const c_void,
        main_token_embd_ptr: *const c_void,
        main_geom: &DeepSeek41ModelGeometry,
        stream: &CudaStream,
    ) -> Result<Self> {
        let side = Dsv41DsparkSidecar::open(sidecar_path.as_ref())
            .with_context(|| format!("opening DSpark sidecar {}", sidecar_path.as_ref().display()))?;
        if main_geom.n_embd != DSPARK_N_EMBD {
            bail!("DSpark: main model n_embd {} != 5120", main_geom.n_embd);
        }
        let n_vocab = main_geom.n_vocab;

        // ---- 25 Q8_0 SoA dense linears ----
        let fc = upload_dense(&side, "fc.weight", stream)?;

        // ---- 3 stages ----
        let mut stages = Vec::with_capacity(DSPARK_STAGES);
        for l in 0..DSPARK_STAGES {
            let b = format!("blk.{l}.");
            let kept = &side.kept_experts[l];
            let stage_off = side.stage_offsets[l];
            let slab = DSPARK_KEPT * ROLE_BYTES;
            let mut gate_exps = DeviceBuf::alloc(slab)?;
            let mut up_exps = DeviceBuf::alloc(slab)?;
            let mut down_exps = DeviceBuf::alloc(slab)?;
            let mut blob = vec![0u8; BLOB_BYTES];
            let mut gs_g = [0f32; DSPARK_KEPT];
            let mut gs_u = [0f32; DSPARK_KEPT];
            let mut gs_d = [0f32; DSPARK_KEPT];
            for i in 0..DSPARK_KEPT {
                side.read_into("dspark/experts", stage_off + i * BLOB_BYTES, &mut blob)
                    .with_context(|| format!("reading DSpark expert blob stage {l} i {i}"))?;
                let dst = i * ROLE_BYTES;
                gate_exps.copy_range_h2d_async(dst, &blob[0..ROLE_BYTES], stream)?;
                up_exps.copy_range_h2d_async(dst, &blob[ROLE_BYTES..2 * ROLE_BYTES], stream)?;
                down_exps.copy_range_h2d_async(
                    dst,
                    &blob[2 * ROLE_BYTES..3 * ROLE_BYTES],
                    stream,
                )?;
                stream.sync()?;
                let tail = &blob[TAIL_OFFSET..TAIL_OFFSET + 16];
                let f = |o: usize| f32::from_le_bytes([tail[o], tail[o + 1], tail[o + 2], tail[o + 3]]);
                gs_g[i] = f(0);
                gs_u[i] = f(4);
                gs_d[i] = f(8);
            }
            let stage = DSparkStage {
                wq_a: upload_dense(&side, &format!("{b}attn_q_a.weight"), stream)?,
                wq_b: upload_dense(&side, &format!("{b}attn_q_b.weight"), stream)?,
                wkv: upload_dense(&side, &format!("{b}attn_kv.weight"), stream)?,
                wo_a: upload_dense(&side, &format!("{b}attn_output_a.weight"), stream)?,
                wo_b: upload_dense(&side, &format!("{b}attn_output_b.weight"), stream)?,
                sh_gate: upload_dense(&side, &format!("{b}ffn_gate_shexp.weight"), stream)?,
                sh_up: upload_dense(&side, &format!("{b}ffn_up_shexp.weight"), stream)?,
                sh_down: upload_dense(&side, &format!("{b}ffn_down_shexp.weight"), stream)?,
                gate_exps,
                up_exps,
                down_exps,
                gate_gs: upload_f32_slice(&gs_g, stream)?,
                up_gs: upload_f32_slice(&gs_u, stream)?,
                down_gs: upload_f32_slice(&gs_d, stream)?,
                q_norm: upload_f32_tensor(&side, &format!("{b}attn_q_a_norm.weight"), 1280, stream)?,
                kv_norm: upload_f32_tensor(&side, &format!("{b}attn_kv_a_norm.weight"), 512, stream)?,
                sinks: upload_f32_tensor(&side, &format!("{b}attn_sinks.weight"), 64, stream)?,
                attn_norm: upload_f32_tensor(&side, &format!("{b}attn_norm.weight"), DSPARK_N_EMBD, stream)?,
                ffn_norm: upload_f32_tensor(&side, &format!("{b}ffn_norm.weight"), DSPARK_N_EMBD, stream)?,
                hc_attn_fn: upload_f32_tensor(&side, &format!("{b}hc_attn_fn.weight"), 20480 * 24, stream)?,
                hc_attn_scale: upload_f32_tensor(&side, &format!("{b}hc_attn_scale.weight"), 3, stream)?,
                hc_attn_base: upload_f32_tensor(&side, &format!("{b}hc_attn_base.weight"), 24, stream)?,
                hc_ffn_fn: upload_f32_tensor(&side, &format!("{b}hc_ffn_fn.weight"), 20480 * 24, stream)?,
                hc_ffn_scale: upload_f32_tensor(&side, &format!("{b}hc_ffn_scale.weight"), 3, stream)?,
                hc_ffn_base: upload_f32_tensor(&side, &format!("{b}hc_ffn_base.weight"), 24, stream)?,
                router: upload_router_rows(&side, &format!("{b}ffn_gate_inp.weight"), kept, stream)?,
                router_bias: upload_router_bias(&side, &format!("{b}exp_probs_b.bias"), kept, stream)?,
            };
            stages.push(stage);
        }

        // ---- Global F32 / BF16 heads ----
        let enc_norm = upload_f32_tensor(&side, "enc.output_norm.weight", DSPARK_N_EMBD, stream)?;
        let out_norm = upload_f32_tensor(&side, "output_norm.weight", DSPARK_N_EMBD, stream)?;
        let conf_w = upload_f32_tensor(&side, "conf_proj.weight", DSPARK_N_EMBD + 256, stream)?;
        let markov_w1 = upload_bf16_tensor(&side, "markov_w1.weight", n_vocab * 256, stream)?;
        let markov_w2 = upload_bf16_tensor(&side, "markov_w2.weight", n_vocab * 256, stream)?;
        let steps = super::scratch::rope_steps_plain(10_000.0, DSPARK_ROPE_DIM);
        let rope_freq = upload_f32_slice(&steps[..DSPARK_ROPE_STEPS], stream)?;

        // ---- Per-window 3-stage FP16 KV rings (4 windows x 3 stages x 136 x 512) ----
        let ring_bytes = DSPARK_MAX_SLOTS * DSPARK_STAGES * DSPARK_WINDOW_SLOTS * DSPARK_LATENT * 2;
        let mut rings = DeviceBuf::alloc(ring_bytes)?;
        rings.zero_async(stream)?;
        stream.sync()?;

        let scratch = DSparkScratch::new(n_vocab, stream)?;
        Ok(Self {
            n_vocab,
            mask_token_id: DSPARK_MASK_TOKEN_ID,
            main_output_head: main_output_head_ptr as u64,
            main_token_embd: main_token_embd_ptr as u64,
            fc,
            enc_norm,
            out_norm,
            conf_w,
            markov_w1,
            markov_w2,
            rope_freq,
            stages,
            rings,
            scratch,
            ring_pos: vec![vec![-1i64; DSPARK_WINDOW_SLOTS]; DSPARK_MAX_SLOTS],
            slot_window: vec![None; 32],
        })
    }

    /// Forget a slot's DSpark window (call on slot admit/release).
    pub fn reset_slot(&mut self, slot_id: usize) {
        if let Some(w) = self.slot_window.get_mut(slot_id).and_then(|e| e.take()) {
            self.ring_pos[w].fill(-1);
        }
    }

    fn window_for(&mut self, slot_id: usize) -> Option<usize> {
        if slot_id >= self.slot_window.len() {
            return None;
        }
        if let Some(w) = self.slot_window[slot_id] {
            return Some(w);
        }
        for w in 0..DSPARK_MAX_SLOTS {
            if !self.slot_window.iter().any(|&x| x == Some(w)) {
                self.slot_window[slot_id] = Some(w);
                self.ring_pos[w].fill(-1);
                return Some(w);
            }
        }
        None
    }

    fn ring_addr(&self, w: usize, stage: usize) -> *mut u16 {
        let off = ((w * DSPARK_STAGES + stage) * DSPARK_WINDOW_SLOTS * DSPARK_LATENT) * 2;
        unsafe { (self.rings.device_addr() as *mut u8).add(off) as *mut u16 }
    }

    /// Project committed `[layers 37, 38, 39]` hidden states (`[n_rows, 15360]`
    /// f32 at the start of `hidden`) into `slot_id`'s DSpark KV rings starting
    /// at absolute position `pos0`.
    pub fn inject_hidden(
        &mut self,
        slot_id: usize,
        pos0: i64,
        hidden: &DeviceBuf,
        n_rows: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        self.inject_hidden_rows(
            slot_id,
            pos0,
            hidden.as_ptr() as *const f32,
            0,
            n_rows,
            stream,
        )
    }

    /// Row-offset variant used when a verify batch interleaves several slots.
    pub fn inject_hidden_rows(
        &mut self,
        slot_id: usize,
        pos0: i64,
        features: *const f32,
        row_offset: usize,
        n_rows: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        if n_rows == 0 {
            return Ok(());
        }
        let Some(w) = self.window_for(slot_id) else {
            // Slots beyond the active DSpark windows skip draft-KV injection
            // cleanly; B >= 4 runs with DSpark auto-off anyway.
            return Ok(());
        };
        let ring_addrs = [
            self.ring_addr(w, 0) as usize as u64,
            self.ring_addr(w, 1) as usize as u64,
            self.ring_addr(w, 2) as usize as u64,
        ];
        let sc = &mut self.scratch;
        let mut r = 0usize;
        while r < n_rows {
            let n = (n_rows - r).min(8);
            let src = unsafe { features.add((row_offset + r) * DSPARK_FEATURE_DIM) };
            super::scratch::check_rc(
                "barbatos_quantize_q8_1_f32(dspark_fc)",
                unsafe {
                    ffi::barbatos_quantize_q8_1_f32(
                        src,
                        sc.q8_ff.as_mut_ptr(),
                        n as i32,
                        DSPARK_FEATURE_DIM as i32,
                        stream.raw(),
                    )
                },
            )?;
            super::scratch::check_rc(
                "barbatos_q8_0_soa_gemm_preq_f32(dspark_fc)",
                unsafe {
                    ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        self.fc.as_ptr(),
                        sc.q8_ff.as_ptr(),
                        sc.mainx.as_mut_ptr() as *mut f32,
                        n as i32,
                        DSPARK_N_EMBD as i32,
                        DSPARK_FEATURE_DIM as i32,
                        stream.raw(),
                    )
                },
            )?;
            super::scratch::check_rc(
                "barbatos_rmsnorm_f32(dspark_enc)",
                unsafe {
                    ffi::barbatos_rmsnorm_f32(
                        sc.mainx.as_ptr() as *const f32,
                        self.enc_norm.as_ptr() as *const f32,
                        sc.mainxn.as_mut_ptr() as *mut f32,
                        n as i32,
                        DSPARK_N_EMBD as i32,
                        1e-20,
                        stream.raw(),
                    )
                },
            )?;
            super::scratch::check_rc(
                "barbatos_quantize_q8_1_f32(dspark_enc)",
                unsafe {
                    ffi::barbatos_quantize_q8_1_f32(
                        sc.mainxn.as_ptr() as *const f32,
                        sc.q8_h.as_mut_ptr(),
                        n as i32,
                        DSPARK_N_EMBD as i32,
                        stream.raw(),
                    )
                },
            )?;
            // Positions [n] to device.
            {
                let p = sc.pos_pinned.as_mut_slice();
                for j in 0..n {
                    let pos = (pos0 + (r + j) as i64) as i32;
                    p[j * 4..j * 4 + 4].copy_from_slice(&pos.to_le_bytes());
                }
                super::scratch::check_rc(
                    "dspark_h2d(pos)",
                    unsafe {
                        ffi::barbatos_cuda_memcpy_h2d_async(
                            sc.pos_dev.as_mut_ptr(),
                            sc.pos_pinned.as_ptr() as *const c_void,
                            n * 4,
                            stream.raw(),
                        )
                    },
                )?;
            }
            for l in 0..DSPARK_STAGES {
                let st = &self.stages[l];
                super::scratch::check_rc(
                    "barbatos_q8_0_soa_gemm_preq_f32(dspark_wkv)",
                    unsafe {
                        ffi::barbatos_q8_0_soa_gemm_preq_f32(
                            st.wkv.as_ptr(),
                            sc.q8_h.as_ptr(),
                            sc.kvraw.as_mut_ptr() as *mut f32,
                            n as i32,
                            DSPARK_LATENT as i32,
                            DSPARK_N_EMBD as i32,
                            stream.raw(),
                        )
                    },
                )?;
                super::scratch::check_rc(
                    "dspark_kv_rope_f16_f32(inject)",
                    unsafe {
                        ffi::dspark_kv_rope_f16_f32(
                            sc.kvraw.as_ptr() as *const f32,
                            st.kv_norm.as_ptr() as *const f32,
                            sc.pos_dev.as_ptr() as *const i32,
                            n as i32,
                            1e-20,
                            self.rope_freq.as_ptr() as *const f32,
                            std::ptr::null_mut(),
                            ring_addrs[l] as *mut u16,
                            DSPARK_WINDOW_SLOTS as i32,
                            stream.raw(),
                        )
                    },
                )?;
            }
            for j in 0..n {
                let pos = pos0 + (r + j) as i64;
                let slot = (pos.rem_euclid(DSPARK_WINDOW_SLOTS as i64)) as usize;
                self.ring_pos[w][slot] = pos;
            }
            r += n;
        }
        Ok(())
    }

    /// Run one 3-stage block-5 draft pass anchored at `anchor_pos` and return
    /// up to `n_drafts` proposed tokens.
    pub fn draft_block(
        &mut self,
        slot_id: usize,
        anchor_pos: i64,
        anchor_token: i32,
        prev_token: i32,
        n_drafts: usize,
        stream: &CudaStream,
    ) -> Result<Vec<i32>> {
        let _ = prev_token;
        let n_out = n_drafts.min(DSPARK_BLOCK);
        if n_out == 0 {
            return Ok(Vec::new());
        }
        let w = self
            .window_for(slot_id)
            .ok_or_else(|| anyhow!("DSpark: no free draft window for slot {slot_id}"))?;
        // Window is the contiguous run of positions < anchor_pos held by the ring.
        let mut start = anchor_pos;
        while start > 0 && anchor_pos - start < DSPARK_WINDOW {
            let prev_slot = ((start - 1).rem_euclid(DSPARK_WINDOW_SLOTS as i64)) as usize;
            if self.ring_pos[w][prev_slot] != start - 1 {
                break;
            }
            start -= 1;
        }
        let win_n = (anchor_pos - start) as i32;

        // ---- Host block metadata (Basalt kMetaInts=64 layout) ----
        {
            let m = self.scratch.meta_pinned.as_mut_slice();
            for t in 0..DSPARK_BLOCK {
                let mut put = |idx: usize, v: i32| {
                    m[idx * 4..idx * 4 + 4].copy_from_slice(&v.to_le_bytes());
                };
                put(0 + t, (anchor_pos + t as i64) as i32);
                put(5 + t, start as i32);
                put(10 + t, win_n);
                put(15 + t, DSPARK_BLOCK as i32);
                for j in 0..DSPARK_BLOCK {
                    put(20 + t * DSPARK_BLOCK + j, j as i32);
                }
            }
            m[45 * 4..45 * 4 + 4].copy_from_slice(&(n_out as i32).to_le_bytes());
            m[46 * 4..46 * 4 + 4].copy_from_slice(&anchor_token.to_le_bytes());
            let tp = self.scratch.tokens_pinned.as_mut_slice();
            tp[0..4].copy_from_slice(&anchor_token.to_le_bytes());
            for t in 1..DSPARK_BLOCK {
                tp[t * 4..t * 4 + 4].copy_from_slice(&self.mask_token_id.to_le_bytes());
            }
        }
        {
            let sc = &mut self.scratch;
            super::scratch::check_rc(
                "dspark_h2d(meta)",
                unsafe {
                    ffi::barbatos_cuda_memcpy_h2d_async(
                        sc.meta_dev.as_mut_ptr(),
                        sc.meta_pinned.as_ptr() as *const c_void,
                        64 * 4,
                        stream.raw(),
                    )
                },
            )?;
            super::scratch::check_rc(
                "dspark_h2d(tokens)",
                unsafe {
                    ffi::barbatos_cuda_memcpy_h2d_async(
                        sc.tokens_dev.as_mut_ptr(),
                        sc.tokens_pinned.as_ptr() as *const c_void,
                        DSPARK_BLOCK * 4,
                        stream.raw(),
                    )
                },
            )?;
        }

        let ring_addrs = [
            self.ring_addr(w, 0) as usize as u64,
            self.ring_addr(w, 1) as usize as u64,
            self.ring_addr(w, 2) as usize as u64,
        ];
        let meta_addr = self.scratch.meta_dev.device_addr() as u64;
        let sc = &mut self.scratch;
        // ---- Embedding: [anchor, mask, mask, mask, mask] -> 4 mHC streams ----
        super::scratch::check_rc(
            "barbatos_embed_bf16_f32(dspark_block)",
            unsafe {
                ffi::barbatos_embed_bf16_f32(
                    self.main_token_embd as *const u16,
                    sc.tokens_dev.as_ptr() as *const i32,
                    sc.emb5.as_mut_ptr() as *mut f32,
                    DSPARK_BLOCK as i32,
                    DSPARK_N_EMBD as i32,
                    stream.raw(),
                )
            },
        )?;
        super::scratch::check_rc(
            "dsv41_hc_expand_f32(dspark_block)",
            unsafe {
                ffi::dsv41_hc_expand_f32(
                    sc.emb5.as_ptr() as *const f32,
                    sc.x.as_mut_ptr() as *mut f32,
                    DSPARK_BLOCK as i32,
                    DSPARK_N_EMBD as i32,
                    stream.raw(),
                )
            },
        )?;

        let pos_ptr = meta_addr as *const i32;
        let start_ptr = (meta_addr + 5 * 4) as *const i32;
        let win_n_ptr = (meta_addr + 10 * 4) as *const i32;
        let lim_ptr = (meta_addr + 15 * 4) as *const i32;
        let sel_ptr = (meta_addr + 20 * 4) as *const i32;
        let live_ptr = (meta_addr + 45 * 4) as *const i32;
        let scale = 1.0f32 / (DSPARK_LATENT as f32).sqrt();

        for l in 0..DSPARK_STAGES {
            let st = &self.stages[l];
            // mHC attention mixes
            super::scratch::check_rc(
                "dsv41_hc_mixes_f32(dspark_attn)",
                unsafe {
                    ffi::dsv41_hc_mixes_f32(
                        sc.x.as_ptr() as *const f32,
                        st.hc_attn_fn.as_ptr() as *const f32,
                        st.hc_attn_scale.as_ptr() as *const f32,
                        st.hc_attn_base.as_ptr() as *const f32,
                        sc.hc_ws.as_mut_ptr() as *mut f32,
                        sc.coef_a.as_mut_ptr() as *mut f32,
                        DSPARK_BLOCK as i32,
                        DSPARK_N_EMBD as i32,
                        1e-20,
                        1e-6,
                        20,
                        stream.raw(),
                    )
                },
            )?;
            // Collapse to the attention input (stream 0 for stage 0, previous FFN pre otherwise)
            let pre_src = if l == 0 {
                sc.unit_pre.as_ptr()
            } else if (l - 1) & 1 == 0 {
                sc.coef_f0.as_ptr()
            } else {
                sc.coef_f1.as_ptr()
            };
            super::scratch::check_rc(
                "dsv41_hc_pre_f32(dspark_attn)",
                unsafe {
                    ffi::dsv41_hc_pre_f32(
                        sc.x.as_ptr() as *const f32,
                        pre_src as *const f32,
                        24,
                        sc.cur.as_mut_ptr() as *mut f32,
                        DSPARK_BLOCK as i32,
                        DSPARK_N_EMBD as i32,
                        stream.raw(),
                    )
                },
            )?;
            super::scratch::check_rc(
                "barbatos_rmsnorm_f32(dspark_attn)",
                unsafe {
                    ffi::barbatos_rmsnorm_f32(
                        sc.cur.as_ptr() as *const f32,
                        st.attn_norm.as_ptr() as *const f32,
                        sc.normed.as_mut_ptr() as *mut f32,
                        DSPARK_BLOCK as i32,
                        DSPARK_N_EMBD as i32,
                        1e-20,
                        stream.raw(),
                    )
                },
            )?;
            super::scratch::check_rc(
                "barbatos_quantize_q8_1_f32(dspark_attn)",
                unsafe {
                    ffi::barbatos_quantize_q8_1_f32(
                        sc.normed.as_ptr() as *const f32,
                        sc.q8_normed.as_mut_ptr(),
                        DSPARK_BLOCK as i32,
                        DSPARK_N_EMBD as i32,
                        stream.raw(),
                    )
                },
            )?;
            // Stage KV -> blockkv [5, 512] f32
            super::scratch::check_rc(
                "barbatos_q8_0_soa_gemm_preq_f32(dspark_wkv)",
                unsafe {
                    ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        st.wkv.as_ptr(),
                        sc.q8_normed.as_ptr(),
                        sc.kvraw.as_mut_ptr() as *mut f32,
                        DSPARK_BLOCK as i32,
                        DSPARK_LATENT as i32,
                        DSPARK_N_EMBD as i32,
                        stream.raw(),
                    )
                },
            )?;
            super::scratch::check_rc(
                "dspark_kv_rope_f16_f32(block)",
                unsafe {
                    ffi::dspark_kv_rope_f16_f32(
                        sc.kvraw.as_ptr() as *const f32,
                        st.kv_norm.as_ptr() as *const f32,
                        pos_ptr,
                        DSPARK_BLOCK as i32,
                        1e-20,
                        self.rope_freq.as_ptr() as *const f32,
                        sc.blockkv.as_mut_ptr() as *mut f32,
                        std::ptr::null_mut(),
                        0,
                        stream.raw(),
                    )
                },
            )?;
            // Q path: q_a -> q_norm -> q_b -> RoPE
            super::scratch::check_rc(
                "barbatos_q8_0_soa_gemm_preq_f32(dspark_q_a)",
                unsafe {
                    ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        st.wq_a.as_ptr(),
                        sc.q8_normed.as_ptr(),
                        sc.qr.as_mut_ptr() as *mut f32,
                        DSPARK_BLOCK as i32,
                        1280,
                        DSPARK_N_EMBD as i32,
                        stream.raw(),
                    )
                },
            )?;
            super::scratch::check_rc(
                "barbatos_rmsnorm_f32(dspark_q)",
                unsafe {
                    ffi::barbatos_rmsnorm_f32(
                        sc.qr.as_ptr() as *const f32,
                        st.q_norm.as_ptr() as *const f32,
                        sc.qr_norm.as_mut_ptr() as *mut f32,
                        DSPARK_BLOCK as i32,
                        1280,
                        1e-20,
                        stream.raw(),
                    )
                },
            )?;
            super::scratch::check_rc(
                "barbatos_quantize_q8_1_f32(dspark_q)",
                unsafe {
                    ffi::barbatos_quantize_q8_1_f32(
                        sc.qr_norm.as_ptr() as *const f32,
                        sc.q8_qr.as_mut_ptr(),
                        DSPARK_BLOCK as i32,
                        1280,
                        stream.raw(),
                    )
                },
            )?;
            super::scratch::check_rc(
                "barbatos_q8_0_soa_gemm_preq_f32(dspark_q_b)",
                unsafe {
                    ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        st.wq_b.as_ptr(),
                        sc.q8_qr.as_ptr(),
                        sc.q.as_mut_ptr() as *mut f32,
                        DSPARK_BLOCK as i32,
                        (DSPARK_HEADS * DSPARK_LATENT) as i32,
                        1280,
                        stream.raw(),
                    )
                },
            )?;
            super::scratch::check_rc(
                "dsv41_q_rope_inplace_f32(dspark_q)",
                unsafe {
                    ffi::dsv41_q_rope_inplace_f32(
                        sc.q.as_mut_ptr() as *mut f32,
                        pos_ptr,
                        self.rope_freq.as_ptr() as *const f32,
                        DSPARK_BLOCK as i32,
                        DSPARK_HEADS as i32,
                        DSPARK_LATENT as i32,
                        DSPARK_ROPE_DIM as i32,
                        stream.raw(),
                    )
                },
            )?;
            // Block MQA attention
            super::scratch::check_rc(
                "dspark_mqa_block_f32",
                unsafe {
                    ffi::dspark_mqa_block_f32(
                        sc.q.as_ptr() as *const f32,
                        ring_addrs[l] as *const u16,
                        DSPARK_WINDOW_SLOTS as i32,
                        start_ptr,
                        win_n_ptr,
                        sc.blockkv.as_ptr() as *const c_void,
                        0,
                        sel_ptr,
                        DSPARK_BLOCK as i32,
                        lim_ptr,
                        pos_ptr,
                        st.sinks.as_ptr() as *const f32,
                        scale,
                        self.rope_freq.as_ptr() as *const f32,
                        1.0,
                        DSPARK_BLOCK as i32,
                        sc.attn.as_mut_ptr() as *mut f32,
                        stream.raw(),
                    )
                },
            )?;
            // Grouped output attention
            super::scratch::check_rc(
                "dsv41_attn_out_grouped_a_q8_0_soa_f32(dspark)",
                unsafe {
                    ffi::dsv41_attn_out_grouped_a_q8_0_soa_f32(
                        sc.attn.as_ptr() as *const f32,
                        st.wo_a.as_ptr(),
                        sc.oa.as_mut_ptr() as *mut f32,
                        DSPARK_BLOCK as i32,
                        stream.raw(),
                    )
                },
            )?;
            super::scratch::check_rc(
                "barbatos_quantize_q8_1_f32(dspark_oa)",
                unsafe {
                    ffi::barbatos_quantize_q8_1_f32(
                        sc.oa.as_ptr() as *const f32,
                        sc.q8_oa.as_mut_ptr(),
                        DSPARK_BLOCK as i32,
                        8192,
                        stream.raw(),
                    )
                },
            )?;
            super::scratch::check_rc(
                "barbatos_q8_0_soa_gemm_preq_f32(dspark_wo_b)",
                unsafe {
                    ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        st.wo_b.as_ptr(),
                        sc.q8_oa.as_ptr(),
                        sc.attn_o.as_mut_ptr() as *mut f32,
                        DSPARK_BLOCK as i32,
                        DSPARK_N_EMBD as i32,
                        8192,
                        stream.raw(),
                    )
                },
            )?;
            // mHC attention post
            super::scratch::check_rc(
                "dsv41_hc_post_f32(dspark_attn)",
                unsafe {
                    ffi::dsv41_hc_post_f32(
                        sc.attn_o.as_ptr() as *const f32,
                        sc.x.as_ptr() as *const f32,
                        sc.coef_a.as_ptr() as *const f32,
                        24,
                        sc.x2.as_mut_ptr() as *mut f32,
                        DSPARK_BLOCK as i32,
                        DSPARK_N_EMBD as i32,
                        stream.raw(),
                    )
                },
            )?;
            // FFN mHC mixes
            let coef_f = if l & 1 == 0 {
                sc.coef_f0.as_mut_ptr()
            } else {
                sc.coef_f1.as_mut_ptr()
            };
            super::scratch::check_rc(
                "dsv41_hc_mixes_f32(dspark_ffn)",
                unsafe {
                    ffi::dsv41_hc_mixes_f32(
                        sc.x2.as_ptr() as *const f32,
                        st.hc_ffn_fn.as_ptr() as *const f32,
                        st.hc_ffn_scale.as_ptr() as *const f32,
                        st.hc_ffn_base.as_ptr() as *const f32,
                        sc.hc_ws.as_mut_ptr() as *mut f32,
                        coef_f as *mut f32,
                        DSPARK_BLOCK as i32,
                        DSPARK_N_EMBD as i32,
                        1e-20,
                        1e-6,
                        20,
                        stream.raw(),
                    )
                },
            )?;
            super::scratch::check_rc(
                "dsv41_hc_pre_f32(dspark_ffn)",
                unsafe {
                    ffi::dsv41_hc_pre_f32(
                        sc.x2.as_ptr() as *const f32,
                        sc.coef_a.as_ptr() as *const f32,
                        24,
                        sc.cur.as_mut_ptr() as *mut f32,
                        DSPARK_BLOCK as i32,
                        DSPARK_N_EMBD as i32,
                        stream.raw(),
                    )
                },
            )?;
            super::scratch::check_rc(
                "barbatos_rmsnorm_f32(dspark_ffn)",
                unsafe {
                    ffi::barbatos_rmsnorm_f32(
                        sc.cur.as_ptr() as *const f32,
                        st.ffn_norm.as_ptr() as *const f32,
                        sc.normed.as_mut_ptr() as *mut f32,
                        DSPARK_BLOCK as i32,
                        DSPARK_N_EMBD as i32,
                        1e-20,
                        stream.raw(),
                    )
                },
            )?;
            // Router over kept 32 experts (sqrt-softplus top-3, scale 1.5)
            super::scratch::check_rc(
                "dsv41_gemm_f32_f32(dspark_router)",
                unsafe {
                    ffi::dsv41_gemm_f32_f32(
                        st.router.as_ptr() as *const f32,
                        sc.normed.as_ptr() as *const f32,
                        sc.rlogits.as_mut_ptr() as *mut f32,
                        DSPARK_BLOCK as i32,
                        32,
                        DSPARK_N_EMBD as i32,
                        stream.raw(),
                    )
                },
            )?;
            super::scratch::check_rc(
                "dsv41_moe_route_sqrtsoftplus(dspark)",
                unsafe {
                    ffi::dsv41_moe_route_sqrtsoftplus(
                        sc.rlogits.as_ptr() as *const f32,
                        st.router_bias.as_ptr() as *const f32,
                        sc.route_ids.as_mut_ptr() as *mut i32,
                        sc.route_w.as_mut_ptr() as *mut f32,
                        DSPARK_BLOCK as i32,
                        32,
                        DSPARK_TOP_K as i32,
                        1.5,
                        stream.raw(),
                    )
                },
            )?;
            // Shared expert input (48-byte Q8_1 for dense, 36-byte for NVFP4 MoE)
            super::scratch::check_rc(
                "barbatos_quantize_q8_1_f32(dspark_moe)",
                unsafe {
                    ffi::barbatos_quantize_q8_1_f32(
                        sc.normed.as_ptr() as *const f32,
                        sc.q8_normed.as_mut_ptr(),
                        DSPARK_BLOCK as i32,
                        DSPARK_N_EMBD as i32,
                        stream.raw(),
                    )
                },
            )?;
            super::scratch::check_rc(
                "dspark_quantize_q8_1_f32(dspark_moe)",
                unsafe {
                    ffi::dspark_quantize_q8_1_f32(
                        sc.normed.as_ptr() as *const f32,
                        sc.q8_routed_36.as_mut_ptr(),
                        DSPARK_BLOCK as i32,
                        DSPARK_N_EMBD as i32,
                        stream.raw(),
                    )
                },
            )?;
            let live = if l == DSPARK_STAGES - 1 {
                live_ptr
            } else {
                std::ptr::null()
            };
            super::scratch::check_rc(
                "dspark_moe_gate_up_nvfp4_f32",
                unsafe {
                    ffi::dspark_moe_gate_up_nvfp4_f32(
                        st.gate_exps.as_ptr(),
                        st.up_exps.as_ptr(),
                        st.gate_gs.as_ptr() as *const f32,
                        st.up_gs.as_ptr() as *const f32,
                        DSPARK_N_EMBD as i32,
                        DSPARK_N_FF as i32,
                        sc.q8_routed_36.as_ptr(),
                        sc.route_ids.as_ptr() as *const i32,
                        DSPARK_BLOCK as i32,
                        DSPARK_TOP_K as i32,
                        10.0,
                        live,
                        sc.moe_h.as_mut_ptr() as *mut f32,
                        stream.raw(),
                    )
                },
            )?;
            super::scratch::check_rc(
                "dspark_quantize_q8_1_f32(dspark_moe_h)",
                unsafe {
                    ffi::dspark_quantize_q8_1_f32(
                        sc.moe_h.as_ptr() as *const f32,
                        sc.q8_moeh_36.as_mut_ptr(),
                        (DSPARK_BLOCK * DSPARK_TOP_K) as i32,
                        DSPARK_N_FF as i32,
                        stream.raw(),
                    )
                },
            )?;
            super::scratch::check_rc(
                "dspark_moe_down_nvfp4_f32",
                unsafe {
                    ffi::dspark_moe_down_nvfp4_f32(
                        st.down_exps.as_ptr(),
                        st.down_gs.as_ptr() as *const f32,
                        DSPARK_N_FF as i32,
                        DSPARK_N_EMBD as i32,
                        sc.q8_moeh_36.as_ptr(),
                        sc.route_ids.as_ptr() as *const i32,
                        DSPARK_BLOCK as i32,
                        DSPARK_TOP_K as i32,
                        live,
                        sc.moe_d.as_mut_ptr() as *mut f32,
                        stream.raw(),
                    )
                },
            )?;
            // Shared expert gate/up -> clamped SwiGLU -> down
            super::scratch::check_rc(
                "barbatos_q8_0_soa_gemm_preq_f32(dspark_sh_gate)",
                unsafe {
                    ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        st.sh_gate.as_ptr(),
                        sc.q8_normed.as_ptr(),
                        sc.sh_g.as_mut_ptr() as *mut f32,
                        DSPARK_BLOCK as i32,
                        DSPARK_N_FF as i32,
                        DSPARK_N_EMBD as i32,
                        stream.raw(),
                    )
                },
            )?;
            super::scratch::check_rc(
                "barbatos_q8_0_soa_gemm_preq_f32(dspark_sh_up)",
                unsafe {
                    ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        st.sh_up.as_ptr(),
                        sc.q8_normed.as_ptr(),
                        sc.sh_u.as_mut_ptr() as *mut f32,
                        DSPARK_BLOCK as i32,
                        DSPARK_N_FF as i32,
                        DSPARK_N_EMBD as i32,
                        stream.raw(),
                    )
                },
            )?;
            super::scratch::check_rc(
                "dsv41_swiglu_clamped_f32(dspark_sh)",
                unsafe {
                    ffi::dsv41_swiglu_clamped_f32(
                        sc.sh_g.as_ptr() as *const f32,
                        sc.sh_u.as_ptr() as *const f32,
                        sc.sh_h.as_mut_ptr() as *mut f32,
                        (DSPARK_BLOCK * DSPARK_N_FF) as i32,
                        10.0,
                        stream.raw(),
                    )
                },
            )?;
            super::scratch::check_rc(
                "barbatos_quantize_q8_1_f32(dspark_sh_h)",
                unsafe {
                    ffi::barbatos_quantize_q8_1_f32(
                        sc.sh_h.as_ptr() as *const f32,
                        sc.q8_sh_h.as_mut_ptr(),
                        DSPARK_BLOCK as i32,
                        DSPARK_N_FF as i32,
                        stream.raw(),
                    )
                },
            )?;
            super::scratch::check_rc(
                "barbatos_q8_0_soa_gemm_preq_f32(dspark_sh_down)",
                unsafe {
                    ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        st.sh_down.as_ptr(),
                        sc.q8_sh_h.as_ptr(),
                        sc.sh_out.as_mut_ptr() as *mut f32,
                        DSPARK_BLOCK as i32,
                        DSPARK_N_EMBD as i32,
                        DSPARK_N_FF as i32,
                        stream.raw(),
                    )
                },
            )?;
            super::scratch::check_rc(
                "dspark_moe_combine_f32",
                unsafe {
                    ffi::dspark_moe_combine_f32(
                        sc.moe_d.as_ptr() as *const f32,
                        sc.route_w.as_ptr() as *const f32,
                        sc.sh_out.as_ptr() as *const f32,
                        DSPARK_BLOCK as i32,
                        DSPARK_TOP_K as i32,
                        DSPARK_N_EMBD as i32,
                        sc.ffn_sum.as_mut_ptr() as *mut f32,
                        stream.raw(),
                    )
                },
            )?;
            // mHC FFN post (into x)
            super::scratch::check_rc(
                "dsv41_hc_post_f32(dspark_ffn)",
                unsafe {
                    ffi::dsv41_hc_post_f32(
                        sc.ffn_sum.as_ptr() as *const f32,
                        sc.x2.as_ptr() as *const f32,
                        coef_f as *const f32,
                        24,
                        sc.x.as_mut_ptr() as *mut f32,
                        DSPARK_BLOCK as i32,
                        DSPARK_N_EMBD as i32,
                        stream.raw(),
                    )
                },
            )?;
        }

        // ---- Head: collapse with last FFN pre, norm, LM head, Markov select ----
        super::scratch::check_rc(
            "dsv41_hc_pre_f32(dspark_head)",
            unsafe {
                ffi::dsv41_hc_pre_f32(
                    sc.x.as_ptr() as *const f32,
                    sc.coef_f0.as_ptr() as *const f32,
                    24,
                    sc.hcout.as_mut_ptr() as *mut f32,
                    DSPARK_BLOCK as i32,
                    DSPARK_N_EMBD as i32,
                    stream.raw(),
                )
            },
        )?;
        super::scratch::check_rc(
            "barbatos_rmsnorm_f32(dspark_head)",
            unsafe {
                ffi::barbatos_rmsnorm_f32(
                    sc.hcout.as_ptr() as *const f32,
                    self.out_norm.as_ptr() as *const f32,
                    sc.normed.as_mut_ptr() as *mut f32,
                    DSPARK_BLOCK as i32,
                    DSPARK_N_EMBD as i32,
                    1e-20,
                    stream.raw(),
                )
            },
        )?;
        super::scratch::check_rc(
            "barbatos_quantize_q8_1_f32(dspark_head)",
            unsafe {
                ffi::barbatos_quantize_q8_1_f32(
                    sc.normed.as_ptr() as *const f32,
                    sc.q8_head.as_mut_ptr(),
                    n_out as i32,
                    DSPARK_N_EMBD as i32,
                    stream.raw(),
                )
            },
        )?;
        super::scratch::check_rc(
            "barbatos_q8_0_soa_gemm_preq_f32(dspark_head)",
            unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    self.main_output_head as *const c_void,
                    sc.q8_head.as_ptr(),
                    sc.logits.as_mut_ptr() as *mut f32,
                    n_out as i32,
                    self.n_vocab as i32,
                    DSPARK_N_EMBD as i32,
                    stream.raw(),
                )
            },
        )?;
        super::scratch::check_rc(
            "dspark_markov_select_f32",
            unsafe {
                ffi::dspark_markov_select_f32(
                    self.markov_w1.as_ptr() as *const u16,
                    self.markov_w2.as_ptr() as *const u16,
                    sc.logits.as_ptr() as *const f32,
                    self.conf_w.as_ptr() as *const f32,
                    sc.hcout.as_ptr() as *const f32,
                    n_out as i32,
                    self.n_vocab as i32,
                    DSPARK_N_EMBD as i32,
                    anchor_token,
                    sc.out_tokens_dev.as_mut_ptr() as *mut i32,
                    sc.out_conf_dev.as_mut_ptr() as *mut f32,
                    std::ptr::null_mut(),
                    stream.raw(),
                )
            },
        )?;
        super::scratch::check_rc(
            "dspark_d2h(tokens)",
            unsafe {
                ffi::barbatos_cuda_memcpy_d2h_async(
                    sc.out_tokens_pinned.as_mut_ptr() as *mut c_void,
                    sc.out_tokens_dev.as_ptr(),
                    n_out * 4,
                    stream.raw(),
                )
            },
        )?;
        stream.sync()?;
        let bytes = &sc.out_tokens_pinned.as_slice()[..n_out * 4];
        let mut out = Vec::with_capacity(n_out);
        for chunk in bytes.chunks_exact(4) {
            out.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn warmup_and_reset() {
        let mut g = Dsv41DsparkGate::default();
        assert_eq!(g.n_drafts(&[5; 3], true, true), 0);
        for _ in 0..16 {
            assert_eq!(g.n_drafts(&[5; 2], true, true), 1);
            g.record(&[1, 1]).unwrap();
        }
        assert_eq!(g.n_drafts(&[5; 2], true, true), 2);
        assert_eq!(g.n_drafts(&[5; 3], true, true), 1);
        for b in [4, 8, 16] {
            assert_eq!(g.n_drafts(&vec![5; b], true, true), 0);
            assert!(g.auto_off);
            assert_eq!(g.measured_rounds, 0);
        }
        assert_eq!(g.auto_off_steps, 3);
        assert_eq!(g.n_drafts(&[5; 2], true, true), 1);
        assert!(!g.auto_off);
        assert_eq!(
            (g.draft_rounds, g.drafted_tokens, g.accepted_tokens),
            (16, 32, 32)
        );
    }
    #[test]
    fn guard_and_recovery() {
        let mut g = Dsv41DsparkGate::default();
        for _ in 0..64 {
            assert!(g.n_drafts(&[5], true, true) > 0);
            g.record(&[0]).unwrap();
        }
        assert_eq!(g.n_drafts(&[5; 2], true, true), 0);
        for _ in 0..32 {
            assert_eq!(g.n_drafts(&[5], true, true), 1);
            g.record(&[1]).unwrap();
        }
        assert_eq!(g.n_drafts(&[5; 2], true, true), 2);
    }
    #[test]
    fn adaptive() {
        let mut g = Dsv41DsparkGate::default();
        for _ in 0..100 {
            let k = g.n_drafts(&[5], true, true);
            g.record(&[k]).unwrap();
        }
        assert_eq!(g.n_drafts(&[5], true, true), 5);
        assert_eq!(g.n_drafts(&[5; 2], true, true), 3);
        g.rolling_accept0 = 0.699;
        assert_eq!(g.n_drafts(&[5; 3], true, true), 0);
        g.rolling_accept0 = 0.70;
        assert_eq!(g.n_drafts(&[5; 3], true, true), 1);
    }
    #[test]
    fn telemetry_per_position_per_k_and_phase_reset() {
        let mut g = Dsv41DsparkGate::default();
        // One B=1 k=4 round accepted=2, one B=2 k=3 round accepted=[3,0].
        assert_eq!(g.n_drafts_resolved(&[5], true, true, true, Some(4), true), 4);
        g.record(&[2]).unwrap();
        assert_eq!(g.n_drafts_resolved(&[5; 2], true, true, true, Some(3), true), 3);
        g.record(&[3, 0]).unwrap();
        assert_eq!(g.draft_rounds, 2);
        assert_eq!(g.drafted_tokens, 4 + 6);
        assert_eq!(g.accepted_tokens, 5);
        assert_eq!(g.pos_attempt, [1 + 2, 1 + 2, 1 + 2, 1, 0]);
        assert_eq!(g.pos_accept, [2, 2, 1, 0, 0]);
        assert_eq!(g.rounds_by_k, [0, 0, 1, 1, 0]);
        assert_eq!(g.last_k, 3);
        assert_eq!(g.last_batch, 2);
        assert_eq!(g.mean_accepted_prefix(), 2.5);
        assert_eq!(g.mean_committed_tokens(), 3.5);
        assert_eq!(g.mean_accept_per_window(), 2.5);
        assert!((g.mean_accept - 5.0 / 10.0).abs() < 1e-12);
        assert_eq!(g.recent_committed_64.len(), 2);
        assert_eq!(g.recent_committed_64[0], 3.0);
        assert_eq!(g.recent_accept_64[0], 2.0);
        // Phase reset zeroes counters but keeps config fields.
        g.reset_phase();
        assert_eq!((g.draft_rounds, g.drafted_tokens, g.accepted_tokens), (0, 0, 0));
        assert_eq!(g.pos_accept, [0; 5]);
        assert_eq!(g.pos_attempt, [0; 5]);
        assert_eq!(g.rounds_by_k, [0; 5]);
        assert!(g.recent_committed_64.is_empty());
        assert_eq!(g.mean_accept, 0.0);
    }

    #[test]
    fn v2_env_override_is_a_cap_and_unlocks_five() {
        // V2 off: raw override still bypasses warmup (base behavior).
        let mut base = Dsv41DsparkGate::default();
        assert_eq!(base.n_drafts_resolved(&[5], true, true, false, Some(4), false), 4);
        // V2 on: warmup clamps DRAFTS=4 down to k=1.
        let mut g = Dsv41DsparkGate::default();
        assert_eq!(g.n_drafts_resolved(&[5; 2], true, true, true, Some(4), false), 1);
        // Raw override requires UNSAFE=1.
        assert_eq!(g.n_drafts_resolved(&[5], true, true, true, Some(4), false), 1);
        assert_eq!(g.n_drafts_resolved(&[5], true, true, true, Some(4), true), 4);
        // Filter accepts 5 under V2; 5/6 are rejected under base and 6 under V2.
        let mut hi = Dsv41DsparkGate::default();
        hi.measured_rounds = 100;
        hi.rolling_accept0 = 0.99;
        hi.committed_per_round = 3.0;
        assert_eq!(hi.n_drafts_resolved(&[5], true, true, true, Some(5), false), 5);
        // Out-of-range 6 is ignored -> adaptive k=5 at high state.
        assert_eq!(hi.n_drafts_resolved(&[5], true, true, true, Some(6), false), 5);
        // During warmup, accepted 5 with UNSAFE=1 gives 5; base ignores 5.
        let mut warm_v2 = Dsv41DsparkGate::default();
        assert_eq!(warm_v2.n_drafts_resolved(&[5], true, true, true, Some(5), true), 5);
        let mut warm_base = Dsv41DsparkGate::default();
        assert_eq!(warm_base.n_drafts_resolved(&[5], true, true, false, Some(5), true), 1);
        // B>=4 auto-off survives override even under V2.
        let mut af = Dsv41DsparkGate::default();
        assert_eq!(af.n_drafts_resolved(&[5; 4], true, true, true, Some(5), true), 0);
        assert!(af.auto_off);
    }

    #[test]
    fn tap_offset_stride_math() {
        assert_eq!(DSPARK_TAP_STRIDE, 3);
        for &n in &[5120usize] {
            for &rows in &[1usize, 5, 8] {
                for &slot in &[0usize, 1, 2] {
                    let off = dspark_tap_offset_floats(rows - 1, slot, n);
                    assert_eq!(off, ((rows - 1) * 3 + slot) * n);
                    assert!(off + n <= rows * 3 * n);
                }
            }
        }
    }

    #[test]
    fn disabled() {
        let mut g = Dsv41DsparkGate::default();
        assert_eq!(g.n_drafts(&[1, 0], true, true), 0);
        assert_eq!(g.n_drafts(&[1], false, true), 0);
        assert_eq!(g.n_drafts(&[1], true, false), 0);
        g.set_off(true);
        assert_eq!(g.n_drafts(&[1], true, true), 0);
        assert!(g.record(&[1]).is_err());
    }
    #[test]
    fn all_rejections() {
        for p in [0, 1, 2, 127, 128, 129, 135, 136, 137] {
            for a in 0..=5 {
                let mut s = SlotEngramState::new();
                let mut prompt = vec![42; p];
                s.commit(&prompt).unwrap();
                let drafts = [1, 2, 3, 4, 5];
                let plan = Dsv41SpecVerifyPlan::new(&s, 30944, &drafts).unwrap();
                s.commit(plan.rows()).unwrap();
                let mut calls = 0;
                let c = plan
                    .finish(&mut s, 6, None, |i| {
                        calls += 1;
                        if i == a {
                            99
                        } else {
                            drafts[i]
                        }
                    })
                    .unwrap();
                assert_eq!(calls, a + 1);
                assert_eq!(c.accepted, a);
                assert_eq!(c.rewind_pos, p + a + 1);
                assert_eq!(c.pending, Some(99));
                prompt.push(30944);
                prompt.extend_from_slice(&drafts[..a]);
                s.validate_against_prompt(&prompt).unwrap();
                if a < 5 {
                    assert_eq!(c.replay, prompt[p..]);
                } else {
                    assert!(c.replay.is_empty());
                }
            }
        }
    }
    #[test]
    fn limits() {
        for (budget, eos, n) in [(0, None, 0), (1, None, 1), (3, Some(2), 2)] {
            let mut s = SlotEngramState::new();
            let v = Dsv41SpecVerifyPlan::new(&s, 1, &[1, 2]).unwrap();
            let c = v.finish(&mut s, budget, eos, |i| i as i32 + 1).unwrap();
            assert_eq!(s.next_pos, n);
            assert_eq!(c.emitted.len(), n);
        }
    }
    #[test]
    fn cancellation() {
        let mut s = SlotEngramState::new();
        let v = Dsv41SpecVerifyPlan::new(&s, 7, &[8]).unwrap();
        s.commit(v.rows()).unwrap();
        assert_eq!(v.cancel(&mut s), 0);
        assert_eq!(s, SlotEngramState::default());
    }
    #[test]
    fn malformed() {
        assert!(gguf(b"GGUF").is_err());
        assert!(Dsv41DsparkSidecar::open("/dev/null").is_err());
    }
    #[test]
    #[ignore = "requires real DSpark32 pack"]
    fn real() {
        let s = Dsv41DsparkSidecar::open("/data/packs/dspark32-nvfp4.basalt").unwrap();
        assert_eq!(s.tensors.len(), 44);
        assert_eq!(s.dense.len(), 25);
        assert!(s.read_into("dspark/experts", 96 * BLOB, &mut [0]).is_err());
    }
}
