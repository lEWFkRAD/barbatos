//! CPU sidecar and per-scheduler speculative decode policy. No device work here.
use super::engram::SlotEngramState;
use serde_json::Value;
use sha2::{Digest, Sha256};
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
#[derive(Default, Debug)]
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
    guard: bool,
    off: bool,
    window: Option<usize>,
    pending: Option<(usize, usize)>,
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
    }
    pub fn set_off(&mut self, off: bool) {
        if self.off != off {
            self.reset();
            self.off = off;
        }
    }
    /// Call once per step. Each cap includes remaining context and output limits.
    pub fn n_drafts(&mut self, caps: &[usize], resident: bool, decode_only: bool) -> usize {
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
        let k = match b {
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
        self.committed_per_round = ema(self.committed_per_round, 1. + sum as f64 / b as f64);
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
