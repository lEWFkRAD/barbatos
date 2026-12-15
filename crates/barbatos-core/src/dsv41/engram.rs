//! DeepSeek-V4.1-Flash-1214 Engram runtime core.
//!
//! Pure-Rust (std-only) implementation of:
//! 1. Exact IQ4_NL row dequantization matching Basalt 0.6 `engram_rows.hpp`
//!    (`kvalues_iq4nl`, 18-byte block -> 32 f32 values, 144-byte row -> 256 values).
//! 2. The exact Engram n-gram hash from `kernels/engram_hash.cpp`.
//! 3. Per-slot, prefix-safe Engram token history (`SlotEngramState`) with
//!    commit / rollback / prefix-restore validation. This is the guard against
//!    the llama.cpp #30944 class of cached-prefix corruption.
//! 4. A multi-session async `O_DIRECT` (with automatic buffered `pread`
//!    fallback) row prefetcher supporting batched B = 1..64 sessions, with
//!    dedicated per-layer worker threads so Engram layer 1 (model layer 1)
//!    overlaps layer 0 and Engram layer 2 (model layer 14) overlaps layers 0..13.
//!
//! No external crates are used so this module compiles standalone with
//! `rustc --edition 2021 --test` and drops into `barbatos-core` unchanged.

use std::collections::HashMap;
use std::ffi::CString;
use std::os::raw::{c_char, c_int, c_void};
use std::os::unix::ffi::OsStrExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Longest n-gram accepted by the hash (Basalt limit).
pub const MAX_NGRAM: usize = 9;
/// Fixed Engram n-gram for DeepSeek-V4.1-Flash-1214.
pub const ENGRAM_NGRAM: usize = 4;
/// Number of predecessor tokens carried in `SlotEngramState`.
pub const ENGRAM_PREV_LEN: usize = ENGRAM_NGRAM - 1;
/// Values in one Engram table row (IQ4_NL: 8 blocks of 32).
pub const ENGRAM_ROW_VALUES: usize = 256;
/// Bytes in one IQ4_NL Engram row (8 blocks of 18).
pub const ENGRAM_ROW_BYTES: usize = 144;
/// Maximum sessions in one batched prefetch step.
pub const MAX_BATCH_SESSIONS: usize = 64;
/// Default size of the Layer-1 (Engram slot 0) bounded LRU row cache in MiB.
pub const DEFAULT_ENGRAM_L1_CACHE_MIB: usize = 512;
/// Environment variable overriding the Layer-1 Engram LRU row cache size in
/// MiB (`0` disables this cache).
pub const ENGRAM_L1_CACHE_MIB_ENV: &str = "BARBATOS_DSV41_ENGRAM_L1_CACHE_MIB";
pub const DEFAULT_ENGRAM_L14_CACHE_MIB: usize = 512;
pub const ENGRAM_L14_CACHE_MIB_ENV: &str = "BARBATOS_DSV41_ENGRAM_L14_CACHE_MIB";

pub fn engram_l14_cache_mib_from_env() -> usize {
    std::env::var(ENGRAM_L14_CACHE_MIB_ENV)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(DEFAULT_ENGRAM_L14_CACHE_MIB)
}

/// Parse `BARBATOS_DSV41_ENGRAM_L1_CACHE_MIB` (default 512 MiB).
pub fn engram_l1_cache_mib_from_env() -> usize {
    match std::env::var(ENGRAM_L1_CACHE_MIB_ENV) {
        Ok(v) => v.trim().parse::<usize>().unwrap_or(DEFAULT_ENGRAM_L1_CACHE_MIB),
        Err(_) => DEFAULT_ENGRAM_L1_CACHE_MIB,
    }
}

/// IQ4_NL non-linear codebook, verbatim from Basalt 0.6
/// `include/basalt/artifact/dequant.hpp` (ggml-common.h `kvalues_iq4nl`).
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

// ---------------------------------------------------------------------------
// IQ4_NL dequantization (Basalt 0.6 parity)
// ---------------------------------------------------------------------------

/// Exact IEEE-754 binary16 -> binary32 conversion (including subnormals,
/// infinities and NaN).
pub fn fp16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x3ff) as u32;
    let out: u32 = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            let mut m = mant;
            let mut e: i32 = -14;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            let exp32 = (e + 127) as u32;
            (sign << 31) | (exp32 << 23) | (m << 13)
        }
    } else if exp == 31 {
        if mant == 0 {
            (sign << 31) | (0xff << 23)
        } else {
            (sign << 31) | (0xff << 23) | (mant << 13) | 0x0040_0000
        }
    } else {
        let exp32 = exp + (127 - 15);
        (sign << 31) | (exp32 << 23) | (mant << 13)
    };
    f32::from_bits(out)
}

/// Dequantize one 18-byte IQ4_NL block (2-byte f16 scale + 16 bytes of
/// nibble codes; low nibble is element `j`, high nibble is element `j + 16`)
/// into 32 f32 values. Matches `dequantize_iq4_nl` in Basalt 0.6.
pub fn dequantize_iq4_nl_block(block: &[u8], out: &mut [f32]) {
    debug_assert!(block.len() >= 18);
    debug_assert!(out.len() >= 32);
    let d = fp16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let qs = &block[2..18];
    for j in 0..16 {
        out[j] = d * KVALUES_IQ4NL[(qs[j] & 0x0f) as usize] as f32;
        out[j + 16] = d * KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32;
    }
}

/// Dequantize a packed row (whole IQ4_NL blocks) into `out`.
pub fn dequantize_iq4_nl_row(row: &[u8], out: &mut [f32]) -> Result<(), String> {
    if row.len() % 18 != 0 {
        return Err(format!(
            "IQ4_NL row length {} is not a multiple of 18",
            row.len()
        ));
    }
    let values = (row.len() / 18) * 32;
    if out.len() < values {
        return Err(format!(
            "output slice len {} < required {} values",
            out.len(),
            values
        ));
    }
    for (bi, blk) in row.chunks_exact(18).enumerate() {
        dequantize_iq4_nl_block(blk, &mut out[bi * 32..(bi + 1) * 32]);
    }
    Ok(())
}

/// Convenience: dequantize one 144-byte Engram row to 256 floats.
pub fn dequantize_engram_row_iq4_nl(row: &[u8]) -> Result<[f32; ENGRAM_ROW_VALUES], String> {
    if row.len() != ENGRAM_ROW_BYTES {
        return Err(format!(
            "Engram IQ4_NL row must be {} bytes, got {}",
            ENGRAM_ROW_BYTES,
            row.len()
        ));
    }
    let mut out = [0f32; ENGRAM_ROW_VALUES];
    dequantize_iq4_nl_row(row, &mut out)?;
    Ok(out)
}

/// Bytes per Engram row for the row types supported by Basalt 0.6
/// `engram_rows.hpp`. Returns `None` for unsupported types or non-whole blocks.
pub fn engram_row_bytes(type_id: i32, row_values: usize) -> Option<usize> {
    let (values, bytes) = match type_id {
        13 => (256usize, 176usize), // Q5_K
        14 => (256, 210),           // Q6_K
        20 => (32, 18),             // IQ4_NL
        39 => (32, 17),             // MXFP4
        43 => (32, 33),             // MXFP8
        _ => return None,
    };
    if row_values == 0 || row_values % values != 0 {
        return None;
    }
    Some((row_values / values) * bytes)
}

// ---------------------------------------------------------------------------
// Exact n-gram hash (port of Basalt kernels/engram_hash.cpp)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngramHashParams {
    pub n_gram: usize,
    pub n_head: usize,
    pub pad_token_id: usize,
    /// token id -> compressed id; negative or out of range is "dead".
    pub token_map: Vec<i32>,
    /// `[engram layer][n_gram]`
    pub mult: Vec<u64>,
    /// `[engram layer][n_cols]`
    pub primes: Vec<u64>,
    /// `[engram layer][n_cols]`
    pub offsets: Vec<u64>,
    /// Table rows per Engram layer, for bounds validation.
    pub rows_per_layer: Vec<u64>,
    /// Bytes per table row (144 for IQ4_NL with 256 values).
    pub row_bytes: usize,
}

impl EngramHashParams {
    pub fn n_cols(&self) -> usize {
        self.n_gram.saturating_sub(1) * self.n_head
    }

    pub fn n_layers(&self) -> usize {
        self.rows_per_layer.len()
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.n_gram < 2 || self.n_gram > MAX_NGRAM {
            return Err(format!("n_gram {} out of 2..={}", self.n_gram, MAX_NGRAM));
        }
        if self.n_head == 0 {
            return Err("n_head must be > 0".into());
        }
        let nl = self.n_layers();
        if nl == 0 {
            return Err("no Engram layers".into());
        }
        let cols = self.n_cols();
        if self.mult.len() != nl * self.n_gram {
            return Err(format!(
                "mult len {} != {} * {}",
                self.mult.len(),
                nl,
                self.n_gram
            ));
        }
        if self.primes.len() != nl * cols || self.offsets.len() != nl * cols {
            return Err("primes/offsets length mismatch".into());
        }
        if self.token_map.is_empty() {
            return Err("token_map must not be empty".into());
        }
        if self.pad_token_id >= self.token_map.len() {
            return Err("pad_token_id out of token_map".into());
        }
        let total_rows: u64 = self.rows_per_layer.iter().copied().sum();
        let mut base = 0u64;
        for e in 0..nl {
            let rows = self.rows_per_layer[e];
            for c in 0..cols {
                let i = e * cols + c;
                let pr = self.primes[i];
                if pr == 0 {
                    return Err(format!("zero prime at column {i}"));
                }
                let off = self.offsets[i];
                let global_ok =
                    off >= base && off.checked_add(pr).is_some_and(|x| x <= base + rows);
                let local_ok = off.checked_add(pr).is_some_and(|x| x <= rows);
                if !global_ok && !local_ok {
                    return Err(format!(
                        "head range exceeds table rows at column {i}: off {off} + prime {pr} > rows {rows} (total {total_rows})"
                    ));
                }
            }
            base = base
                .checked_add(rows)
                .ok_or_else(|| "rows_per_layer sum overflow".to_string())?;
        }
        Ok(())
    }

    /// True when `offsets` for Engram layers `e >= 1` are global row indices
    /// into the single concatenated `per_layer_token_embd` table (matching the
    /// real DeepSeek-V4.1-Flash GGUF/BASALTMF format) rather than layer-local.
    pub fn uses_global_offsets(&self) -> bool {
        if self.rows_per_layer.len() < 2 {
            return false;
        }
        let cols = self.n_cols();
        if self.offsets.len() <= cols {
            return false;
        }
        self.offsets[cols] >= self.rows_per_layer[0]
    }

    #[inline]
    fn cid(&self, t: i32) -> i64 {
        if t < 0 || (t as usize) >= self.token_map.len() {
            -1
        } else {
            self.token_map[t as usize] as i64
        }
    }

    /// Exact port of Basalt `engram_hash`.
    ///
    /// `tokens[i]` sits at absolute position `pos0 + i`. `prev` holds the
    /// `n_gram - 1` tokens before `tokens[0]`, oldest first; pass `None` when
    /// `pos0 == 0`. Returns `tokens.len() * n_cols` row ids in column order
    /// `(o - 1) * n_head + h` for shift `o` in `1..n_gram`.
    pub fn row_ids(
        &self,
        e: usize,
        tokens: &[i32],
        pos0: i64,
        prev: Option<&[i32]>,
    ) -> Result<Vec<u64>, String> {
        self.validate()?;
        if e >= self.n_layers() {
            return Err(format!("engram layer slot {e} out of range"));
        }
        let n_gram = self.n_gram;
        let n_prev = n_gram - 1;
        let n_head = self.n_head;
        let cols = self.n_cols();
        if let Some(p) = prev {
            if p.len() != n_prev {
                return Err(format!("prev len {} != {}", p.len(), n_prev));
            }
        }
        if pos0 < 0 {
            return Err("negative pos0".into());
        }
        let pad = self.token_map[self.pad_token_id] as i64;
        let mult = &self.mult[e * n_gram..(e + 1) * n_gram];
        let primes = &self.primes[e * cols..(e + 1) * cols];
        let offsets = &self.offsets[e * cols..(e + 1) * cols];

        let mut out = Vec::with_capacity(tokens.len() * cols);
        let mut toks = vec![0u64; n_gram];
        for (i, &tok) in tokens.iter().enumerate() {
            let c = self.cid(tok);
            let mut blocked = c < 0;
            toks[0] = if blocked { pad as u64 } else { c as u64 };
            for s in 1..n_gram {
                let abs = pos0 + i as i64 - s as i64;
                let c_s: i64 = if abs < 0 {
                    -1
                } else {
                    let j = i as i64 - s as i64;
                    if j >= 0 {
                        self.cid(tokens[j as usize])
                    } else {
                        match prev {
                            Some(p) => {
                                let idx = n_prev as i64 + j;
                                if idx < 0 || idx >= n_prev as i64 {
                                    -1
                                } else {
                                    self.cid(p[idx as usize])
                                }
                            }
                            None => -1,
                        }
                    }
                };
                blocked = blocked || c_s < 0;
                toks[s] = if blocked { pad as u64 } else { c_s as u64 };
            }
            let mut rolling = toks[0].wrapping_mul(mult[0]);
            for o in 1..n_gram {
                rolling ^= toks[o].wrapping_mul(mult[o]);
                for h in 0..n_head {
                    let col = (o - 1) * n_head + h;
                    let pr = primes[col];
                    let r = (if pr == 0 { 0 } else { rolling % pr }) + offsets[col];
                    out.push(r);
                }
            }
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// Prefix-safe per-slot Engram state (llama.cpp #30944 guard)
// ---------------------------------------------------------------------------

/// Per-slot Engram token history for n_gram = 4.
///
/// Invariant: `last[j] == prompt[next_pos - 3 + j]` when the index is >= 0,
/// otherwise 0, where `prompt` is the authoritative token vector of the lane.
/// `last` only changes through `set_from_prefix`, `commit` (accepted tokens
/// only) or `rollback`; it is never reconstructed from KV cache occupancy.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct SlotEngramState {
    pub last: [i32; ENGRAM_PREV_LEN],
    pub next_pos: usize,
}

impl SlotEngramState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.last = [0; ENGRAM_PREV_LEN];
        self.next_pos = 0;
    }

    /// Rebuild the history from an authoritative prompt prefix `prompt[..prefix_len]`.
    pub fn set_from_prefix(&mut self, prompt: &[i32], prefix_len: usize) -> Result<(), String> {
        if prefix_len > prompt.len() {
            return Err(format!(
                "prefix_len {} exceeds prompt len {}",
                prefix_len,
                prompt.len()
            ));
        }
        for j in 0..ENGRAM_PREV_LEN {
            let q = prefix_len as isize - ENGRAM_PREV_LEN as isize + j as isize;
            self.last[j] = if q >= 0 { prompt[q as usize] } else { 0 };
        }
        self.next_pos = prefix_len;
        Ok(())
    }

    /// Append accepted tokens (decode step, verified block prefix, or prefill chunk).
    pub fn commit(&mut self, accepted: &[i32]) -> Result<(), String> {
        if accepted.is_empty() {
            return Ok(());
        }
        let n = accepted.len();
        if n >= ENGRAM_PREV_LEN {
            self.last = [
                accepted[n - 3],
                accepted[n - 2],
                accepted[n - 1],
            ];
        } else if n == 2 {
            self.last = [self.last[2], accepted[0], accepted[1]];
        } else {
            self.last = [self.last[1], self.last[2], accepted[0]];
        }
        self.next_pos = self
            .next_pos
            .checked_add(n)
            .ok_or_else(|| "next_pos overflow".to_string())?;
        Ok(())
    }

    /// Drop everything at or above `to_pos`, recomputing from the prompt.
    pub fn rollback(&mut self, to_pos: usize, prompt: &[i32]) -> Result<(), String> {
        if to_pos > self.next_pos {
            return Err(format!("rollback to {} > next_pos {}", to_pos, self.next_pos));
        }
        self.set_from_prefix(prompt, to_pos)
    }

    /// Verify `last` agrees with the authoritative prompt prefix at `next_pos`.
    pub fn validate_against_prompt(&self, prompt: &[i32]) -> Result<(), String> {
        if self.next_pos > prompt.len() {
            return Err(format!(
                "state next_pos {} exceeds prompt len {}",
                self.next_pos,
                prompt.len()
            ));
        }
        let mut expected = [0i32; ENGRAM_PREV_LEN];
        for j in 0..ENGRAM_PREV_LEN {
            let q = self.next_pos as isize - ENGRAM_PREV_LEN as isize + j as isize;
            expected[j] = if q >= 0 { prompt[q as usize] } else { 0 };
        }
        if expected != self.last {
            return Err(format!(
                "Engram history {:?} disagrees with prompt-derived {:?} at pos {}",
                self.last, expected, self.next_pos
            ));
        }
        Ok(())
    }

    /// Row ids for a block of `tokens` starting exactly at `next_pos`.
    pub fn rows_for_block(
        &self,
        params: &EngramHashParams,
        e: usize,
        tokens: &[i32],
    ) -> Result<Vec<u64>, String> {
        if params.n_gram != ENGRAM_NGRAM {
            return Err(format!(
                "SlotEngramState requires n_gram {}, params have {}",
                ENGRAM_NGRAM, params.n_gram
            ));
        }
        let prev = if self.next_pos == 0 {
            None
        } else {
            Some(self.last.as_slice())
        };
        params.row_ids(e, tokens, self.next_pos as i64, prev)
    }

    /// Hash a block and advance by all of its tokens.
    pub fn hash_and_commit(
        &mut self,
        params: &EngramHashParams,
        e: usize,
        tokens: &[i32],
    ) -> Result<Vec<u64>, String> {
        let rows = self.rows_for_block(params, e, tokens)?;
        self.commit(tokens)?;
        Ok(rows)
    }
}

/// Prefix snapshot carrying the Engram history. `restore` re-derives the state
/// from the prompt at `prefix_len` and requires the re-derived state and tail to
/// match the stored snapshot; any disagreement refuses reuse.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotEngramSnapshot {
    pub prefix_len: usize,
    /// Last `min(3, prefix_len)` tokens of the snapshot prefix, oldest first.
    pub prefix_tail: Vec<i32>,
    pub state: SlotEngramState,
}

impl SlotEngramSnapshot {
    pub fn capture(state: &SlotEngramState, prompt: &[i32]) -> Result<Self, String> {
        let prefix_len = state.next_pos;
        if prefix_len != prompt.len() {
            return Err(format!(
                "state next_pos {} != prompt len {}",
                prefix_len,
                prompt.len()
            ));
        }
        state.validate_against_prompt(prompt)?;
        let take = ENGRAM_PREV_LEN.min(prefix_len);
        let tail = prompt[prefix_len - take..].to_vec();
        Ok(Self {
            prefix_len,
            prefix_tail: tail,
            state: state.clone(),
        })
    }

    pub fn restore(&self, prompt: &[i32]) -> Result<SlotEngramState, String> {
        if prompt.len() < self.prefix_len {
            return Err(format!(
                "prompt len {} < snapshot prefix_len {}",
                prompt.len(),
                self.prefix_len
            ));
        }
        let tail_len = self.prefix_tail.len();
        let end = self.prefix_len;
        if end < tail_len || prompt[end - tail_len..end] != self.prefix_tail[..] {
            return Err(
                "prompt prefix tail differs from snapshot: refusing stale Engram history".into(),
            );
        }
        let mut st = SlotEngramState::new();
        st.set_from_prefix(prompt, self.prefix_len)?;
        if st != self.state {
            return Err("re-derived Engram history differs from snapshot state".into());
        }
        Ok(st)
    }
}

// ---------------------------------------------------------------------------
// Low-level O_DIRECT / pread file access
// ---------------------------------------------------------------------------

const O_RDONLY: c_int = 0;
const O_DIRECT: c_int = 0o40000; // 16384 on Linux
const O_CLOEXEC: c_int = 0o2000000; // 524288 on Linux
const EINTR: i32 = 4;

extern "C" {
    fn open(path: *const c_char, flags: c_int, ...) -> c_int;
    fn pread(fd: c_int, buf: *mut c_void, count: usize, offset: i64) -> isize;
    fn close(fd: c_int) -> c_int;
    fn posix_memalign(memptr: *mut *mut c_void, alignment: usize, size: usize) -> c_int;
    fn free(ptr: *mut c_void);
}

#[inline]
fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

/// Sector-aligned heap buffer for `O_DIRECT` bounce reads.
struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
    _align: usize,
}

// Exclusive ownership of the allocation; safe to move across worker threads.
unsafe impl Send for AlignedBuf {}

impl AlignedBuf {
    fn new(len: usize, align: usize) -> Result<Self, String> {
        let align = align.max(std::mem::size_of::<usize>());
        debug_assert!(align.is_power_of_two());
        let mut p: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { posix_memalign(&mut p, align, len.max(1)) };
        if rc != 0 || p.is_null() {
            return Err(format!(
                "posix_memalign({}, {}) failed: rc={}",
                align, len, rc
            ));
        }
        Ok(Self {
            ptr: p as *mut u8,
            len,
            _align: align,
        })
    }

    fn len(&self) -> usize {
        self.len
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        unsafe { free(self.ptr as *mut c_void) };
    }
}

fn pread_full_fd(fd: c_int, buf: &mut [u8], offset: u64) -> Result<(), std::io::Error> {
    let mut done = 0usize;
    while done < buf.len() {
        let n = unsafe {
            pread(
                fd,
                buf[done..].as_mut_ptr() as *mut c_void,
                buf.len() - done,
                (offset + done as u64) as i64,
            )
        };
        if n < 0 {
            let e = std::io::Error::last_os_error();
            if e.raw_os_error() == Some(EINTR) {
                continue;
            }
            return Err(e);
        }
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "short read at EOF",
            ));
        }
        done += n as usize;
    }
    Ok(())
}

struct EngramFd {
    fd: c_int,
    direct: bool,
    file_len: u64,
}

impl Drop for EngramFd {
    fn drop(&mut self) {
        unsafe {
            close(self.fd);
        }
    }
}

impl EngramFd {
    fn pread_full(&self, buf: &mut [u8], offset: u64) -> Result<(), String> {
        pread_full_fd(self.fd, buf, offset).map_err(|e| {
            format!(
                "pread offset {offset} len {}: {e}",
                buf.len()
            )
        })
    }
}

fn probe_direct(fd: c_int, sector: usize, file_len: u64) -> bool {
    if file_len < sector as u64 || file_len % sector as u64 != 0 {
        return false;
    }
    let mut buf = match AlignedBuf::new(sector, sector.max(4096)) {
        Ok(b) => b,
        Err(_) => return false,
    };
    let slice = &mut buf.as_mut_slice()[..sector];
    pread_full_fd(fd, slice, 0).is_ok()
}

fn open_engram_fd(
    path: &PathBuf,
    prefer_direct: bool,
    sector: usize,
) -> Result<(EngramFd, Option<String>), String> {
    let cpath = CString::new(path.as_os_str().as_bytes())
        .map_err(|_| format!("path contains NUL: {}", path.display()))?;
    let file_len = std::fs::metadata(path)
        .map_err(|e| format!("stat {}: {e}", path.display()))?
        .len();
    let mut fallback_reason = None;

    if prefer_direct {
        let fd = unsafe { open(cpath.as_ptr(), O_RDONLY | O_DIRECT | O_CLOEXEC, 0o644) };
        if fd >= 0 {
            if probe_direct(fd, sector, file_len) {
                return Ok((
                    EngramFd {
                        fd,
                        direct: true,
                        file_len,
                    },
                    None,
                ));
            }
            unsafe {
                close(fd);
            }
            fallback_reason = Some(format!(
                "O_DIRECT probe failed (sector {}, file_len {})",
                sector, file_len
            ));
        } else {
            fallback_reason = Some(format!(
                "open(O_DIRECT) failed: {}",
                std::io::Error::last_os_error()
            ));
        }
    }

    let fd = unsafe { open(cpath.as_ptr(), O_RDONLY | O_CLOEXEC, 0o644) };
    if fd < 0 {
        return Err(format!(
            "open {}: {}",
            path.display(),
            std::io::Error::last_os_error()
        ));
    }
    Ok((
        EngramFd {
            fd,
            direct: false,
            file_len,
        },
        fallback_reason,
    ))
}

// ---------------------------------------------------------------------------
// Multi-session async prefetcher
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct EngramPrefetcherConfig {
    pub path: PathBuf,
    /// Absolute file offset of each Engram layer's table (same order as
    /// `EngramHashParams::rows_per_layer`).
    pub layer_file_offsets: Vec<u64>,
    /// Logical sector size: 512 or 4096.
    pub sector_bytes: usize,
    /// Try `O_DIRECT` first; automatically falls back to buffered `pread`.
    pub prefer_direct: bool,
    /// Dedicated IO worker threads per Engram layer (1..=8).
    pub workers_per_layer: usize,
    /// Number of sector-aligned bounce buffers per worker (1..=64).
    pub bounce_slots: usize,
    /// Bounded dynamic LRU row cache size in MiB for Engram Layer 1 (slot 0).
    /// Defaults to `BARBATOS_DSV41_ENGRAM_L1_CACHE_MIB` or 512 MiB; `0`
    /// disables this cache.
    pub l1_cache_mib: usize,
    /// Independent Layer 14 budget in MiB; zero disables it.
    pub l14_cache_mib: usize,
    /// Optional explicit row-count cap for the Layer-1 cache (overrides the
    /// MiB-derived capacity when set). Intended for tuning/tests.
    pub l1_cache_max_rows: Option<usize>,
}

impl EngramPrefetcherConfig {
    pub fn new(path: PathBuf, layer_file_offsets: Vec<u64>) -> Self {
        Self {
            path,
            layer_file_offsets,
            sector_bytes: 512,
            prefer_direct: true,
            workers_per_layer: 2,
            bounce_slots: 4,
            l1_cache_mib: engram_l1_cache_mib_from_env(),
            l14_cache_mib: engram_l14_cache_mib_from_env(),
            l1_cache_max_rows: None,
        }
    }

    pub fn with_l14_cache_mib(mut self, mib: usize) -> Self {
        self.l14_cache_mib = mib;
        self
    }

    /// Override the Layer-1 cache size in MiB (`0` disables it).
    pub fn with_l1_cache_mib(mut self, mib: usize) -> Self {
        self.l1_cache_mib = mib;
        self
    }

    pub fn validate(&self, n_layers: usize) -> Result<(), String> {
        if self.layer_file_offsets.len() != n_layers {
            return Err(format!(
                "layer_file_offsets len {} != n_layers {}",
                self.layer_file_offsets.len(),
                n_layers
            ));
        }
        if self.sector_bytes != 512 && self.sector_bytes != 4096 {
            return Err(format!(
                "sector_bytes must be 512 or 4096, got {}",
                self.sector_bytes
            ));
        }
        if self.workers_per_layer == 0 || self.workers_per_layer > 8 {
            return Err(format!(
                "workers_per_layer {} out of 1..=8",
                self.workers_per_layer
            ));
        }
        if self.bounce_slots == 0 || self.bounce_slots > 64 {
            return Err(format!("bounce_slots {} out of 1..=64", self.bounce_slots));
        }
        Ok(())
    }
}

#[derive(Debug, Default)]
pub struct PrefetchStats {
    pub rows_requested: AtomicU64,
    pub rows_read: AtomicU64,
    pub bytes_read: AtomicU64,
    pub physical_bytes_read: AtomicU64,
    pub direct_rows: AtomicU64,
    pub buffered_rows: AtomicU64,
    pub layer_jobs: AtomicU64,
    pub errors: AtomicU64,
    pub l1_cache_hits: AtomicU64,
    pub l1_cache_misses: AtomicU64,
    pub l14_cache_hits: AtomicU64,
    pub l14_cache_misses: AtomicU64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefetchStatsSnapshot {
    pub rows_requested: u64,
    pub rows_read: u64,
    pub bytes_read: u64,
    pub physical_bytes_read: u64,
    pub direct_rows: u64,
    pub buffered_rows: u64,
    pub layer_jobs: u64,
    pub errors: u64,
}

impl PrefetchStats {
    fn snapshot(&self) -> PrefetchStatsSnapshot {
        PrefetchStatsSnapshot {
            rows_requested: self.rows_requested.load(Ordering::Relaxed),
            rows_read: self.rows_read.load(Ordering::Relaxed),
            bytes_read: self.bytes_read.load(Ordering::Relaxed),
            physical_bytes_read: self.physical_bytes_read.load(Ordering::Relaxed),
            direct_rows: self.direct_rows.load(Ordering::Relaxed),
            buffered_rows: self.buffered_rows.load(Ordering::Relaxed),
            layer_jobs: self.layer_jobs.load(Ordering::Relaxed),
            errors: self.errors.load(Ordering::Relaxed),
        }
    }

    fn engram_snapshot(&self) -> EngramPrefetchStats {
        EngramPrefetchStats {
            rows_requested: self.rows_requested.load(Ordering::Relaxed),
            rows_read: self.rows_read.load(Ordering::Relaxed),
            bytes_read: self.bytes_read.load(Ordering::Relaxed),
            physical_bytes_read: self.physical_bytes_read.load(Ordering::Relaxed),
            direct_rows: self.direct_rows.load(Ordering::Relaxed),
            buffered_rows: self.buffered_rows.load(Ordering::Relaxed),
            layer_jobs: self.layer_jobs.load(Ordering::Relaxed),
            errors: self.errors.load(Ordering::Relaxed),
            l1_cache_hits: self.l1_cache_hits.load(Ordering::Relaxed),
            l1_cache_misses: self.l1_cache_misses.load(Ordering::Relaxed),
            l14_cache_hits: self.l14_cache_hits.load(Ordering::Relaxed),
            l14_cache_misses: self.l14_cache_misses.load(Ordering::Relaxed),
        }
    }
}

/// Engram prefetch stats including the Layer-1 LRU cache counters.
/// Kept separate from [`PrefetchStatsSnapshot`] so existing callers stay
/// source-compatible.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngramPrefetchStats {
    pub rows_requested: u64,
    pub rows_read: u64,
    pub bytes_read: u64,
    pub physical_bytes_read: u64,
    pub direct_rows: u64,
    pub buffered_rows: u64,
    pub layer_jobs: u64,
    pub errors: u64,
    pub l1_cache_hits: u64,
    pub l1_cache_misses: u64,
    pub l14_cache_hits: u64,
    pub l14_cache_misses: u64,
}

/// One session's contribution to a batched prefetch step.
#[derive(Clone, Debug)]
pub struct SessionStep {
    pub session_id: usize,
    /// Tokens for this step (decode: 1 token; verify: k tokens; prefill: chunk).
    pub tokens: Vec<i32>,
    /// Absolute position of `tokens[0]`.
    pub pos0: i64,
    /// `n_gram - 1` predecessor tokens before `pos0` (None at pos 0).
    pub prev: Option<[i32; ENGRAM_PREV_LEN]>,
}

impl SessionStep {
    pub fn from_state(session_id: usize, state: &SlotEngramState, tokens: &[i32]) -> Self {
        Self {
            session_id,
            tokens: tokens.to_vec(),
            pos0: state.next_pos as i64,
            prev: if state.next_pos == 0 {
                None
            } else {
                Some(state.last)
            },
        }
    }

    pub fn decode(session_id: usize, token: i32, state: &SlotEngramState) -> Self {
        Self::from_state(session_id, state, &[token])
    }
}

#[derive(Debug)]
struct ChunkResult {
    start_row: usize,
    data: Vec<u8>,
    /// `true` when the chunk was read from NVMe and should be inserted into
    /// its layer's cache; `false` when the chunk is already a cache hit.
    cache_insert: bool,
}

#[derive(Debug)]
struct RowChunkJob {
    start_row: usize,
    rows: Vec<u64>,
    result_tx: Sender<Result<ChunkResult, String>>,
}

/// Bounded dynamic LRU row cache (O(1) lookup/insert/evict, std-only).
///
/// Each layer has its own row ID namespace and eviction budget.
struct LruNode {
    row_id: u64,
    data: Vec<u8>,
    prev: Option<usize>,
    next: Option<usize>,
}

struct LruRowCache {
    capacity_rows: usize,
    row_bytes: usize,
    map: HashMap<u64, usize>,
    nodes: Vec<LruNode>,
    free: Vec<usize>,
    head: Option<usize>,
    tail: Option<usize>,
}

impl LruRowCache {
    fn new(capacity_rows: usize, row_bytes: usize) -> Self {
        Self {
            capacity_rows,
            row_bytes,
            map: HashMap::new(),
            nodes: Vec::new(),
            free: Vec::new(),
            head: None,
            tail: None,
        }
    }

    fn capacity_rows(&self) -> usize {
        self.capacity_rows
    }

    fn len(&self) -> usize {
        self.map.len()
    }

    fn contains(&self, row_id: u64) -> bool {
        self.map.contains_key(&row_id)
    }

    fn get(&mut self, row_id: u64) -> Option<&[u8]> {
        let idx = *self.map.get(&row_id)?;
        self.move_to_front(idx);
        Some(&self.nodes[idx].data)
    }

    fn put(&mut self, row_id: u64, data: Vec<u8>) {
        if self.capacity_rows == 0 || self.row_bytes == 0 {
            return;
        }
        if let Some(&idx) = self.map.get(&row_id) {
            self.nodes[idx].data = data;
            self.move_to_front(idx);
            return;
        }
        while self.map.len() >= self.capacity_rows {
            if !self.evict_tail() {
                break;
            }
        }
        let node = LruNode {
            row_id,
            data,
            prev: None,
            next: self.head,
        };
        let idx = if let Some(i) = self.free.pop() {
            self.nodes[i] = node;
            i
        } else {
            self.nodes.push(node);
            self.nodes.len() - 1
        };
        if let Some(h) = self.head {
            self.nodes[h].prev = Some(idx);
        } else {
            self.tail = Some(idx);
        }
        self.head = Some(idx);
        self.map.insert(row_id, idx);
    }

    fn move_to_front(&mut self, idx: usize) {
        if self.head == Some(idx) {
            return;
        }
        let prev = self.nodes[idx].prev;
        let next = self.nodes[idx].next;
        if let Some(p) = prev {
            self.nodes[p].next = next;
        }
        if let Some(n) = next {
            self.nodes[n].prev = prev;
        }
        if self.tail == Some(idx) {
            self.tail = prev;
        }
        self.nodes[idx].prev = None;
        self.nodes[idx].next = self.head;
        if let Some(h) = self.head {
            self.nodes[h].prev = Some(idx);
        }
        self.head = Some(idx);
        if self.tail.is_none() {
            self.tail = Some(idx);
        }
    }

    fn evict_tail(&mut self) -> bool {
        let idx = match self.tail {
            Some(i) => i,
            None => return false,
        };
        let prev = self.nodes[idx].prev;
        self.tail = prev;
        if let Some(p) = prev {
            self.nodes[p].next = None;
        } else {
            self.head = None;
        }
        let row_id = self.nodes[idx].row_id;
        self.map.remove(&row_id);
        self.nodes[idx].data = Vec::new();
        self.nodes[idx].prev = None;
        self.nodes[idx].next = None;
        self.free.push(idx);
        true
    }
}

/// Collected rows for one Engram layer. Rows are laid out in canonical
/// `(session, token, column)` order, each `row_bytes` wide.
#[derive(Clone, Debug)]
pub struct LayerOutput {
    pub layer_slot: usize,
    pub rows: Vec<u64>,
    pub row_bytes: usize,
    pub packed: Vec<u8>,
}

impl LayerOutput {
    pub fn row_count(&self) -> usize {
        self.rows.len()
    }

    pub fn row(&self, row_index: usize) -> &[u8] {
        let off = row_index * self.row_bytes;
        &self.packed[off..off + self.row_bytes]
    }
}

struct LayerPending {
    rx: Receiver<Result<ChunkResult, String>>,
    expected_chunks: usize,
    rows: Vec<u64>,
    layer_slot: usize,
}

/// Ticket returned by `issue_batch`. Each Engram layer can be collected
/// independently so model layer 1 can consume its rows while model layer 14's
/// rows are still in flight.
pub struct PrefetchTicket {
    request_id: u64,
    row_bytes: usize,
    pending: Vec<Option<LayerPending>>,
    l1_cache: Option<Arc<Mutex<LruRowCache>>>,
    l14_cache: Option<Arc<Mutex<LruRowCache>>>,
}

impl PrefetchTicket {
    pub fn request_id(&self) -> u64 {
        self.request_id
    }

    pub fn layer_count(&self) -> usize {
        self.pending.len()
    }

    pub fn row_count(&self, layer_slot: usize) -> Option<usize> {
        self.pending
            .get(layer_slot)
            .and_then(|p| p.as_ref().map(|p| p.rows.len()))
    }

    /// Wait only for one Engram layer's rows. Subsequent calls for the same
    /// layer return an error (already collected).
    pub fn wait_layer(&mut self, layer_slot: usize) -> Result<LayerOutput, String> {
        let pending = self
            .pending
            .get_mut(layer_slot)
            .ok_or_else(|| format!("layer slot {layer_slot} out of range"))?
            .take()
            .ok_or_else(|| format!("layer slot {layer_slot} already collected"))?;
        let mut packed = vec![0u8; pending.rows.len() * self.row_bytes];
        let mut received = 0usize;
        while received < pending.expected_chunks {
            match pending.rx.recv() {
                Ok(Ok(chunk)) => {
                    let off = chunk.start_row * self.row_bytes;
                    if off + chunk.data.len() > packed.len() {
                        return Err(format!(
                            "worker returned out-of-bounds chunk: start {} len {} > {}",
                            chunk.start_row,
                            chunk.data.len(),
                            packed.len()
                        ));
                    }
                    if chunk.cache_insert {
                        let cache = match pending.layer_slot {
                            0 => self.l1_cache.as_ref(),
                            1 => self.l14_cache.as_ref(),
                            _ => None,
                        };
                        if let Some(cache) = cache {
                            if self.row_bytes > 0 && chunk.data.len() % self.row_bytes == 0 {
                                let count = chunk.data.len() / self.row_bytes;
                                let mut c = cache.lock().unwrap_or_else(|e| e.into_inner());
                                for k in 0..count {
                                    if let Some(&row_id) = pending.rows.get(chunk.start_row + k) {
                                        let row = &chunk.data
                                            [k * self.row_bytes..(k + 1) * self.row_bytes];
                                        c.put(row_id, row.to_vec());
                                    }
                                }
                            }
                        }
                    }
                    packed[off..off + chunk.data.len()].copy_from_slice(&chunk.data);
                    received += 1;
                }
                Ok(Err(e)) => return Err(e),
                Err(e) => {
                    return Err(format!(
                        "engram layer {layer_slot} worker channel closed: {e}"
                    ))
                }
            }
        }
        Ok(LayerOutput {
            layer_slot: pending.layer_slot,
            rows: pending.rows,
            row_bytes: self.row_bytes,
            packed,
        })
    }

    pub fn wait_all(mut self) -> Result<Vec<LayerOutput>, String> {
        let n = self.pending.len();
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(self.wait_layer(i)?);
        }
        Ok(out)
    }
}

/// Multi-session async Engram prefetcher.
///
/// One dedicated worker pool per Engram layer reads rows via `O_DIRECT`
/// (sector-aligned bounce buffers) or buffered `pread`. Batched steps accept
/// B = 1..=64 sessions and produce `48 * B` rows across the two Engram layers
/// (`24 * B` per layer).
pub struct EngramPrefetcher {
    params: EngramHashParams,
    config: EngramPrefetcherConfig,
    fd: Arc<EngramFd>,
    direct: bool,
    fallback_reason: Option<String>,
    layer_txs: Vec<Sender<RowChunkJob>>,
    worker_handles: Vec<std::thread::JoinHandle<()>>,
    stats: Arc<PrefetchStats>,
    next_request: AtomicU64,
    l1_cache: Option<Arc<Mutex<LruRowCache>>>,
    l14_cache: Option<Arc<Mutex<LruRowCache>>>,
}

impl EngramPrefetcher {
    pub fn open(
        params: EngramHashParams,
        config: EngramPrefetcherConfig,
    ) -> Result<Self, String> {
        params.validate()?;
        config.validate(params.n_layers())?;
        let row_bytes = params.row_bytes;
        if row_bytes == 0 {
            return Err("row_bytes must be > 0".into());
        }
        let (fd, fallback_reason) =
            open_engram_fd(&config.path, config.prefer_direct, config.sector_bytes)?;
        let direct = fd.direct;
        let fd = Arc::new(fd);
        let stats = Arc::new(PrefetchStats::default());
        let n_layers = params.n_layers();
        let l1_capacity_rows = if config.l1_cache_mib == 0 || n_layers == 0 {
            0
        } else if let Some(rows) = config.l1_cache_max_rows {
            rows
        } else {
            (config.l1_cache_mib.saturating_mul(1024 * 1024)) / row_bytes
        };
        let l1_cache = if l1_capacity_rows > 0 {
            Some(Arc::new(Mutex::new(LruRowCache::new(
                l1_capacity_rows,
                row_bytes,
            ))))
        } else {
            None
        };

        let l14_rows = config.l14_cache_mib.saturating_mul(1024 * 1024) / row_bytes;
        let l14_cache = (n_layers > 1 && l14_rows > 0)
            .then(|| Arc::new(Mutex::new(LruRowCache::new(l14_rows, row_bytes))));
        let mut layer_txs = Vec::with_capacity(n_layers);
        let mut worker_handles = Vec::new();
        for layer_slot in 0..n_layers {
            let (tx, rx) = mpsc::channel::<RowChunkJob>();
            let rx = Arc::new(Mutex::new(rx));
            let layer_offset = config.layer_file_offsets[layer_slot];
            let bounce_len = align_up(row_bytes + config.sector_bytes, config.sector_bytes)
                .max(config.sector_bytes);
            for worker_idx in 0..config.workers_per_layer {
                let rx = Arc::clone(&rx);
                let fd = Arc::clone(&fd);
                let stats = Arc::clone(&stats);
                let sector = config.sector_bytes;
                let bounce_slots = config.bounce_slots;
                let mut bounces = Vec::with_capacity(bounce_slots);
                for _ in 0..bounce_slots {
                    bounces.push(AlignedBuf::new(
                        bounce_len,
                        sector.max(4096),
                    )?);
                }
                let name = format!("dsv41-engram-l{layer_slot}-w{worker_idx}");
                let thread_name = name.clone();
                let handle = std::thread::Builder::new()
                    .name(thread_name)
                    .spawn(move || {
                        loop {
                            let job = {
                                let guard = rx.lock().unwrap_or_else(|e| e.into_inner());
                                guard.recv()
                            };
                            let job = match job {
                                Ok(j) => j,
                                Err(_) => break,
                            };
                            stats.layer_jobs.fetch_add(1, Ordering::Relaxed);
                            let res = read_rows_chunk(
                                &fd,
                                layer_offset,
                                &job.rows,
                                row_bytes,
                                sector,
                                &mut bounces,
                                &stats,
                            );
                            if res.is_err() {
                                stats.errors.fetch_add(1, Ordering::Relaxed);
                            }
                            let _ = job
                                .result_tx
                                .send(res.map(|data| ChunkResult {
                                    start_row: job.start_row,
                                    data,
                                    cache_insert: true,
                                }));
                        }
                    })
                    .map_err(|e| format!("spawn engram worker {name}: {e}"))?;
                worker_handles.push(handle);
            }
            layer_txs.push(tx);
        }

        Ok(Self {
            params,
            config,
            fd,
            direct,
            fallback_reason,
            layer_txs,
            worker_handles,
            stats,
            next_request: AtomicU64::new(1),
            l1_cache,
            l14_cache,
        })
    }

    pub fn params(&self) -> &EngramHashParams {
        &self.params
    }

    pub fn is_direct(&self) -> bool {
        self.direct
    }

    pub fn fallback_reason(&self) -> Option<&str> {
        self.fallback_reason.as_deref()
    }

    pub fn sector_bytes(&self) -> usize {
        self.config.sector_bytes
    }

    pub fn workers_per_layer(&self) -> usize {
        self.config.workers_per_layer
    }

    pub fn stats(&self) -> PrefetchStatsSnapshot {
        self.stats.snapshot()
    }

    /// Extended stats including Layer-1 LRU cache hit/miss counters.
    pub fn engram_stats(&self) -> EngramPrefetchStats {
        self.stats.engram_snapshot()
    }

    pub fn l1_cache_enabled(&self) -> bool {
        self.l1_cache.is_some()
    }

    pub fn l1_cache_capacity_rows(&self) -> usize {
        self.l1_cache
            .as_ref()
            .map(|c| c.lock().unwrap_or_else(|e| e.into_inner()).capacity_rows())
            .unwrap_or(0)
    }

    pub fn l1_cache_entries(&self) -> usize {
        self.l1_cache
            .as_ref()
            .map(|c| c.lock().unwrap_or_else(|e| e.into_inner()).len())
            .unwrap_or(0)
    }

    /// Compute row ids for every Engram layer for a batched step of B = 1..=64
    /// sessions and dispatch async reads to the dedicated per-layer workers.
    pub fn issue_batch(&self, sessions: &[SessionStep]) -> Result<PrefetchTicket, String> {
        if sessions.is_empty() {
            return Err("issue_batch requires at least 1 session".into());
        }
        if sessions.len() > MAX_BATCH_SESSIONS {
            return Err(format!(
                "issue_batch supports at most {} sessions, got {}",
                MAX_BATCH_SESSIONS,
                sessions.len()
            ));
        }
        for s in sessions {
            if s.tokens.is_empty() {
                return Err(format!(
                    "session {} has an empty token block",
                    s.session_id
                ));
            }
        }
        let n_layers = self.params.n_layers();
        let mut per_layer_rows: Vec<Vec<u64>> = Vec::with_capacity(n_layers);
        let mut total_rows = 0u64;
        for e in 0..n_layers {
            let mut rows = Vec::new();
            for s in sessions {
                let prev = s.prev.as_ref().map(|p| p.as_slice());
                let r = self
                    .params
                    .row_ids(e, &s.tokens, s.pos0, prev)?;
                rows.extend_from_slice(&r);
            }
            total_rows += rows.len() as u64;
            per_layer_rows.push(rows);
        }
        self.stats
            .rows_requested
            .fetch_add(total_rows, Ordering::Relaxed);

        let request_id = self.next_request.fetch_add(1, Ordering::Relaxed);
        let mut pending = Vec::with_capacity(n_layers);
        // Dispatch in layer order: Layer-1 (slot 0) cache misses are queued
        // before Layer-14 (slot 1) NVMe reads so the tight 0.3 ms Layer-1
        // deadline wins the disk queue.
        for (layer_slot, rows) in per_layer_rows.into_iter().enumerate() {
            let (tx, rx) = mpsc::channel::<Result<ChunkResult, String>>();
            let n = rows.len();
            let mut expected_chunks = 0usize;
            if n > 0 {
                let mut job_runs: Vec<(usize, Vec<u64>)> = Vec::new();
                let cache = match layer_slot {
                    0 => self.l1_cache.as_ref(),
                    1 => self.l14_cache.as_ref(),
                    _ => None,
                };
                if let Some(cache) = cache {
                    let mut hits = 0u64;
                    let mut misses = 0u64;
                    {
                        let mut c = cache.lock().unwrap_or_else(|e| e.into_inner());
                        let mut i = 0usize;
                        while i < n {
                            let first = c.get(rows[i]).map(|d| d.to_vec());
                            if let Some(first) = first {
                                let start = i;
                                let mut data = first;
                                i += 1;
                                while i < n {
                                    let next = c.get(rows[i]).map(|d| d.to_vec());
                                    match next {
                                        Some(d) => {
                                            data.extend_from_slice(&d);
                                            i += 1;
                                        }
                                        None => break,
                                    }
                                }
                                hits += (i - start) as u64;
                                tx.send(Ok(ChunkResult {
                                    start_row: start,
                                    data,
                                    cache_insert: false,
                                }))
                                .map_err(|e| {
                                    format!(
                                        "dispatch cached engram layer {layer_slot}: {e}"
                                    )
                                })?;
                                expected_chunks += 1;
                            } else {
                                let start = i;
                                let mut run = Vec::new();
                                run.push(rows[i]);
                                i += 1;
                                while i < n && !c.contains(rows[i]) {
                                    run.push(rows[i]);
                                    i += 1;
                                }
                                misses += run.len() as u64;
                                job_runs.push((start, run));
                            }
                        }
                    }
                    let (hit_count, miss_count) = if layer_slot == 0 {
                        (&self.stats.l1_cache_hits, &self.stats.l1_cache_misses)
                    } else {
                        (&self.stats.l14_cache_hits, &self.stats.l14_cache_misses)
                    };
                    hit_count.fetch_add(hits, Ordering::Relaxed);
                    miss_count.fetch_add(misses, Ordering::Relaxed);
                } else {
                    job_runs.push((0, rows.clone()));
                }
                if !job_runs.is_empty() {
                    let total_jobs: usize = job_runs.iter().map(|(_, r)| r.len()).sum();
                    let workers = self.config.workers_per_layer.min(total_jobs).max(1);
                    let chunk_size = (total_jobs + workers - 1) / workers;
                    for (run_start, run) in job_runs {
                        let mut off = 0usize;
                        while off < run.len() {
                            let end = (off + chunk_size).min(run.len());
                            let job = RowChunkJob {
                                start_row: run_start + off,
                                rows: run[off..end].to_vec(),
                                result_tx: tx.clone(),
                            };
                            self.layer_txs[layer_slot]
                                .send(job)
                                .map_err(|e| {
                                    format!("dispatch to engram layer {layer_slot}: {e}")
                                })?;
                            expected_chunks += 1;
                            off = end;
                        }
                    }
                }
            }
            drop(tx);
            pending.push(Some(LayerPending {
                rx,
                expected_chunks,
                rows,
                layer_slot,
            }));
        }
        Ok(PrefetchTicket {
            request_id,
            row_bytes: self.params.row_bytes,
            pending,
            l1_cache: self.l1_cache.clone(),
            l14_cache: self.l14_cache.clone(),
        })
    }

    /// Convenience: issue a batch and block for all layers.
    pub fn gather_batch(&self, sessions: &[SessionStep]) -> Result<Vec<LayerOutput>, String> {
        let ticket = self.issue_batch(sessions)?;
        ticket.wait_all()
    }
}

impl Drop for EngramPrefetcher {
    fn drop(&mut self) {
        self.layer_txs.clear();
        for h in self.worker_handles.drain(..) {
            let _ = h.join();
        }
    }
}

fn read_rows_chunk(
    fd: &EngramFd,
    layer_offset: u64,
    rows: &[u64],
    row_bytes: usize,
    sector: usize,
    bounces: &mut [AlignedBuf],
    stats: &PrefetchStats,
) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(rows.len() * row_bytes);
    for (i, &row_id) in rows.iter().enumerate() {
        let rel = row_id
            .checked_mul(row_bytes as u64)
            .ok_or_else(|| format!("row {row_id} * {row_bytes} overflow"))?;
        let byte = layer_offset
            .checked_add(rel)
            .ok_or_else(|| format!("row {row_id} offset overflow"))?;
        let end = byte
            .checked_add(row_bytes as u64)
            .ok_or_else(|| format!("row {row_id} end overflow"))?;
        if end > fd.file_len {
            return Err(format!(
                "engram row {row_id} out of range: offset {byte} + {row_bytes} > file len {}",
                fd.file_len
            ));
        }
        let bi = i % bounces.len();
        if fd.direct {
            let aligned = byte & !((sector as u64) - 1);
            let delta = (byte - aligned) as usize;
            let read_len = align_up(delta + row_bytes, sector);
            let buf = &mut bounces[bi].as_mut_slice()[..read_len];
            fd.pread_full(buf, aligned)?;
            out.extend_from_slice(&buf[delta..delta + row_bytes]);
            stats.direct_rows.fetch_add(1, Ordering::Relaxed);
            stats
                .physical_bytes_read
                .fetch_add(read_len as u64, Ordering::Relaxed);
        } else {
            let buf = &mut bounces[bi].as_mut_slice()[..row_bytes];
            fd.pread_full(buf, byte)?;
            out.extend_from_slice(buf);
            stats.buffered_rows.fetch_add(1, Ordering::Relaxed);
            stats
                .physical_bytes_read
                .fetch_add(row_bytes as u64, Ordering::Relaxed);
        }
        stats.rows_read.fetch_add(1, Ordering::Relaxed);
        stats
            .bytes_read
            .fetch_add(row_bytes as u64, Ordering::Relaxed);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;
    use std::io::Write;
    use std::os::unix::fs::FileExt;
    use std::path::Path;
    use std::sync::atomic::AtomicU64 as TestAtomicU64;

    static TMP_SEQ: TestAtomicU64 = TestAtomicU64::new(0);

    fn test_tmp_dir(tag: &str) -> PathBuf {
        let base = if Path::new("/home/jeffrey-watts/.hermes/cache/scratch").is_dir() {
            PathBuf::from("/home/jeffrey-watts/.hermes/cache/scratch")
        } else {
            std::env::temp_dir()
        };
        let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = base.join(format!(
            "dsv41-engram-test-{}-{}-{}",
            std::process::id(),
            tag,
            n
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn small_params() -> EngramHashParams {
        EngramHashParams {
            n_gram: 4,
            n_head: 2,
            pad_token_id: 0,
            token_map: vec![10, 11, 12, 13, 14, 15],
            mult: vec![3, 5, 7, 11],
            primes: vec![101, 103, 107, 109, 113, 127],
            offsets: vec![0, 1000, 2000, 3000, 4000, 5000],
            rows_per_layer: vec![6000],
            row_bytes: 144,
        }
    }

    /// Two-layer params with 24 columns (n_head = 8) and small tables.
    fn multi_layer_params(rows: u64) -> EngramHashParams {
        let n_head = 8usize;
        let n_cols = 3 * n_head;
        let mut primes = Vec::with_capacity(2 * n_cols);
        let mut offsets = Vec::with_capacity(2 * n_cols);
        for layer in 0..2 {
            for col in 0..n_cols {
                primes.push(700 + col as u64 * 2 + layer as u64);
                offsets.push(col as u64 * 800);
            }
        }
        let mult = vec![
            0x9e37_79b1u64,
            0x85eb_ca6bu64,
            0xc2b2_ae35u64,
            0x27d4_eb2fu64,
            0x1656_67b1u64,
            0x9e37_79b9u64,
            0x85eb_ca77u64,
            0xc2b2_ae3du64,
        ];
        EngramHashParams {
            n_gram: 4,
            n_head,
            pad_token_id: 2,
            token_map: (0..256).map(|t| t as i32 + 10).collect(),
            mult,
            primes,
            offsets,
            rows_per_layer: vec![rows, rows],
            row_bytes: ENGRAM_ROW_BYTES,
        }
    }

    fn fp16_bits_from_f32(v: f32) -> u16 {
        // Test-only helper for exact values used below.
        let bits = v.to_bits();
        let sign = ((bits >> 31) & 1) as u16;
        let exp = ((bits >> 23) & 0xff) as i32;
        let mant = bits & 0x7fffff;
        if exp == 0 && mant == 0 {
            return sign << 15;
        }
        let e16 = exp - 127 + 15;
        assert!(e16 > 0 && e16 < 31);
        (sign << 15) | ((e16 as u16) << 10) | ((mant >> 13) as u16)
    }

    fn make_block(d: f32, nibbles: &[u8; 16]) -> [u8; 18] {
        let mut b = [0u8; 18];
        let h = fp16_bits_from_f32(d);
        b[0..2].copy_from_slice(&h.to_le_bytes());
        b[2..18].copy_from_slice(nibbles);
        b
    }

    #[test]
    fn fp16_conversion_handles_special_values() {
        assert_eq!(fp16_to_f32(0x3c00), 1.0);
        assert_eq!(fp16_to_f32(0x3800), 0.5);
        assert_eq!(fp16_to_f32(0xc100), -2.5);
        assert_eq!(fp16_to_f32(0x0000), 0.0);
        assert_eq!(fp16_to_f32(0x8000), -0.0);
        assert_eq!(fp16_to_f32(0x7c00), f32::INFINITY);
        assert_eq!(fp16_to_f32(0xfc00), f32::NEG_INFINITY);
        assert!(fp16_to_f32(0x7e00).is_nan());
        // Smallest subnormal = 2^-24.
        assert_eq!(fp16_to_f32(0x0001), 2f32.powi(-24));
        // Largest subnormal = 1023 * 2^-24.
        assert_eq!(fp16_to_f32(0x03ff), 1023.0 * 2f32.powi(-24));
        // Smallest normal = 2^-14.
        assert_eq!(fp16_to_f32(0x0400), 2f32.powi(-14));
    }

    #[test]
    fn iq4_nl_dequant_matches_basalt_reference() {
        // Nibble pattern exercises every codebook entry in both halves.
        let nibbles: [u8; 16] = [
            0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe, 0x01, 0x23, 0x45, 0x67, 0x89, 0xab,
            0xcd, 0xef,
        ];
        for &d in &[1.0f32, 0.5, -2.5, 0.0625] {
            let blk = make_block(d, &nibbles);
            let mut got = [0f32; 32];
            dequantize_iq4_nl_block(&blk, &mut got);
            for j in 0..16 {
                let want_lo = d * KVALUES_IQ4NL[(nibbles[j] & 0x0f) as usize] as f32;
                let want_hi = d * KVALUES_IQ4NL[(nibbles[j] >> 4) as usize] as f32;
                assert_eq!(got[j], want_lo, "d={d} j={j} lo");
                assert_eq!(got[j + 16], want_hi, "d={d} j={j} hi");
            }
        }
        // Full 144-byte row = 8 blocks, each block dequantized independently.
        let mut row = Vec::with_capacity(ENGRAM_ROW_BYTES);
        for b in 0..8 {
            let blk = make_block(0.25 * (b as f32 + 1.0), &nibbles);
            row.extend_from_slice(&blk);
        }
        let got = dequantize_engram_row_iq4_nl(&row).unwrap();
        for b in 0..8 {
            let mut want_blk = [0f32; 32];
            dequantize_iq4_nl_block(&row[b * 18..(b + 1) * 18], &mut want_blk);
            assert_eq!(&got[b * 32..(b + 1) * 32], &want_blk[..]);
        }
        // Explicit codebook spot check.
        assert_eq!(KVALUES_IQ4NL[0], -127);
        assert_eq!(KVALUES_IQ4NL[8], 1);
        assert_eq!(KVALUES_IQ4NL[15], 113);
        // Error paths.
        assert!(dequantize_iq4_nl_row(&[0u8; 17], &mut [0f32; 32]).is_err());
        assert!(dequantize_iq4_nl_row(&[0u8; 18], &mut [0f32; 16]).is_err());
        assert!(dequantize_engram_row_iq4_nl(&[0u8; 143]).is_err());
    }

    #[test]
    fn engram_row_bytes_match_basalt_types() {
        assert_eq!(engram_row_bytes(20, 256), Some(144));
        assert_eq!(engram_row_bytes(39, 256), Some(136));
        assert_eq!(engram_row_bytes(43, 256), Some(264));
        assert_eq!(engram_row_bytes(13, 256), Some(176));
        assert_eq!(engram_row_bytes(14, 256), Some(210));
        assert_eq!(engram_row_bytes(20, 200), None);
        assert_eq!(engram_row_bytes(99, 256), None);
    }

    #[test]
    fn engram_hash_matches_reference_vectors() {
        let p = small_params();
        p.validate().unwrap();
        assert_eq!(p.n_cols(), 6);

        let a = p.row_ids(0, &[1, 2, 3, 4], 0, None).unwrap();
        assert_eq!(
            a,
            vec![
                19, 1019, 2085, 3085, 4059, 5059, 19, 1019, 2085, 3085, 4059, 5059, 27, 1027,
                2086, 3086, 4056, 5056, 6, 1004, 2063, 3063, 4070, 5070
            ]
        );

        let b = p.row_ids(0, &[3, 4], 4, Some(&[1, 2, 3])).unwrap();
        assert_eq!(
            b,
            vec![1, 1102, 2050, 3050, 4075, 5075, 6, 1004, 2048, 3048, 4067, 5053]
        );

        let c = p.row_ids(0, &[1, 99, 3], 3, Some(&[0, 1, 2])).unwrap();
        assert_eq!(
            c,
            vec![
                29, 1029, 2080, 3080, 4062, 5062, 44, 1044, 2106, 3106, 4004, 5004, 21, 1021,
                2083, 3083, 4061, 5061
            ]
        );

        let d = p.row_ids(0, &[0, 1], 0, None).unwrap();
        assert_eq!(
            d,
            vec![44, 1044, 2106, 3106, 4004, 5004, 19, 1019, 2085, 3085, 4059, 5059]
        );
    }

    #[test]
    fn engram_hash_rejects_bad_inputs() {
        let p = small_params();
        assert!(p.row_ids(1, &[1], 0, None).is_err());
        assert!(p.row_ids(0, &[1], 0, Some(&[1, 2])).is_err());
        assert!(p.row_ids(0, &[1], -1, None).is_err());
        let mut q = small_params();
        q.primes[0] = 0;
        assert!(q.validate().is_err());
        let mut q = small_params();
        q.offsets[0] = 6000;
        assert!(q.validate().is_err());
    }

    #[test]
    fn engram_prefix_split_equivalence() {
        let p = small_params();
        let prompt: Vec<i32> = vec![
            1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 1, 3, 2, 4, 99, 5, 0, 1, 2, 3, 4, 5,
        ];
        let full = p.row_ids(0, &prompt, 0, None).unwrap();
        let cols = p.n_cols();
        for split in 0..=prompt.len() {
            let mut st = SlotEngramState::new();
            st.set_from_prefix(&prompt, split).unwrap();
            assert_eq!(st.next_pos, split);
            let tail = p
                .row_ids(
                    0,
                    &prompt[split..],
                    split as i64,
                    if split == 0 { None } else { Some(&st.last) },
                )
                .unwrap();
            assert_eq!(
                tail,
                full[split * cols..].to_vec(),
                "split {split} diverged from the full pass"
            );
            let via_state = st.rows_for_block(&p, 0, &prompt[split..]).unwrap();
            assert_eq!(via_state, tail, "split {split}");
            st.validate_against_prompt(&prompt[..split]).unwrap();
        }
    }

    #[test]
    fn engram_state_commit_and_rollback() {
        let p = small_params();
        let prompt: Vec<i32> = vec![2, 3, 4, 5, 1, 2, 3, 4, 5, 0, 2, 4, 1, 3];
        let full = p.row_ids(0, &prompt, 0, None).unwrap();
        let cols = p.n_cols();

        let mut st = SlotEngramState::new();
        let mut got = Vec::new();
        for t in 0..prompt.len() {
            got.extend(st.hash_and_commit(&p, 0, &prompt[t..t + 1]).unwrap());
        }
        assert_eq!(got, full);
        assert_eq!(st.next_pos, prompt.len());
        assert_eq!(&st.last, &prompt[prompt.len() - 3..]);

        // Verify block: hash 4 rows, commit 4, rollback to 7, re-commit 3.
        let mut st2 = SlotEngramState::new();
        let head = st2.hash_and_commit(&p, 0, &prompt[..5]).unwrap();
        assert_eq!(head, full[..5 * cols]);
        let block = st2.rows_for_block(&p, 0, &prompt[5..9]).unwrap();
        assert_eq!(block, full[5 * cols..9 * cols]);
        st2.commit(&prompt[5..9]).unwrap();
        assert_eq!(st2.next_pos, 9);
        st2.rollback(7, &prompt).unwrap();
        assert_eq!(st2.next_pos, 7);
        assert_eq!(&st2.last, &prompt[4..7]);
        let again = st2.hash_and_commit(&p, 0, &prompt[7..10]).unwrap();
        assert_eq!(again, full[7 * cols..10 * cols]);
        assert_eq!(st2.next_pos, 10);
        assert!(st2.rollback(11, &prompt).is_err());
    }

    #[test]
    fn engram_snapshot_rejects_stale_history() {
        let p = small_params();
        let prompt: Vec<i32> = vec![1, 2, 3, 4, 5, 1, 2, 3, 4, 5];
        let mut st = SlotEngramState::new();
        st.hash_and_commit(&p, 0, &prompt[..7]).unwrap();
        let snap = SlotEngramSnapshot::capture(&st, &prompt[..7]).unwrap();

        let mut extended = prompt[..7].to_vec();
        extended.extend_from_slice(&[0, 0, 1, 5]);
        let restored = snap.restore(&extended).unwrap();
        assert_eq!(restored.next_pos, 7);
        assert_eq!(&restored.last, &prompt[4..7]);
        let full_ext = p.row_ids(0, &extended, 0, None).unwrap();
        let mut st_ext = restored;
        let rows = st_ext.hash_and_commit(&p, 0, &extended[7..]).unwrap();
        assert_eq!(rows, full_ext[7 * p.n_cols()..]);

        let mut mutated = prompt[..7].to_vec();
        mutated[6] = 5;
        mutated.extend_from_slice(&[0, 0, 1, 5]);
        assert!(snap.restore(&mutated).is_err());
        assert!(snap.restore(&prompt[..5]).is_err());
        // Stale internal state is also refused by direct validation.
        let mut bad = st.clone();
        bad.last[2] = 99;
        assert!(bad.validate_against_prompt(&prompt[..7]).is_err());
    }

    /// Create a deterministic synthetic Engram table: 2 layers, `rows` rows each,
    /// row bytes = `row_id * 131 + layer * 17 + j` mod 256.
    fn make_synthetic_table(
        dir: &Path,
        params: &EngramHashParams,
        sector: usize,
        align_file: bool,
    ) -> (PathBuf, Vec<u64>) {
        let rows = params.rows_per_layer[0];
        assert_eq!(params.rows_per_layer[1], rows);
        let layer_bytes = rows * params.row_bytes as u64;
        let layer1_off = if align_file {
            ((layer_bytes + sector as u64 - 1) / sector as u64) * sector as u64
        } else {
            layer_bytes
        };
        let mut len = layer1_off + layer_bytes;
        if align_file {
            len = ((len + sector as u64 - 1) / sector as u64) * sector as u64;
        }
        let mut data = vec![0u8; len as usize];
        for layer in 0..2usize {
            let base = if layer == 0 { 0usize } else { layer1_off as usize };
            for r in 0..rows as usize {
                let off = base + r * params.row_bytes;
                for j in 0..params.row_bytes {
                    data[off + j] = ((r * 131 + layer * 17 + j * 7) & 0xff) as u8;
                }
            }
        }
        let path = dir.join("engram-synth.bin");
        let mut f = File::create(&path).unwrap();
        f.write_all(&data).unwrap();
        f.sync_all().unwrap();
        (path, vec![0u64, layer1_off])
    }

    fn read_row_expected(path: &Path, layer_off: u64, row_id: u64, row_bytes: usize) -> Vec<u8> {
        let f = File::open(path).unwrap();
        let mut buf = vec![0u8; row_bytes];
        f.read_exact_at(&mut buf, layer_off + row_id * row_bytes as u64)
            .unwrap();
        buf
    }

    #[test]
    fn engram_prefetcher_gathers_multi_session_rows() {
        let params = multi_layer_params(20_000);
        params.validate().unwrap();
        let dir = test_tmp_dir("gather");

        for &sector in &[512usize, 4096usize] {
            for &prefer_direct in &[true, false] {
                let (path, offsets) = make_synthetic_table(&dir, &params, sector, true);
                let mut cfg = EngramPrefetcherConfig::new(path.clone(), offsets.clone());
                cfg.sector_bytes = sector;
                cfg.prefer_direct = prefer_direct;
                cfg.workers_per_layer = 2;
                cfg.bounce_slots = 3;
                let pf = EngramPrefetcher::open(params.clone(), cfg).unwrap();
                if prefer_direct {
                    // On ext4 this should use O_DIRECT; on tmpfs/overlay it may fall back.
                    assert!(
                        pf.is_direct() || pf.fallback_reason().is_some(),
                        "direct or fallback must be reported"
                    );
                } else {
                    assert!(!pf.is_direct());
                }
                if !prefer_direct {
                    assert!(!pf.is_direct());
                }

                // 16 sessions at different positions with different predecessor windows.
                let mut states: Vec<SlotEngramState> = Vec::new();
                let mut steps: Vec<SessionStep> = Vec::new();
                for s in 0..MAX_BATCH_SESSIONS {
                    let mut st = SlotEngramState::new();
                    let prefix: Vec<i32> = (0..20 + s)
                        .map(|i| ((i * 7 + s * 3 + 1) % 200) as i32)
                        .collect();
                    st.set_from_prefix(&prefix, prefix.len()).unwrap();
                    let tok = ((s * 11 + 5) % 200) as i32;
                    steps.push(SessionStep::decode(s, tok, &st));
                    states.push(st);
                }

                let mut ticket = pf.issue_batch(&steps).unwrap();
                assert_eq!(ticket.layer_count(), 2);
                // Decode: 24 columns x B sessions rows per layer, 48*B total.
                assert_eq!(ticket.row_count(0), Some(24 * MAX_BATCH_SESSIONS));
                assert_eq!(ticket.row_count(1), Some(24 * MAX_BATCH_SESSIONS));

                // Collect layer 0 first (model layer 1) while layer 1 still runs.
                let layer0 = ticket.wait_layer(0).unwrap();
                assert_eq!(layer0.row_count(), 24 * MAX_BATCH_SESSIONS);
                let layer1 = ticket.wait_layer(1).unwrap();
                assert_eq!(layer1.row_count(), 24 * MAX_BATCH_SESSIONS);
                assert!(ticket.wait_layer(0).is_err());
                assert_eq!(
                    layer0.packed.len(),
                    24 * MAX_BATCH_SESSIONS * 144
                );
                assert_eq!(
                    layer1.packed.len(),
                    24 * MAX_BATCH_SESSIONS * 144
                );

                let total_rows = layer0.row_count() + layer1.row_count();
                assert_eq!(total_rows, 48 * MAX_BATCH_SESSIONS);

                // Verify every gathered row id and byte matches the hash and file.
                for (layer_slot, out) in [&layer0, &layer1].iter().enumerate() {
                    let mut expected_ids = Vec::new();
                    for step in &steps {
                        expected_ids.extend(
                            params
                                .row_ids(
                                    layer_slot,
                                    &step.tokens,
                                    step.pos0,
                                    step.prev.as_ref().map(|p| p.as_slice()),
                                )
                                .unwrap(),
                        );
                    }
                    assert_eq!(out.rows, expected_ids);
                    for (ri, &rid) in out.rows.iter().enumerate() {
                        let want = read_row_expected(
                            &path,
                            offsets[layer_slot],
                            rid,
                            params.row_bytes,
                        );
                        assert_eq!(
                            out.row(ri),
                            &want[..],
                            "sector={sector} direct={} layer={layer_slot} row_idx={ri} rid={rid}",
                            pf.is_direct()
                        );
                    }
                    // Dequant parity for the first gathered row.
                    let deq = dequantize_engram_row_iq4_nl(out.row(0)).unwrap();
                    let mut want_deq = [0f32; 256];
                    dequantize_iq4_nl_row(&out.row(0), &mut want_deq).unwrap();
                    assert_eq!(deq, want_deq);
                }

                let stats = pf.stats();
                let want_rows = 48 * MAX_BATCH_SESSIONS as u64;
                assert_eq!(stats.rows_requested, want_rows);
                assert_eq!(stats.rows_read, want_rows);
                assert_eq!(stats.bytes_read, want_rows * 144);
                assert_eq!(stats.errors, 0);
                if pf.is_direct() {
                    assert_eq!(stats.direct_rows, want_rows);
                    assert_eq!(stats.buffered_rows, 0);
                    // 144-byte rows need at most 2 sectors per read.
                    assert!(stats.physical_bytes_read >= want_rows * sector as u64);
                    assert!(stats.physical_bytes_read <= want_rows * 2 * sector as u64);
                } else {
                    assert_eq!(stats.buffered_rows, want_rows);
                    assert_eq!(stats.direct_rows, 0);
                    assert_eq!(stats.physical_bytes_read, want_rows * 144);
                }
                // states still unused after gathering: commit and check next rows match full pass.
                let mut st0 = states.remove(0);
                let tok = 77i32;
                let step_before = SessionStep::decode(0, tok, &st0);
                let out_a = pf.gather_batch(&[step_before]).unwrap();
                st0.commit(&[tok]).unwrap();
                let next_tok = 78i32;
                let out_b = pf
                    .gather_batch(&[SessionStep::decode(0, next_tok, &st0)])
                    .unwrap();
                // out_a's row ids must equal the last rows of out_b's history when
                // computed from a full-prefix state (n-gram invariance).
                let full_state = SlotEngramState::new();
                let mut full_prompt: Vec<i32> = (0..20)
                    .map(|i| ((i * 7 + 0 * 3 + 1) % 200) as i32)
                    .collect();
                full_prompt.push(tok);
                full_prompt.push(next_tok);
                let mut st_full = SlotEngramState::new();
                let full_rows = st_full.hash_and_commit(&params, 0, &full_prompt).unwrap();
                assert_eq!(out_b[0].rows, full_rows[(full_prompt.len() - 1) * 24..]);
                assert_eq!(out_a[0].rows, full_rows[(full_prompt.len() - 2) * 24..(full_prompt.len() - 1) * 24]);
                let _ = full_state;
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn engram_prefetcher_falls_back_on_unaligned_file() {
        // 20,001 rows x 144 B is not a multiple of 512, forcing buffered pread.
        let params = multi_layer_params(20_001);
        params.validate().unwrap();
        let dir = test_tmp_dir("unaligned");
        // Unaligned file length (not a multiple of 512): O_DIRECT cannot be used.
        let (path, offsets) = make_synthetic_table(&dir, &params, 512, false);
        let mut cfg = EngramPrefetcherConfig::new(path.clone(), offsets.clone());
        cfg.sector_bytes = 512;
        cfg.prefer_direct = true;
        cfg.workers_per_layer = 1;
        let pf = EngramPrefetcher::open(params.clone(), cfg).unwrap();
        assert!(!pf.is_direct(), "non-sector-aligned file must fall back");
        assert!(pf.fallback_reason().is_some());
        let st = SlotEngramState::new();
        let steps = vec![
            SessionStep::decode(0, 5, &st),
            SessionStep::decode(1, 9, &st),
        ];
        let outs = pf.gather_batch(&steps).unwrap();
        assert_eq!(outs.len(), 2);
        assert_eq!(outs[0].row_count(), 48);
        for (layer_slot, out) in outs.iter().enumerate() {
            for (ri, &rid) in out.rows.iter().enumerate() {
                let want = read_row_expected(&path, offsets[layer_slot], rid, 144);
                assert_eq!(out.row(ri), &want[..]);
            }
        }
        assert_eq!(pf.stats().buffered_rows, 96);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn engram_prefetcher_rejects_bad_batches_and_bounds() {
        let params = multi_layer_params(20_000);
        let dir = test_tmp_dir("bad");
        let (path, offsets) = make_synthetic_table(&dir, &params, 512, true);
        let cfg = EngramPrefetcherConfig::new(path, offsets);
        let pf = EngramPrefetcher::open(params, cfg).unwrap();
        let st = SlotEngramState::new();
        assert!(pf.issue_batch(&[]).is_err());
        let too_many: Vec<SessionStep> = (0..(MAX_BATCH_SESSIONS + 1))
            .map(|i| SessionStep::decode(i, 1, &st))
            .collect();
        assert!(pf.issue_batch(&too_many).is_err());
        let empty = vec![SessionStep {
            session_id: 0,
            tokens: vec![],
            pos0: 0,
            prev: None,
        }];
        assert!(pf.issue_batch(&empty).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn lru_row_cache_evicts_least_recently_used() {
        let one = [1u8; 4];
        let three = [3u8; 4];
        let nine = [9u8; 4];
        let mut c = LruRowCache::new(3, 4);
        c.put(1, vec![1; 4]);
        c.put(2, vec![2; 4]);
        c.put(3, vec![3; 4]);
        assert_eq!(c.len(), 3);
        // Touch row 1 so row 2 becomes the LRU tail.
        assert_eq!(c.get(1), Some(&one[..]));
        c.put(4, vec![4; 4]);
        assert_eq!(c.len(), 3);
        assert!(c.contains(1));
        assert!(c.contains(3));
        assert!(c.contains(4));
        assert!(!c.contains(2));
        // Updating an existing key neither grows nor evicts.
        c.put(1, vec![9; 4]);
        assert_eq!(c.len(), 3);
        assert_eq!(c.get(1), Some(&nine[..]));
        assert_eq!(c.get(3), Some(&three[..]));
        // Capacity 0 stays empty.
        let mut z = LruRowCache::new(0, 4);
        z.put(7, vec![7; 4]);
        assert_eq!(z.len(), 0);
        assert!(z.get(7).is_none());
    }

    #[test]
    fn l1_cache_hits_are_bit_exact_and_layer14_stays_uncached() {
        let params = multi_layer_params(20_000);
        params.validate().unwrap();
        let dir = test_tmp_dir("l1-hit");
        let (path, offsets) = make_synthetic_table(&dir, &params, 512, true);
        let mut cfg = EngramPrefetcherConfig::new(path.clone(), offsets.clone());
        cfg.prefer_direct = true;
        cfg.workers_per_layer = 1;
        cfg.bounce_slots = 2;
        cfg.l1_cache_mib = 1;
        cfg.l1_cache_max_rows = Some(100_000);
        cfg.l14_cache_mib = 0;
        let pf = EngramPrefetcher::open(params.clone(), cfg).unwrap();
        assert!(pf.l1_cache_enabled());
        assert_eq!(pf.l1_cache_capacity_rows(), 100_000);

        let steps = vec![
            SessionStep {
                session_id: 0,
                tokens: vec![5],
                pos0: 5,
                prev: Some([1, 2, 3]),
            },
            SessionStep {
                session_id: 1,
                tokens: vec![9],
                pos0: 7,
                prev: Some([2, 3, 4]),
            },
        ];
        let out1 = pf.gather_batch(&steps).unwrap();
        let s1 = pf.engram_stats();
        assert_eq!(s1.l1_cache_hits, 0);
        assert_eq!(s1.l1_cache_misses, 48);
        assert_eq!(s1.rows_requested, 96);
        assert_eq!(s1.rows_read, 96);
        let unique_l0: std::collections::HashSet<u64> = out1[0].rows.iter().copied().collect();
        assert_eq!(pf.l1_cache_entries(), unique_l0.len());

        // Verify first-batch bytes against the file.
        for (layer_slot, out) in out1.iter().enumerate() {
            for (ri, &rid) in out.rows.iter().enumerate() {
                let want = read_row_expected(&path, offsets[layer_slot], rid, 144);
                assert_eq!(out.row(ri), &want[..]);
            }
        }

        // Second identical batch: Layer 1 is served entirely from cache,
        // Layer 14 is read from disk again and never enters the cache.
        let out2 = pf.gather_batch(&steps).unwrap();
        let s2 = pf.engram_stats();
        assert_eq!(s2.l1_cache_hits, 48);
        assert_eq!(s2.l1_cache_misses, 48);
        assert_eq!(s2.rows_requested, 192);
        // Only Layer 14's 48 rows hit the disk on the second batch.
        assert_eq!(s2.rows_read, 144);
        assert_eq!(s2.rows_read - s1.rows_read, 48);
        assert_eq!(s2.bytes_read - s1.bytes_read, 48 * 144);
        assert_eq!(pf.l1_cache_entries(), unique_l0.len());
        assert_eq!(out1[0].rows, out2[0].rows);
        assert_eq!(out1[1].rows, out2[1].rows);
        assert_eq!(out1[0].packed, out2[0].packed);
        assert_eq!(out1[1].packed, out2[1].packed);
        for (ri, &rid) in out2[0].rows.iter().enumerate() {
            let want = read_row_expected(&path, offsets[0], rid, 144);
            assert_eq!(out2[0].row(ri), &want[..]);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn l1_cache_evicts_bounded_rows_and_stays_bit_exact() {
        let params = multi_layer_params(20_000);
        let dir = test_tmp_dir("l1-evict");
        let (path, offsets) = make_synthetic_table(&dir, &params, 512, true);
        let mut cfg = EngramPrefetcherConfig::new(path.clone(), offsets.clone());
        cfg.prefer_direct = true;
        cfg.workers_per_layer = 1;
        cfg.bounce_slots = 2;
        cfg.l1_cache_mib = 1;
        cfg.l1_cache_max_rows = Some(4);
        let pf = EngramPrefetcher::open(params.clone(), cfg).unwrap();
        assert_eq!(pf.l1_cache_capacity_rows(), 4);

        let st = SlotEngramState::new();
        let steps = vec![SessionStep::decode(0, 5, &st)];
        let out1 = pf.gather_batch(&steps).unwrap();
        let s1 = pf.engram_stats();
        assert_eq!(s1.l1_cache_hits, 0);
        assert_eq!(s1.l1_cache_misses, 24);
        assert_eq!(pf.l1_cache_entries(), 4);

        let out2 = pf.gather_batch(&steps).unwrap();
        let s2 = pf.engram_stats();
        let delta_hits = s2.l1_cache_hits - s1.l1_cache_hits;
        let delta_misses = s2.l1_cache_misses - s1.l1_cache_misses;
        assert_eq!(delta_hits + delta_misses, 24);
        assert!(delta_hits > 0 && delta_hits <= 4, "hits={delta_hits}");
        assert!(delta_misses >= 20, "misses={delta_misses}");
        assert_eq!(pf.l1_cache_entries(), 4);
        assert_eq!(out1[0].rows, out2[0].rows);
        assert_eq!(out1[0].packed, out2[0].packed);
        assert_eq!(out1[1].packed, out2[1].packed);
        for (ri, &rid) in out2[0].rows.iter().enumerate() {
            let want = read_row_expected(&path, offsets[0], rid, 144);
            assert_eq!(out2[0].row(ri), &want[..]);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn layer_caches_are_independent_and_bit_exact() {
        let params = multi_layer_params(20_000);
        let dir = test_tmp_dir("both-caches");
        let (path, offsets) = make_synthetic_table(&dir, &params, 512, true);
        let st = SlotEngramState::new();
        let steps = [SessionStep::decode(0, 5, &st)];
        for l1 in [0, 1] {
            let mut cfg = EngramPrefetcherConfig::new(path.clone(), offsets.clone())
                .with_l1_cache_mib(l1)
                .with_l14_cache_mib(1);
            cfg.prefer_direct = false;
            let pf = EngramPrefetcher::open(params.clone(), cfg).unwrap();
            let cold = pf.gather_batch(&steps).unwrap();
            let warm = pf.gather_batch(&steps).unwrap();
            let stats = pf.engram_stats();
            assert_eq!((stats.l14_cache_hits, stats.l14_cache_misses), (24, 24));
            assert_eq!(stats.l1_cache_hits, 24 * l1 as u64);
            assert_eq!(stats.rows_read, if l1 == 0 { 72 } else { 48 });
            for slot in 0..2 {
                assert_eq!(cold[slot].packed, warm[slot].packed);
                for (i, &id) in warm[slot].rows.iter().enumerate() {
                    let expected = read_row_expected(&path, offsets[slot], id, 144);
                    assert_eq!(warm[slot].row(i), &expected[..]);
                }
            }
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn l1_cache_disabled_when_mib_zero() {
        let params = multi_layer_params(20_000);
        let dir = test_tmp_dir("l1-off");
        let (path, offsets) = make_synthetic_table(&dir, &params, 512, true);
        let mut cfg = EngramPrefetcherConfig::new(path.clone(), offsets.clone());
        cfg.prefer_direct = false;
        cfg.workers_per_layer = 1;
        cfg.l1_cache_mib = 0;
        cfg.l14_cache_mib = 0;
        let pf = EngramPrefetcher::open(params.clone(), cfg).unwrap();
        assert!(!pf.l1_cache_enabled());
        assert_eq!(pf.l1_cache_capacity_rows(), 0);
        let st = SlotEngramState::new();
        let steps = vec![SessionStep::decode(0, 5, &st)];
        let out1 = pf.gather_batch(&steps).unwrap();
        let s1 = pf.engram_stats();
        assert_eq!(s1.l1_cache_hits, 0);
        assert_eq!(s1.l1_cache_misses, 0);
        assert_eq!(s1.rows_read, 48);
        let out2 = pf.gather_batch(&steps).unwrap();
        let s2 = pf.engram_stats();
        assert_eq!(s2.l1_cache_hits, 0);
        assert_eq!(s2.l1_cache_misses, 0);
        assert_eq!((s2.l14_cache_hits, s2.l14_cache_misses), (0, 0));
        assert_eq!(out1[1].packed, out2[1].packed);
        assert_eq!(s2.rows_read, 96);
        assert_eq!(pf.l1_cache_entries(), 0);
        assert_eq!(out1[0].packed, out2[0].packed);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn l1_cache_config_defaults_and_mib_capacity() {
        let cfg = EngramPrefetcherConfig::new(PathBuf::from("/nonexistent"), vec![0]);
        let env_val = std::env::var(ENGRAM_L1_CACHE_MIB_ENV)
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_ENGRAM_L1_CACHE_MIB);
        assert_eq!(cfg.l1_cache_mib, env_val);
        assert_eq!(cfg.l1_cache_max_rows, None);
        assert_eq!(cfg.clone().with_l1_cache_mib(0).l1_cache_mib, 0);

        // 512 MiB / 144 B rows ~= 3.7M IQ4_NL rows.
        let params = multi_layer_params(20_000);
        let dir = test_tmp_dir("l1-cap");
        let (path, offsets) = make_synthetic_table(&dir, &params, 512, true);
        let mut cfg = EngramPrefetcherConfig::new(path, offsets);
        cfg.l1_cache_mib = 512;
        let pf = EngramPrefetcher::open(params, cfg).unwrap();
        assert_eq!(
            pf.l1_cache_capacity_rows(),
            (512usize * 1024 * 1024) / ENGRAM_ROW_BYTES
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
