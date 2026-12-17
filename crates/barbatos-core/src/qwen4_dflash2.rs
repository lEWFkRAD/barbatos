//! Native Blackwell SM 12.0 GPU Qwen4-35B-A3B DFlash2 Block-8 Speculative Drafter.
//!
//! Loads `RadixArk/Qwen4-35B-A3B-Dflash2` (`config.json` + `model.safetensors`, ~790 MB BF16)
//! directly onto GPU, quantizes its 5-layer dense linear weights on-GPU to 16B-aligned SoA `Q8_0`
//! (~530 MiB total VRAM), shares target `Qwen4Weights::token_embd` and `output_q8_soa`, and
//! captures the entire 5-layer block-8 draft + full-vocab head + Top-16 + rank-256 bilinear
//! candidate selector into a single Blackwell CUDA Graph (~0.5 ms / 7-token draft!).

mod draft_cache;
use draft_cache::DraftCache;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use anyhow::{anyhow, bail, Context, Result};
use barbatos_loader::ModelPack;
use crate::qwen4::graph_probe::{Bank as GraphBank, Shape as GraphShape};
use barbatos_cuda_sys::{check, ffi, CudaEvent, CudaGraphExec, CudaStream, DeviceBuf, PinnedBuf};
use serde::Deserialize;

use crate::qwen4::rejection::DraftTokenDist;
use crate::qwen4::sampling::{Qwen4SamplingParams, SampleTopKpParamsGpu};
use crate::qwen4::QWEN4_MAX_EXEC_ROWS;
use crate::qwen4_weights::{Nvfp4DenseMatrix, Qwen4Weights};

/// Device pointers to pre-staged per-row logit penalties (reusing `Qwen4Scratch::pen_*_dev`).
#[derive(Debug, Clone, Copy)]
pub struct DraftPenaltyPtrs {
    pub descs_dev: *const std::ffi::c_void,
    pub ids_dev: *const i32,
    pub counts_dev: *const u16,
}

impl DraftPenaltyPtrs {
    #[inline]
    fn addr_key(self) -> (usize, usize, usize) {
        (
            self.descs_dev as usize,
            self.ids_dev as usize,
            self.counts_dev as usize,
        )
    }
}

static NEXT_QDF2_RUNTIME_UID: AtomicU64 = AtomicU64::new(1);
static NEXT_QDF2_SLOT_UID: AtomicU64 = AtomicU64::new(1);

pub const QDF2_WIDTH: usize = 2048;
pub const QDF2_TAPS: usize = 5;
pub const QDF2_BLOCK: usize = 8;
pub const QDF2_MAX_DRAFTS: usize = 7;
/// Default lane count. Opt-in CUDA paths support 16 (`SPEC16`) and 24 (`SPEC24`).
pub const QDF2_MAX_BATCH: usize = crate::qwen4::QWEN4_BATCH_SPEC_MAX_B;

pub(crate) fn draft_fits_one_launch(b: usize, drafts: usize, max_b: usize) -> bool {
    let cap = max_b.min(crate::qwen4::QWEN4_BATCH_SPEC_MAX_B_SPEC24);
    (1..=cap).contains(&b)
        && (1..=QDF2_MAX_DRAFTS).contains(&drafts)
        && b * drafts <= QDF2_MAX_BATCH_DRAFTS
}
pub const QDF2_MAX_BATCH_DRAFTS: usize = 32;
pub const QDF2_MAX_COMMIT_LANES: usize = 24;
pub const QDF2_MAX_COMMIT_ROWS: usize = 409;

// Fused KV commit stages one contiguous K/V projection per layer. The source
// stride is the runtime tap allocation, not the global prefill ceiling.
fn fused_commit_limit(tap_rows: usize, layers: usize) -> usize {
    QDF2_MAX_COMMIT_ROWS.min(tap_rows).min(QWEN4_MAX_EXEC_ROWS / layers.max(1))
}

fn kv_workspace_rows(tap_rows: usize, layers: usize, block_rows: usize) -> usize {
    tap_rows.max(block_rows).max(fused_commit_limit(tap_rows, layers) * layers)
}

#[cfg(test)]
mod wide_spec_tests {
    use super::*;

    #[test]
    fn fused_kv_covers_all_layers_and_full_draft_blocks() {
        assert_eq!(kv_workspace_rows(24, 5, 96), 120);
        assert_eq!(kv_workspace_rows(2048, 5, 96), 2048);
        for layers in [1, 3, 5, 8] {
            for rows in [8, 24, 32, 64, 128, 256, 409, 512, 1024, 2048] {
                let max_commit = fused_commit_limit(rows, layers);
                assert!(max_commit <= rows && max_commit <= QDF2_MAX_COMMIT_ROWS);
                for b in 1..=crate::qwen4::QWEN4_BATCH_SPEC_MAX_B_SPEC24 {
                    let space = kv_workspace_rows(rows, layers, b * QDF2_BLOCK);
                    assert!(space >= max_commit * layers);
                    assert!(space >= rows && space >= b * QDF2_BLOCK);
                    assert!(space <= QWEN4_MAX_EXEC_ROWS);
                }
            }
        }
    }

    #[test]
    fn commit_taps_ring_stride_and_graph_eligibility() {
        // On CUDA, fixed stride QDF2_MAX_COMMIT_LANES shares ONE graph cache across all B=1..=24.
        for b in 1..=QDF2_MAX_COMMIT_LANES {
            assert_eq!(commit_taps_ring_stride(true, b), QDF2_MAX_COMMIT_LANES);
            assert_eq!(commit_taps_ring_stride(false, b), b);
        }
        assert!(commit_taps_graph_eligible(true, true, 1));
        assert!(commit_taps_graph_eligible(true, true, 48));
        assert!(commit_taps_graph_eligible(true, true, 64));
        assert!(!commit_taps_graph_eligible(true, true, 0));
        assert!(!commit_taps_graph_eligible(true, true, 65));
        assert!(!commit_taps_graph_eligible(false, true, 8));
        assert!(!commit_taps_graph_eligible(true, false, 8));
    }

    #[test]
    fn df2_min_warm_parsing_and_can_draft_bounds() {
        assert_eq!(parse_df2_min_warm(None), QDF2_DEFAULT_MIN_WARM);
        assert_eq!(parse_df2_min_warm(Some("")), QDF2_DEFAULT_MIN_WARM);
        assert_eq!(parse_df2_min_warm(Some("bad")), QDF2_DEFAULT_MIN_WARM);
        assert_eq!(parse_df2_min_warm(Some("0")), 1);
        assert_eq!(parse_df2_min_warm(Some("16")), 16);
        assert_eq!(parse_df2_min_warm(Some("64")), 64);
        assert_eq!(parse_df2_min_warm(Some("99999")), QDF2_RING_CAP);

        // From pos 0 (`lo == 0`): ready immediately at pos >= 1 regardless of min_warm.
        assert!(!can_draft_bounds(0, 0, 0, 16));
        assert!(can_draft_bounds(0, 1, 1, 16));
        assert!(can_draft_bounds(0, 10, 10, 64));

        // Post-reset (`lo > 0`): requires `hi - lo >= min_warm` (16 default instead of 64!).
        assert!(!can_draft_bounds(500, 515, 515, 16));
        assert!(can_draft_bounds(500, 516, 516, 16));
        assert!(!can_draft_bounds(500, 516, 516, 64));
        assert!(can_draft_bounds(500, 564, 564, 64));
        // Out-of-window pos must return false.
        assert!(!can_draft_bounds(500, 520, 521, 16));
        assert!(!can_draft_bounds(500, 520, 500, 16));
    }

    #[test]
    fn overlap_commit_note_and_truncate_hi_ring_invariants() {
        let cap = QDF2_RING_CAP; // 4096
        // 1. Start of conversation: pos0=0, verify K=8, keep_len=3
        let (lo, hi) = ring_note_bounds(0, 0, cap, 0, 8);
        assert_eq!((lo, hi), (0, 8));
        let (lo, hi) = ring_truncate_hi_bounds(lo, hi, 3);
        assert_eq!((lo, hi), (0, 3));
        assert!(can_draft_bounds(lo, hi, 3, 16));

        // 2. Post-reset warm-up: lo=100, hi=112, pos0=112, verify K=8, keep_len=4 -> 16 warm tokens!
        let (lo, hi) = ring_note_bounds(100, 112, cap, 112, 8);
        assert_eq!((lo, hi), (100, 120));
        let (lo, hi) = ring_truncate_hi_bounds(lo, hi, 116);
        assert_eq!((lo, hi), (100, 116));
        assert!(can_draft_bounds(lo, hi, 116, 16));

        // 3. Wraparound boundary: lo=0, hi=4092, pos0=4092, verify K=8 writes indices 0..4,
        //    keep_len=2 -> lo advances to 4 (reflecting physical ring overwrite), hi truncates to 4094,
        //    and live ring window is 4090 tokens (>> 2048 sliding window!).
        let (lo, hi) = ring_note_bounds(0, 4092, cap, 4092, 8);
        assert_eq!((lo, hi), (4, 4100));
        let (lo, hi) = ring_truncate_hi_bounds(lo, hi, 4094);
        assert_eq!((lo, hi), (4, 4094));
        assert_eq!(hi - lo, 4090);
        assert!(hi - lo >= 2048);
        assert!(can_draft_bounds(lo, hi, 4094, 16));

        // 4. Truncate below lo clamps cleanly without lo > hi inversion.
        let (lo, hi) = ring_truncate_hi_bounds(200, 210, 150);
        assert_eq!((lo, hi), (150, 150));
    }
}

pub const QDF2_SPECIAL_START: usize = 248_044;
pub const QDF2_SPECIAL_COUNT: usize = 64;
pub const QDF2_HEADS: usize = 16;
pub const QDF2_KV_HEADS: usize = 2;
pub const QDF2_HEAD_DIM: usize = 128;
pub const QDF2_DYN: usize = 512;
pub const QDF2_RANK: usize = 256;
pub const QDF2_TOPK: usize = 16;
pub const QDF2_TOP_CHUNK: usize = 4096;
pub const QDF2_RING_CAP: usize = 4096;

/// Default minimum warm-context tokens after a DFlash2 KV ring reset (`lo > 0`)
/// before drafting resumes (`BARBATOS_QWEN4_DF2_MIN_WARM`, default `16`).
pub const QDF2_DEFAULT_MIN_WARM: usize = 16;

#[inline]
pub(crate) fn parse_bool_default_on(raw: Option<&str>) -> bool {
    raw.map(|v| {
        let s = v.trim();
        !s.is_empty() && s != "0" && !s.eq_ignore_ascii_case("false")
    })
    .unwrap_or(true)
}

#[inline]
pub(crate) fn parse_bool_default_off(raw: Option<&str>) -> bool {
    raw.map(|v| {
        let s = v.trim();
        s == "1" || s.eq_ignore_ascii_case("true")
    })
    .unwrap_or(false)
}

/// Gate for FP16 Tensor Core `m16n8k16` GQA-8 DFlash2 block attention
/// (`BARBATOS_QWEN4_DFLASH2_TC_ATTN`, default ON; opt-out with `0`/`false`).
#[inline]
pub fn qdf2_tc_attn_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("BARBATOS_QWEN4_DFLASH2_TC_ATTN").ok();
        parse_bool_default_on(raw.as_deref())
    })
}

/// Gate for bit-exact Layer-4 dead-row pruning when `n_drafts < 7`
/// (`BARBATOS_QWEN4_DFLASH2_PRUNE_L4`, default ON; opt-out with `0`/`false`).
#[inline]
pub fn qdf2_prune_l4_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("BARBATOS_QWEN4_DFLASH2_PRUNE_L4").ok();
        parse_bool_default_on(raw.as_deref())
    })
}

/// Opt-in gate for NVFP4 DFlash2 dense weights (`wq/wk/wv/wo/gate/up/down/fc`, 262 -> 139 MiB)
/// and NVFP4 compact draft head (default 64K = 72 MiB in L2!)
/// (`BARBATOS_QWEN4_DFLASH2_NVFP4`, default OFF for lossless production safety until A/B'd).
#[inline]
pub fn qdf2_nvfp4_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        if !cfg!(target_os = "linux") {
            return false;
        }
        let raw = std::env::var("BARBATOS_QWEN4_DFLASH2_NVFP4").ok();
        parse_bool_default_off(raw.as_deref())
    })
}

/// Pure helper selecting the active draft head vocab size (`BARBATOS_QWEN4_DFLASH2_DRAFT_VOCAB`).
/// Defaults to `65_536` (~72 MiB in L2) when NVFP4 is enabled, else `32_768` (~68 MiB Q8_0).
#[inline]
pub(crate) fn resolve_draft_vocab(raw: Option<&str>, nvfp4_on: bool) -> usize {
    raw.and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(if nvfp4_on { 65_536 } else { 32_768 })
}

/// True when `bytes` is a non-empty pure-ASCII printable / code / whitespace / punctuation piece.
#[inline]
pub(crate) fn is_ascii_code_or_punct(bytes: &[u8]) -> bool {
    !bytes.is_empty()
        && bytes
            .iter()
            .all(|&b| (0x20..=0x7E).contains(&b) || b == b'\t' || b == b'\n' || b == b'\r')
}

/// Parse a token-frequency ranking file (`BARBATOS_QWEN4_DFLASH2_VOCAB_RANK_FILE`).
/// Accepts:
/// - JSON array of token IDs (`[12, 45, ...]`)
/// - JSON object with `"token_ids"` or `"ids"` array
/// - Plain text / TSV / CSV with one token ID per line (ignoring blank lines & `#` comments;
///   optional count/metadata columns after whitespace or `,` are ignored).
pub(crate) fn parse_vocab_rank_file(contents: &str) -> Result<Vec<u32>> {
    let trimmed = contents.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    if trimmed.starts_with('[') {
        let ids: Vec<u32> = serde_json::from_str(trimmed)
            .context("parsing JSON array vocab rank file")?;
        return Ok(ids);
    }
    if trimmed.starts_with('{') {
        let v: serde_json::Value = serde_json::from_str(trimmed)
            .context("parsing JSON object vocab rank file")?;
        let arr = v
            .get("token_ids")
            .or_else(|| v.get("ids"))
            .and_then(|x| x.as_array())
            .ok_or_else(|| anyhow!("vocab rank JSON object missing 'token_ids' or 'ids' array"))?;
        let mut ids = Vec::with_capacity(arr.len());
        for (idx, elem) in arr.iter().enumerate() {
            let id = elem
                .as_u64()
                .and_then(|u| u32::try_from(u).ok())
                .ok_or_else(|| anyhow!("invalid token ID at JSON index {idx}"))?;
            ids.push(id);
        }
        return Ok(ids);
    }
    let mut ids = Vec::new();
    for (line_no, raw_line) in contents.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let first = line
            .split(|c: char| c.is_ascii_whitespace() || c == ',' || c == ';')
            .next()
            .unwrap_or("");
        if first.is_empty() {
            continue;
        }
        let id = first.parse::<u32>().with_context(|| {
            format!("invalid token ID '{first}' at vocab rank line {}", line_no + 1)
        })?;
        ids.push(id);
    }
    Ok(ids)
}

/// Bijective compact draft LM head column mapping (`col_map[0..dv] -> full vocab ID`)
/// together with its exact O(1) inverse (`tok_to_col[0..n_vocab] -> col or -1`) for
/// penalty-safe drafting with arbitrary frequency-ranked or ASCII-prioritized vocabularies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DraftColMap {
    pub col_map: Vec<i32>,
    pub tok_to_col: Vec<i32>,
    pub special_count: usize,
}

impl DraftColMap {
    /// True iff `col_map` is `[0, 1, ..., base_rows-1, QDF2_SPECIAL_START, ...]` (legacy layout).
    pub fn is_legacy_contiguous_specials(&self) -> bool {
        let dv = self.col_map.len();
        let base_rows = dv.saturating_sub(self.special_count);
        for i in 0..base_rows {
            if self.col_map[i] != i as i32 {
                return false;
            }
        }
        for i in 0..self.special_count {
            if self.col_map[base_rows + i] != (QDF2_SPECIAL_START + i) as i32 {
                return false;
            }
        }
        true
    }
}

/// Construct a strictly bijective `DraftColMap` of size `dv` out of `n_vocab`:
/// - When `include_specials` is true, ALL Qwen4 special/control tokens
///   (`248_044..248_108`, covering `<|endoftext|>`, `<|im_start|>`, `<|im_end|>`,
///   `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, etc.) plus any `extra_specials`
///   are ALWAYS guaranteed present at the suffix of `col_map`.
/// - When `ranked_ids` is provided (from `BARBATOS_QWEN4_DFLASH2_VOCAB_RANK_FILE`), fills
///   the body in frequency-rank order (deduplicated & bounds-checked), backfilling any
///   remaining slots with lowest unused BPE IDs.
/// - Otherwise when `vocab_pieces` is provided, keeps a core low-ID BPE merge prefix
///   (`min(base_slots / 2, 32_768)`) then prioritizes pure-ASCII / code / whitespace /
///   punctuation BPE tokens in ascending ID order, backfilling remaining slots ascending.
/// - Otherwise uses `[0..base_slots)` + specials (exact backward-compatible mapping).
pub fn build_draft_col_map(
    n_vocab: usize,
    dv: usize,
    include_specials: bool,
    ranked_ids: Option<&[u32]>,
    vocab_pieces: Option<&[Vec<u8>]>,
    extra_specials: &[u32],
) -> Result<DraftColMap> {
    if dv == 0 || dv >= n_vocab {
        bail!("invalid draft vocab size dv={dv} for n_vocab={n_vocab}");
    }
    let mut used = vec![false; n_vocab];
    let mut specials: Vec<i32> = Vec::new();
    if include_specials && QDF2_SPECIAL_START < n_vocab {
        let spec_end = (QDF2_SPECIAL_START + QDF2_SPECIAL_COUNT).min(n_vocab);
        let mut cand_specs: Vec<usize> = (QDF2_SPECIAL_START..spec_end).collect();
        for &sid in extra_specials {
            let s = sid as usize;
            if s < n_vocab && !cand_specs.contains(&s) {
                cand_specs.push(s);
            }
        }
        if dv >= cand_specs.len() * 2 {
            for s in cand_specs {
                used[s] = true;
                specials.push(s as i32);
            }
        }
    }

    let base_slots = dv - specials.len();
    let mut col_map = Vec::with_capacity(dv);

    if let Some(ranked) = ranked_ids {
        for &tid in ranked {
            if col_map.len() >= base_slots {
                break;
            }
            let id = tid as usize;
            if id < n_vocab && !used[id] {
                used[id] = true;
                col_map.push(id as i32);
            }
        }
        for id in 0..n_vocab {
            if col_map.len() >= base_slots {
                break;
            }
            if !used[id] {
                used[id] = true;
                col_map.push(id as i32);
            }
        }
    } else if let Some(pieces) = vocab_pieces {
        // Core low-ID BPE prefix (includes all 256 byte tokens + highest-frequency merges)
        let core_keep = (base_slots / 2).min(32_768);
        for id in 0..n_vocab {
            if col_map.len() >= core_keep {
                break;
            }
            if !used[id] {
                used[id] = true;
                col_map.push(id as i32);
            }
        }
        // Prioritize ASCII/code/whitespace/punctuation BPE merge tokens in ascending merge order
        for id in 0..n_vocab {
            if col_map.len() >= base_slots {
                break;
            }
            if !used[id]
                && pieces
                    .get(id)
                    .is_some_and(|p| is_ascii_code_or_punct(p))
            {
                used[id] = true;
                col_map.push(id as i32);
            }
        }
        // Backfill any remaining slots with lowest unused BPE IDs
        for id in 0..n_vocab {
            if col_map.len() >= base_slots {
                break;
            }
            if !used[id] {
                used[id] = true;
                col_map.push(id as i32);
            }
        }
    } else {
        for id in 0..n_vocab {
            if col_map.len() >= base_slots {
                break;
            }
            if !used[id] {
                used[id] = true;
                col_map.push(id as i32);
            }
        }
    }

    let special_count = specials.len();
    col_map.extend(specials);
    debug_assert_eq!(col_map.len(), dv);

    let mut tok_to_col = vec![-1i32; n_vocab];
    for (col, &tok) in col_map.iter().enumerate() {
        tok_to_col[tok as usize] = col as i32;
    }

    Ok(DraftColMap {
        col_map,
        tok_to_col,
        special_count,
    })
}

fn load_vocab_pieces_and_specials(
    target_weights: &Qwen4Weights,
    n_vocab: usize,
) -> (Option<Vec<Vec<u8>>>, Vec<u32>) {
    let Ok(assets) = target_weights.pack.tokenizer_assets() else {
        return (None, Vec::new());
    };
    let Ok(tok) = barbatos_loader::Qwen4Tokenizer::from_assets(&assets) else {
        return (None, Vec::new());
    };
    let pieces: Vec<Vec<u8>> = (0..n_vocab)
        .map(|id| tok.token_bytes(id as u32).to_vec())
        .collect();
    let mut extras = Vec::new();
    for name in [
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
    ] {
        if let Some(id) = tok.special_token_id(name) {
            extras.push(id);
        }
    }
    (Some(pieces), extras)
}

#[inline]
pub(crate) fn parse_df2_min_warm(raw: Option<&str>) -> usize {
    raw.and_then(|s| s.trim().parse::<usize>().ok())
        .map(|v| v.clamp(1, QDF2_RING_CAP))
        .unwrap_or(QDF2_DEFAULT_MIN_WARM)
}

#[inline]
pub fn qdf2_min_warm() -> usize {
    static MIN_WARM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MIN_WARM.get_or_init(|| {
        let raw = std::env::var("BARBATOS_QWEN4_DF2_MIN_WARM").ok();
        parse_df2_min_warm(raw.as_deref())
    })
}

/// Pure ring-window update for `note(pos0, rows)` on a ring of capacity `cap`.
#[inline]
pub(crate) fn ring_note_bounds(
    lo: i64,
    hi: i64,
    cap: usize,
    pos0: usize,
    rows: usize,
) -> (i64, i64) {
    if rows == 0 {
        return (lo, hi);
    }
    let cap_i = cap as i64;
    let p0 = pos0 as i64;
    let end = p0 + rows as i64;
    let start = if rows as i64 > cap_i { end - cap_i } else { p0 };
    let new_lo = if p0 == 0 || start > hi || end < lo {
        start
    } else {
        lo.min(start).max(end - cap_i)
    };
    (new_lo, end)
}

/// Pure ring-window update for `truncate_hi(new_hi)`.
#[inline]
pub(crate) fn ring_truncate_hi_bounds(lo: i64, hi: i64, new_hi: usize) -> (i64, i64) {
    let nh = new_hi as i64;
    if nh < hi {
        (lo.min(nh), nh)
    } else {
        (lo, hi)
    }
}

/// Pure readiness check for `Qwen4Dflash2SlotState::can_draft`.
#[inline]
pub(crate) fn can_draft_bounds(lo: i64, hi: i64, pos: usize, min_warm: usize) -> bool {
    let p = pos as i64;
    let has_ctx = lo == 0 || (hi - lo) >= (min_warm as i64);
    has_ctx && p >= 1 && p - 1 < hi && p - 1 >= lo
}

/// Pre-staged metadata descriptor for overlapped DFlash2 `commit_taps_batch` execution on
/// `df2.side_stream` during target layers 36..39 + LM head.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct OverlapTapCommitSpec {
    pub ring_stride: usize,
    pub total_rows: usize,
    pub cap0: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen4TapMode {
    /// Tap `branch_in` at `layers[l + 1].attn_hyper_connection` (layers 20, 24, 28, 32, 36 — zero extra compute).
    NextAttnHc,
    /// Tap `output_hc(h_cur)` right after layer `l` (layers 19, 23, 27, 31, 35 — MLX contract).
    OutputHc,
    /// Tap simple mean of the 4 HC streams right after layer `l`.
    HcMean,
}

impl Qwen4TapMode {
    pub fn from_env() -> Self {
        match std::env::var("BARBATOS_QWEN4_DFLASH2_TAP_MODE")
            .unwrap_or_else(|_| "next_attn_hc".to_string())
            .to_ascii_lowercase()
            .as_str()
        {
            "output_hc" | "output" => Self::OutputHc,
            "hc_mean" | "mean" => Self::HcMean,
            _ => Self::NextAttnHc,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Qwen4Dflash2SubConfig {
    #[serde(default = "default_block_size")]
    pub block_size: usize,
    pub target_layer_ids: Vec<usize>,
    pub mask_token_id: u32,
    #[serde(default = "default_selector_rank")]
    pub selector_rank: usize,
    #[serde(default = "default_selector_top_k")]
    pub selector_top_k: usize,
    #[serde(default)]
    pub final_logit_softcapping: Option<f32>,
}

fn default_block_size() -> usize { 8 }
fn default_selector_rank() -> usize { 256 }
fn default_selector_top_k() -> usize { 16 }

#[derive(Debug, Clone, Deserialize)]
pub struct Qwen4Dflash2Config {
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub num_hidden_layers: usize,
    pub intermediate_size: usize,
    #[serde(default = "default_eps")]
    pub rms_norm_eps: f32,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    #[serde(default = "default_window")]
    pub sliding_window: usize,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    pub dflash_config: Qwen4Dflash2SubConfig,
}

fn default_eps() -> f32 { 1e-6 }
fn default_window() -> usize { 2048 }
fn default_rope_theta() -> f32 { 10_000_000.0 }

#[derive(Debug, Deserialize)]
struct StHeaderEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

struct SafetensorsView {
    file: File,
    file_len: u64,
    data_base: u64,
    tensors: HashMap<String, StHeaderEntry>,
}

impl SafetensorsView {
    fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path)
            .with_context(|| format!("opening safetensors {}", path.display()))?;
        let file_len = file
            .metadata()
            .with_context(|| format!("stat safetensors {}", path.display()))?
            .len();
        if file_len < 8 {
            bail!("safetensors {} too small", path.display());
        }
        let mut hdr_len_buf = [0u8; 8];
        file.read_exact(&mut hdr_len_buf)
            .with_context(|| format!("reading safetensors header len {}", path.display()))?;
        let header_len_u64 = u64::from_le_bytes(hdr_len_buf);
        let header_len = usize::try_from(header_len_u64)
            .map_err(|_| anyhow!("safetensors {} header len overflow", path.display()))?;
        let data_base = 8u64
            .checked_add(header_len_u64)
            .ok_or_else(|| anyhow!("safetensors {} header len overflow", path.display()))?;
        if data_base > file_len {
            bail!("safetensors {} truncated header", path.display());
        }
        let mut hdr_bytes = vec![0u8; header_len];
        file.read_exact(&mut hdr_bytes)
            .with_context(|| format!("reading safetensors header {}", path.display()))?;
        let header_json: serde_json::Value = serde_json::from_slice(&hdr_bytes)
            .with_context(|| format!("parsing safetensors header {}", path.display()))?;
        let obj = header_json
            .as_object()
            .ok_or_else(|| anyhow!("safetensors header is not JSON object"))?;
        let mut tensors = HashMap::with_capacity(obj.len());
        for (k, v) in obj {
            if k == "__metadata__" {
                continue;
            }
            let entry: StHeaderEntry = serde_json::from_value(v.clone())
                .with_context(|| format!("parsing safetensors entry {k}"))?;
            tensors.insert(k.clone(), entry);
        }
        Ok(Self {
            file,
            file_len,
            data_base,
            tensors,
        })
    }

    fn tensor_file_range(&self, name: &str) -> Result<(&StHeaderEntry, u64, usize)> {
        let e = self
            .tensors
            .get(name)
            .ok_or_else(|| anyhow!("missing Qwen4 DFlash2 tensor '{name}'"))?;
        if e.data_offsets[0] > e.data_offsets[1] {
            bail!("out-of-bounds offsets for '{name}'");
        }
        let s = self
            .data_base
            .checked_add(e.data_offsets[0] as u64)
            .ok_or_else(|| anyhow!("offset overflow for '{name}'"))?;
        let end = self
            .data_base
            .checked_add(e.data_offsets[1] as u64)
            .ok_or_else(|| anyhow!("offset overflow for '{name}'"))?;
        if end > self.file_len {
            bail!("out-of-bounds offsets for '{name}'");
        }
        let len = (end - s) as usize;
        Ok((e, s, len))
    }

    fn read_tensor(&mut self, name: &str) -> Result<(String, Vec<usize>, Vec<u8>)> {
        let (dtype, shape, off, len) = {
            let (e, off, len) = self.tensor_file_range(name)?;
            (e.dtype.clone(), e.shape.clone(), off, len)
        };
        let mut buf = vec![0u8; len];
        self.file.seek(SeekFrom::Start(off))?;
        self.file.read_exact(&mut buf)?;
        Ok((dtype, shape, buf))
    }
}

/// Zero-VRAM CPU mmap backing for DFlash2's rank-256 bilinear candidate selector codebooks
/// (`selector_pred` + `selector_succ`, 242.5 MiB BF16). Only ~60 KB of rows are touched per
/// draft step, so keeping them outside Metal's working set frees 242.5 MiB of unified VRAM!
pub struct CpuSelectorTables {
    #[cfg(unix)]
    mmap_ptr: *const u8,
    #[cfg(unix)]
    mmap_len: usize,
    #[cfg(not(unix))]
    pred_bytes: Vec<u8>,
    #[cfg(not(unix))]
    succ_bytes: Vec<u8>,
    pred_off: usize,
    succ_off: usize,
    vocab_size: usize,
}

#[cfg(unix)]
unsafe impl Send for CpuSelectorTables {}
#[cfg(unix)]
unsafe impl Sync for CpuSelectorTables {}

#[cfg(unix)]
impl Drop for CpuSelectorTables {
    fn drop(&mut self) {
        extern "C" {
            fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
        }
        if !self.mmap_ptr.is_null() && self.mmap_len > 0 {
            unsafe {
                munmap(self.mmap_ptr as *mut std::ffi::c_void, self.mmap_len);
            }
        }
    }
}

impl CpuSelectorTables {
    fn open(st: &mut SafetensorsView, vocab_size: usize) -> Result<Self> {
        let expected_bytes = vocab_size * QDF2_RANK * 2;
        let (pred_off, pred_len) = {
            let (e, off, len) = st.tensor_file_range("candidate_selector.predecessor_codebook")?;
            if e.dtype != "BF16" {
                bail!("selector_pred expected BF16, got {}", e.dtype);
            }
            if len != expected_bytes {
                bail!("selector_pred has {len} bytes, expected {expected_bytes}");
            }
            (off as usize, len)
        };
        let (succ_off, succ_len) = {
            let (e, off, len) = st.tensor_file_range("candidate_selector.successor_codebook")?;
            if e.dtype != "BF16" {
                bail!("selector_succ expected BF16, got {}", e.dtype);
            }
            if len != expected_bytes {
                bail!("selector_succ has {len} bytes, expected {expected_bytes}");
            }
            (off as usize, len)
        };
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            extern "C" {
                fn mmap(
                    addr: *mut std::ffi::c_void,
                    len: usize,
                    prot: i32,
                    flags: i32,
                    fd: i32,
                    offset: i64,
                ) -> *mut std::ffi::c_void;
            }
            const PROT_READ: i32 = 1;
            const MAP_PRIVATE: i32 = 2;
            let mmap_len = usize::try_from(st.file_len)
                .map_err(|_| anyhow!("safetensors file too large to mmap"))?;
            let ptr = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    mmap_len,
                    PROT_READ,
                    MAP_PRIVATE,
                    st.file.as_raw_fd(),
                    0,
                )
            };
            if ptr == (!0usize as *mut std::ffi::c_void) || ptr.is_null() {
                bail!("mmap failed for DFlash2 CPU selector codebooks");
            }
            debug_assert!(pred_off + pred_len <= mmap_len && succ_off + succ_len <= mmap_len);
            Ok(Self {
                mmap_ptr: ptr as *const u8,
                mmap_len,
                pred_off,
                succ_off,
                vocab_size,
            })
        }
        #[cfg(not(unix))]
        {
            let _ = (pred_off, pred_len, succ_off, succ_len);
            let (_, _, pred_bytes) = st.read_tensor("candidate_selector.predecessor_codebook")?;
            let (_, _, succ_bytes) = st.read_tensor("candidate_selector.successor_codebook")?;
            Ok(Self {
                pred_bytes,
                succ_bytes,
                pred_off: 0,
                succ_off: 0,
                vocab_size,
            })
        }
    }

    #[inline]
    fn pred_row(&self, token_id: usize) -> &[u8] {
        let row_bytes = QDF2_RANK * 2;
        #[cfg(unix)]
        unsafe {
            let start = self.pred_off + token_id * row_bytes;
            std::slice::from_raw_parts(self.mmap_ptr.add(start), row_bytes)
        }
        #[cfg(not(unix))]
        {
            let start = token_id * row_bytes;
            &self.pred_bytes[start..start + row_bytes]
        }
    }

    #[inline]
    fn succ_row(&self, token_id: usize) -> &[u8] {
        let row_bytes = QDF2_RANK * 2;
        #[cfg(unix)]
        unsafe {
            let start = self.succ_off + token_id * row_bytes;
            std::slice::from_raw_parts(self.mmap_ptr.add(start), row_bytes)
        }
        #[cfg(not(unix))]
        {
            let start = token_id * row_bytes;
            &self.succ_bytes[start..start + row_bytes]
        }
    }

    /// Exact 1:1 CPU equivalent of `qdf2_select_kernel` (~10 us on Apple M4 Pro).
    fn select(
        &self,
        anchor_id: i32,
        cand: &[i32],
        tail_lse: &[f32],
        g: &[f32],
        n_drafts: usize,
        cap: f32,
    ) -> (Vec<u32>, Vec<f32>) {
        #[inline]
        fn softcap(v: f32, cap: f32) -> f32 {
            if cap > 0.0 {
                cap * (v / cap).tanh()
            } else {
                v
            }
        }
        #[inline]
        fn better(a: f32, ia: i32, b: f32, ib: i32) -> bool {
            a > b || (a == b && ia < ib)
        }
        #[inline]
        fn bf16_to_f32(lo: u8, hi: u8) -> f32 {
            f32::from_bits((u16::from_le_bytes([lo, hi]) as u32) << 16)
        }

        let vocab = self.vocab_size;
        let is_tok = |id: i32| id >= 0 && id != 0x7fff_ffff && (id as usize) < vocab;

        let mut ids_out = Vec::with_capacity(n_drafts);
        let mut conf_out = Vec::with_capacity(n_drafts);
        let mut pg = [0.0f32; QDF2_RANK];
        let mut sc = [f32::NEG_INFINITY; QDF2_TOPK];
        let mut prev_s = anchor_id;

        for d in 0..n_drafts {
            let prev = if d == 0 { anchor_id } else { prev_s };
            let g_row = &g[d * QDF2_RANK..(d + 1) * QDF2_RANK];
            if is_tok(prev) {
                let prow = self.pred_row(prev as usize);
                for k in 0..QDF2_RANK {
                    pg[k] = bf16_to_f32(prow[2 * k], prow[2 * k + 1]) * g_row[k];
                }
            } else {
                pg.fill(0.0);
            }

            let cand_row = &cand[d * 2 * QDF2_TOPK..(d + 1) * 2 * QDF2_TOPK];
            let mut bv = f32::NEG_INFINITY;
            let mut bi = 0x7fff_ffffi32;
            for w in 0..QDF2_TOPK {
                let id = cand_row[w];
                let base_logit = f32::from_bits(cand_row[QDF2_TOPK + w] as u32);
                let mut dot = 0.0f32;
                if is_tok(id) {
                    let srow = self.succ_row(id as usize);
                    for k in 0..QDF2_RANK {
                        dot = pg[k].mul_add(bf16_to_f32(srow[2 * k], srow[2 * k + 1]), dot);
                    }
                }
                let s = base_logit + dot;
                sc[w] = s;
                if better(s, id, bv, bi) {
                    bv = s;
                    bi = id;
                }
            }

            let top = softcap(bv, cap);
            let m_t = tail_lse[2 * d];
            let l_t = tail_lse[2 * d + 1];
            let (m_ref, tail_term) = if m_t.is_finite() && l_t > 0.0 {
                let mr = top.max(m_t);
                (mr, l_t * (m_t - mr).exp())
            } else {
                (top, 0.0)
            };
            let mut z16 = 0.0f32;
            for w in 0..QDF2_TOPK {
                if is_tok(cand_row[w]) {
                    z16 += (softcap(sc[w], cap) - m_ref).exp();
                }
            }
            let conf = if is_tok(bi) {
                (top - m_ref).exp() / (z16 + tail_term)
            } else {
                0.0
            };
            ids_out.push(bi.max(0) as u32);
            conf_out.push(conf);
            prev_s = bi;
        }
        (ids_out, conf_out)
    }

    /// Sampled CPU equivalent of `qdf2_select_sampled_kernel` for exact speculative rejection.
    fn select_sampled(
        &self,
        anchor_id: i32,
        cand: &[i32],
        tail_lse: &[f32],
        g: &[f32],
        n_drafts: usize,
        cap: f32,
        sampling: Qwen4SamplingParams,
        lane_seed: u64,
    ) -> (Vec<u32>, Vec<f32>, Vec<DraftTokenDist>) {
        if sampling.temperature <= 0.0 {
            let (ids, confs) = self.select(anchor_id, cand, tail_lse, g, n_drafts, cap);
            let dists = ids.iter().map(|&id| DraftTokenDist::one_hot(id)).collect();
            return (ids, confs, dists);
        }
        #[inline]
        fn softcap(v: f32, cap: f32) -> f32 {
            if cap > 0.0 {
                cap * (v / cap).tanh()
            } else {
                v
            }
        }
        #[inline]
        fn better(a: f32, ia: i32, b: f32, ib: i32) -> bool {
            a > b || (a == b && ia < ib)
        }
        #[inline]
        fn bf16_to_f32(lo: u8, hi: u8) -> f32 {
            f32::from_bits((u16::from_le_bytes([lo, hi]) as u32) << 16)
        }

        let vocab = self.vocab_size;
        let is_tok = |id: i32| id >= 0 && id != 0x7fff_ffff && (id as usize) < vocab;

        let mut ids_out = Vec::with_capacity(n_drafts);
        let mut conf_out = Vec::with_capacity(n_drafts);
        let mut dists_out = Vec::with_capacity(n_drafts);
        let mut pg = [0.0f32; QDF2_RANK];
        let mut sc = [f32::NEG_INFINITY; QDF2_TOPK];
        let mut cids = [-1i32; QDF2_TOPK];
        let mut prev_s = anchor_id;

        for d in 0..n_drafts {
            let prev = if d == 0 { anchor_id } else { prev_s };
            let g_row = &g[d * QDF2_RANK..(d + 1) * QDF2_RANK];
            if is_tok(prev) {
                let prow = self.pred_row(prev as usize);
                for k in 0..QDF2_RANK {
                    pg[k] = bf16_to_f32(prow[2 * k], prow[2 * k + 1]) * g_row[k];
                }
            } else {
                pg.fill(0.0);
            }

            let cand_row = &cand[d * 2 * QDF2_TOPK..(d + 1) * 2 * QDF2_TOPK];
            let mut bv = f32::NEG_INFINITY;
            let mut bi = 0x7fff_ffffi32;
            for w in 0..QDF2_TOPK {
                let id = cand_row[w];
                let base_logit = f32::from_bits(cand_row[QDF2_TOPK + w] as u32);
                let mut dot = 0.0f32;
                if is_tok(id) {
                    let srow = self.succ_row(id as usize);
                    for k in 0..QDF2_RANK {
                        dot = pg[k].mul_add(bf16_to_f32(srow[2 * k], srow[2 * k + 1]), dot);
                    }
                    cids[w] = id;
                } else {
                    cids[w] = -1;
                }
                let s = base_logit + dot;
                sc[w] = s;
                if better(s, id, bv, bi) {
                    bv = s;
                    bi = id;
                }
            }

            let top = softcap(bv, cap);
            let m_t = tail_lse[2 * d];
            let l_t = tail_lse[2 * d + 1];
            let (m_ref, tail_term) = if m_t.is_finite() && l_t > 0.0 {
                let mr = top.max(m_t);
                (mr, l_t * (m_t - mr).exp())
            } else {
                (top, 0.0)
            };
            let mut z16 = 0.0f32;
            for w in 0..QDF2_TOPK {
                if is_tok(cand_row[w]) {
                    z16 += (softcap(sc[w], cap) - m_ref).exp();
                }
            }
            let conf = if is_tok(bi) {
                (top - m_ref).exp() / (z16 + tail_term)
            } else {
                0.0
            };

            let step_seed = lane_seed ^ (((d + 1) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let (chosen, dist) =
                DraftTokenDist::sample_from_top16_logits(&cids, &sc, cap, sampling, step_seed);
            ids_out.push(chosen);
            conf_out.push(conf);
            dists_out.push(dist);
            prev_s = chosen as i32;
        }
        (ids_out, conf_out, dists_out)
    }
}

#[inline]
fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 255 {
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

fn bf16_bytes_to_f32_vec(bytes: &[u8], dtype: &str) -> Result<Vec<f32>> {
    match dtype {
        "BF16" => {
            if bytes.len() % 2 != 0 {
                bail!("odd BF16 byte length {}", bytes.len());
            }
            let n = bytes.len() / 2;
            let mut out = Vec::with_capacity(n);
            for c in bytes.chunks_exact(2) {
                let u = u16::from_le_bytes([c[0], c[1]]);
                out.push(f32::from_bits((u as u32) << 16));
            }
            Ok(out)
        }
        "F32" => {
            if bytes.len() % 4 != 0 {
                bail!("invalid F32 byte length {}", bytes.len());
            }
            let n = bytes.len() / 4;
            let mut out = Vec::with_capacity(n);
            for c in bytes.chunks_exact(4) {
                out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
            Ok(out)
        }
        other => bail!("unsupported Qwen4 DFlash2 tensor dtype '{other}'"),
    }
}

fn upload_f32(
    st: &mut SafetensorsView,
    name: &str,
    expected_elems: usize,
    stream: &CudaStream,
    total_vram: &mut u64,
) -> Result<DeviceBuf> {
    let (dtype, _shape, raw) = st.read_tensor(name)?;
    let v = bf16_bytes_to_f32_vec(&raw, &dtype)?;
    if v.len() != expected_elems {
        bail!("tensor '{name}' has {} elems, expected {expected_elems}", v.len());
    }
    let bytes = expected_elems * 4;
    let mut dev = DeviceBuf::alloc(bytes)?;
    *total_vram += bytes as u64;
    let raw_f32 = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, bytes) };
    dev.copy_from_host_async(raw_f32, stream)?;
    stream.sync()?;
    Ok(dev)
}

fn upload_bf16_raw(
    st: &mut SafetensorsView,
    name: &str,
    expected_elems: usize,
    staging: &mut Option<PinnedBuf>,
    stream: &CudaStream,
    total_vram: &mut u64,
) -> Result<DeviceBuf> {
    let (dtype, _shape, raw) = st.read_tensor(name)?;
    if dtype != "BF16" {
        bail!("tensor '{name}' expected BF16, got {dtype}");
    }
    let bytes = expected_elems * 2;
    if raw.len() != bytes {
        bail!("tensor '{name}' has {} bytes, expected {bytes}", raw.len());
    }
    let mut dev = DeviceBuf::alloc(bytes)?;
    *total_vram += bytes as u64;
    if let Some(ref mut stg) = staging {
        let chunk = stg.bytes();
        let mut off = 0usize;
        while off < bytes {
            let take = (bytes - off).min(chunk);
            stg.as_mut_slice()[..take].copy_from_slice(&raw[off..off + take]);
            dev.copy_range_h2d_async(off, &stg.as_slice()[..take], stream)?;
            stream.sync()?;
            off += take;
        }
    } else {
        dev.copy_from_host_async(&raw, stream)?;
        stream.sync()?;
    }
    Ok(dev)
}

fn upload_bf16_as_q8_soa(
    st: &mut SafetensorsView,
    name: &str,
    n_rows: usize,
    dim: usize,
    staging: &mut Option<PinnedBuf>,
    tmp_bf16: &mut Option<DeviceBuf>,
    stream: &CudaStream,
    total_vram: &mut u64,
) -> Result<DeviceBuf> {
    if dim == 0 || dim % 32 != 0 {
        bail!("tensor '{name}' dim={dim} must be a positive multiple of 32 for Q8_0 SoA");
    }
    let (dtype, shape, raw) = st.read_tensor(name)?;
    if dtype != "BF16" {
        bail!("tensor '{name}' expected BF16, got {dtype}");
    }
    if shape != [n_rows, dim] {
        bail!("tensor '{name}' shape {shape:?} != [{n_rows}, {dim}]");
    }
    let bf16_bytes = n_rows
        .checked_mul(dim)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| anyhow!("tensor '{name}' BF16 byte size overflow"))?;
    if raw.len() != bf16_bytes {
        bail!("tensor '{name}' has {} bytes, expected {bf16_bytes}", raw.len());
    }
    let q8_bytes = n_rows * (dim / 32) * 34;

    if let (Some(ref mut stg), Some(ref mut tmp)) = (staging.as_mut(), tmp_bf16.as_mut()) {
        if bf16_bytes > tmp.bytes() {
            bail!("tmp_bf16 buffer {} < {bf16_bytes} for '{name}'", tmp.bytes());
        }
        let chunk = stg.bytes();
        let mut off = 0usize;
        while off < bf16_bytes {
            let take = (bf16_bytes - off).min(chunk);
            stg.as_mut_slice()[..take].copy_from_slice(&raw[off..off + take]);
            tmp.copy_range_h2d_async(off, &stg.as_slice()[..take], stream)?;
            stream.sync()?;
            off += take;
        }
        let mut dev = DeviceBuf::alloc(q8_bytes)?;
        *total_vram += q8_bytes as u64;
        check(unsafe {
            ffi::barbatos_qdf2_quantize_bf16_to_q8_soa(
                tmp.as_ptr() as *const u16,
                dev.as_mut_ptr(),
                n_rows as i32,
                dim as i32,
                stream.raw(),
            )
        })?;
        stream.sync()?;
        return Ok(dev);
    }

    // Parallel CPU BF16 -> Q8_0 SoA quantization (avoids 72 MiB temporary GPU staging/tmp_bf16 spike on unified memory).
    let blocks_per_row = dim / 32;
    let qs_total = n_rows * dim;
    let mut soa = vec![0u8; q8_bytes];
    let (qs_all, ds_all) = soa.split_at_mut(qs_total);
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(n_rows.max(1));
    let rows_per_thread = n_rows.div_ceil(n_threads);
    std::thread::scope(|scope| {
        let mut qs_rest = qs_all;
        let mut ds_rest = ds_all;
        for t in 0..n_threads {
            let r0 = t * rows_per_thread;
            if r0 >= n_rows {
                break;
            }
            let r1 = (r0 + rows_per_thread).min(n_rows);
            let cnt = r1 - r0;
            let (qs_chunk, qs_tail) = qs_rest.split_at_mut(cnt * dim);
            let (ds_chunk, ds_tail) = ds_rest.split_at_mut(cnt * blocks_per_row * 2);
            qs_rest = qs_tail;
            ds_rest = ds_tail;
            let raw_ref = &raw[r0 * dim * 2..r1 * dim * 2];
            scope.spawn(move || {
                for lr in 0..cnt {
                    let src_row = &raw_ref[lr * dim * 2..(lr + 1) * dim * 2];
                    for b in 0..blocks_per_row {
                        let c0 = b * 32;
                        let mut vals = [0.0f32; 32];
                        let mut amax = 0.0f32;
                        for j in 0..32 {
                            let idx = (c0 + j) * 2;
                            let u = u16::from_le_bytes([src_row[idx], src_row[idx + 1]]);
                            let f = f32::from_bits((u as u32) << 16);
                            vals[j] = f;
                            let af = f.abs();
                            if af > amax {
                                amax = af;
                            }
                        }
                        let (d, inv_d) = if amax > 1e-30 {
                            (amax / 127.0, 127.0 / amax)
                        } else {
                            (0.0, 0.0)
                        };
                        let d16 = f32_to_f16_bits(d).to_le_bytes();
                        let bi = lr * blocks_per_row + b;
                        ds_chunk[bi * 2] = d16[0];
                        ds_chunk[bi * 2 + 1] = d16[1];
                        let qout = &mut qs_chunk[bi * 32..(bi + 1) * 32];
                        for j in 0..32 {
                            let q = (vals[j] * inv_d).round_ties_even().clamp(-127.0, 127.0) as i8;
                            qout[j] = q as u8;
                        }
                    }
                }
            });
        }
    });

    let mut dev = DeviceBuf::alloc(q8_bytes)?;
    *total_vram += q8_bytes as u64;
    dev.copy_from_host_async(&soa, stream)?;
    stream.sync()?;
    Ok(dev)
}

/// DFlash2 dense weight representation: default 16B-aligned SoA `Q8_0` or opt-in
/// native Blackwell 36B `NVFP4` (`BARBATOS_QWEN4_DFLASH2_NVFP4=1`, 262 -> 139 MiB).
pub enum Qwen4Dflash2Linear {
    Q8Soa(DeviceBuf),
    Nvfp4(Nvfp4DenseMatrix),
}

impl Qwen4Dflash2Linear {
    #[inline]
    fn as_q8_ptr(&self) -> Option<*const std::ffi::c_void> {
        match self {
            Self::Q8Soa(buf) => Some(buf.as_ptr()),
            Self::Nvfp4(_) => None,
        }
    }

    #[inline]
    fn as_nvfp4(&self) -> Option<&Nvfp4DenseMatrix> {
        match self {
            Self::Nvfp4(m) => Some(m),
            Self::Q8Soa(_) => None,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn upload_bf16_as_linear(
    st: &mut SafetensorsView,
    name: &str,
    n_rows: usize,
    dim: usize,
    use_nvfp4: bool,
    staging: &mut Option<PinnedBuf>,
    tmp_bf16: &mut Option<DeviceBuf>,
    stream: &CudaStream,
    total_vram: &mut u64,
) -> Result<Qwen4Dflash2Linear> {
    if !use_nvfp4 {
        let dev = upload_bf16_as_q8_soa(
            st, name, n_rows, dim, staging, tmp_bf16, stream, total_vram,
        )?;
        return Ok(Qwen4Dflash2Linear::Q8Soa(dev));
    }
    if dim == 0 || dim % 64 != 0 {
        bail!("tensor '{name}' dim={dim} must be a positive multiple of 64 for NVFP4");
    }
    let (dtype, shape, raw) = st.read_tensor(name)?;
    if dtype != "BF16" {
        bail!("tensor '{name}' expected BF16, got {dtype}");
    }
    if shape != [n_rows, dim] {
        bail!("tensor '{name}' shape {shape:?} != [{n_rows}, {dim}]");
    }
    let vals = bf16_bytes_to_f32_vec(&raw, &dtype)?;
    let (nv_bytes, global_scale) =
        crate::qwen4::nvfp4_dense::f32_to_nvfp4_blocks(&vals, n_rows, dim)
            .map_err(|e| anyhow!("NVFP4 quantize '{name}': {e}"))?;
    let mut buf = DeviceBuf::alloc(nv_bytes.len())?;
    *total_vram += nv_bytes.len() as u64;
    buf.copy_from_host_async(&nv_bytes, stream)?;
    stream.sync()?;
    Ok(Qwen4Dflash2Linear::Nvfp4(Nvfp4DenseMatrix {
        buf,
        global_scale,
        out_dim: n_rows,
        in_dim: dim,
    }))
}

pub struct Qwen4Dflash2LayerWeights {
    pub wq: Qwen4Dflash2Linear,   // Q8_0 SoA or NVFP4 [2048, 2048]
    pub wk: Qwen4Dflash2Linear,   // Q8_0 SoA or NVFP4 [256, 2048]
    pub wv: Qwen4Dflash2Linear,   // Q8_0 SoA or NVFP4 [256, 2048]
    pub wo: Qwen4Dflash2Linear,   // Q8_0 SoA or NVFP4 [2048, 2048]
    pub gate: Qwen4Dflash2Linear, // Q8_0 SoA or NVFP4 [6144, 2048]
    pub up: Qwen4Dflash2Linear,   // Q8_0 SoA or NVFP4 [6144, 2048]
    pub down: Qwen4Dflash2Linear, // Q8_0 SoA or NVFP4 [2048, 6144]
    pub conv_a: DeviceBuf,        // SoA Q8_0 [512, 2048]
    pub conv_f: DeviceBuf,        // SoA Q8_0 [512, 2048]
    pub base_a: DeviceBuf,        // F32 [4 * 2048]
    pub base_f: DeviceBuf,        // F32 [4 * 2048]
    pub attn_norm: DeviceBuf,     // F32 [2048]
    pub post_norm: DeviceBuf,     // F32 [2048]
    pub q_norm: DeviceBuf,        // F32 [128]
    pub k_norm: DeviceBuf,        // F32 [128]
}

pub struct Qwen4Dflash2Weights {
    pub cfg: Qwen4Dflash2Config,
    pub target_layers: [usize; QDF2_TAPS],
    pub total_vram_bytes: u64,
    pub load_elapsed_ms: u64,
    pub nvfp4_enabled: bool,

    pub fc: Qwen4Dflash2Linear,     // Q8_0 SoA or NVFP4 [2048, 10240]
    pub hidden_norm: DeviceBuf,     // F32 [2048]
    pub norm: DeviceBuf,            // F32 [2048]
    pub mask_vec: DeviceBuf,        // F32 [2048]
    pub selector_hidden: DeviceBuf,        // BF16 [256, 2048]
    pub selector_pred: Option<DeviceBuf>,  // GPU BF16 [248320, 256] (None when CPU-mmap selector enabled)
    pub selector_succ: Option<DeviceBuf>,  // GPU BF16 [248320, 256] (None when CPU-mmap selector enabled)
    pub cpu_selector: Option<CpuSelectorTables>,
    pub layers: Vec<Qwen4Dflash2LayerWeights>,
}

impl Qwen4Dflash2Weights {
    pub fn load(dir: &Path, target_weights: &Qwen4Weights, stream: &CudaStream) -> Result<Self> {
        let t0 = Instant::now();
        let cfg_path = dir.join("config.json");
        let cfg_str = std::fs::read_to_string(&cfg_path)
            .with_context(|| format!("reading {}", cfg_path.display()))?;
        let cfg: Qwen4Dflash2Config = serde_json::from_str(&cfg_str)
            .with_context(|| format!("parsing {}", cfg_path.display()))?;

        if cfg.hidden_size != QDF2_WIDTH
            || cfg.num_attention_heads != QDF2_HEADS
            || cfg.num_key_value_heads != QDF2_KV_HEADS
            || cfg.head_dim != QDF2_HEAD_DIM
            || cfg.dflash_config.block_size != QDF2_BLOCK
            || cfg.dflash_config.target_layer_ids.len() != QDF2_TAPS
            || cfg.dflash_config.selector_rank != QDF2_RANK
            || cfg.dflash_config.selector_top_k != QDF2_TOPK
        {
            bail!(
                "Qwen4 DFlash2 geometry mismatch in {}: H={}, heads={}/{}, D={}, block={}, taps={:?}",
                dir.display(),
                cfg.hidden_size,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.head_dim,
                cfg.dflash_config.block_size,
                cfg.dflash_config.target_layer_ids
            );
        }
        let mut target_layers = [0usize; QDF2_TAPS];
        for (i, &lid) in cfg.dflash_config.target_layer_ids.iter().enumerate() {
            target_layers[i] = lid;
        }

        let mut st = SafetensorsView::open(&dir.join("model.safetensors"))?;
        let nvfp4_enabled = qdf2_nvfp4_enabled();
        let use_cpu_quant = cfg!(target_os = "macos");
        let (mut staging, mut tmp_bf16) = if use_cpu_quant {
            (None, None)
        } else {
            let max_bf16_elems = if nvfp4_enabled {
                // Only conv_a/conv_f [512, 2048] use GPU Q8_0 quant when NVFP4 is enabled.
                QDF2_DYN * QDF2_WIDTH
            } else {
                (QDF2_WIDTH * (QDF2_TAPS * QDF2_WIDTH)).max(cfg.intermediate_size * QDF2_WIDTH)
            };
            (
                Some(PinnedBuf::alloc(32 * 1024 * 1024)?),
                Some(DeviceBuf::alloc(max_bf16_elems * 2)?),
            )
        };
        let mut total_vram = 0u64;

        let fc = upload_bf16_as_linear(
            &mut st,
            "fc.weight",
            QDF2_WIDTH,
            QDF2_TAPS * QDF2_WIDTH,
            nvfp4_enabled,
            &mut staging,
            &mut tmp_bf16,
            stream,
            &mut total_vram,
        )?;
        let hidden_norm =
            upload_f32(&mut st, "hidden_norm.weight", QDF2_WIDTH, stream, &mut total_vram)?;
        let norm = upload_f32(&mut st, "norm.weight", QDF2_WIDTH, stream, &mut total_vram)?;
        let selector_hidden = upload_bf16_raw(
            &mut st,
            "candidate_selector.hidden_projection.weight",
            QDF2_RANK * QDF2_WIDTH,
            &mut staging,
            stream,
            &mut total_vram,
        )?;
        let use_cpu_select = std::env::var("BARBATOS_QWEN4_DFLASH2_CPU_SELECT")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(cfg!(target_os = "macos"));
        let (selector_pred, selector_succ, cpu_selector) = if use_cpu_select {
            let cpu = CpuSelectorTables::open(&mut st, cfg.vocab_size)?;
            (None, None, Some(cpu))
        } else {
            let pred = upload_bf16_raw(
                &mut st,
                "candidate_selector.predecessor_codebook",
                cfg.vocab_size * QDF2_RANK,
                &mut staging,
                stream,
                &mut total_vram,
            )?;
            let succ = upload_bf16_raw(
                &mut st,
                "candidate_selector.successor_codebook",
                cfg.vocab_size * QDF2_RANK,
                &mut staging,
                stream,
                &mut total_vram,
            )?;
            (Some(pred), Some(succ), None)
        };

        let n_ff = cfg.intermediate_size;
        let q_dim = QDF2_HEADS * QDF2_HEAD_DIM;
        let kv_dim = QDF2_KV_HEADS * QDF2_HEAD_DIM;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("layers.{l}");
            layers.push(Qwen4Dflash2LayerWeights {
                wq: upload_bf16_as_linear(&mut st, &format!("{p}.self_attn.q_proj.weight"), q_dim, QDF2_WIDTH, nvfp4_enabled, &mut staging, &mut tmp_bf16, stream, &mut total_vram)?,
                wk: upload_bf16_as_linear(&mut st, &format!("{p}.self_attn.k_proj.weight"), kv_dim, QDF2_WIDTH, nvfp4_enabled, &mut staging, &mut tmp_bf16, stream, &mut total_vram)?,
                wv: upload_bf16_as_linear(&mut st, &format!("{p}.self_attn.v_proj.weight"), kv_dim, QDF2_WIDTH, nvfp4_enabled, &mut staging, &mut tmp_bf16, stream, &mut total_vram)?,
                wo: upload_bf16_as_linear(&mut st, &format!("{p}.self_attn.o_proj.weight"), QDF2_WIDTH, q_dim, nvfp4_enabled, &mut staging, &mut tmp_bf16, stream, &mut total_vram)?,
                gate: upload_bf16_as_linear(&mut st, &format!("{p}.mlp.gate_proj.weight"), n_ff, QDF2_WIDTH, nvfp4_enabled, &mut staging, &mut tmp_bf16, stream, &mut total_vram)?,
                up: upload_bf16_as_linear(&mut st, &format!("{p}.mlp.up_proj.weight"), n_ff, QDF2_WIDTH, nvfp4_enabled, &mut staging, &mut tmp_bf16, stream, &mut total_vram)?,
                down: upload_bf16_as_linear(&mut st, &format!("{p}.mlp.down_proj.weight"), QDF2_WIDTH, n_ff, nvfp4_enabled, &mut staging, &mut tmp_bf16, stream, &mut total_vram)?,
                conv_a: upload_bf16_as_q8_soa(&mut st, &format!("{p}.attention_conv.kernel_projection.weight"), QDF2_DYN, QDF2_WIDTH, &mut staging, &mut tmp_bf16, stream, &mut total_vram)?,
                conv_f: upload_bf16_as_q8_soa(&mut st, &format!("{p}.mlp_conv.kernel_projection.weight"), QDF2_DYN, QDF2_WIDTH, &mut staging, &mut tmp_bf16, stream, &mut total_vram)?,
                base_a: upload_f32(&mut st, &format!("{p}.attention_conv.base_kernel"), 4 * QDF2_WIDTH, stream, &mut total_vram)?,
                base_f: upload_f32(&mut st, &format!("{p}.mlp_conv.base_kernel"), 4 * QDF2_WIDTH, stream, &mut total_vram)?,
                attn_norm: upload_f32(&mut st, &format!("{p}.input_layernorm.weight"), QDF2_WIDTH, stream, &mut total_vram)?,
                post_norm: upload_f32(&mut st, &format!("{p}.post_attention_layernorm.weight"), QDF2_WIDTH, stream, &mut total_vram)?,
                q_norm: upload_f32(&mut st, &format!("{p}.self_attn.q_norm.weight"), QDF2_HEAD_DIM, stream, &mut total_vram)?,
                k_norm: upload_f32(&mut st, &format!("{p}.self_attn.k_norm.weight"), QDF2_HEAD_DIM, stream, &mut total_vram)?,
            });
        }

        let mut mask_vec = DeviceBuf::alloc(QDF2_WIDTH * 4)?;
        total_vram += (QDF2_WIDTH * 4) as u64;
        if let Some(ref te_dev) = target_weights.token_embd {
            check(unsafe {
                ffi::barbatos_qdf2_make_mask(
                    te_dev.as_ptr() as *const u16,
                    cfg.dflash_config.mask_token_id as i32,
                    mask_vec.as_mut_ptr() as *mut f32,
                    stream.raw(),
                )
            })?;
        } else {
            let mut host_mask = vec![0.0f32; QDF2_WIDTH];
            target_weights
                .pack
                .read_token_embd_rows_f32(&[cfg.dflash_config.mask_token_id], &mut host_mask)?;
            let bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(host_mask.as_ptr() as *const u8, QDF2_WIDTH * 4)
            };
            mask_vec.copy_from_host_async(bytes, stream)?;
        }
        stream.sync()?;

        if nvfp4_enabled {
            tracing::info!(
                vram_mib = total_vram as f64 / (1024.0 * 1024.0),
                elapsed_ms = t0.elapsed().as_millis() as u64,
                "loaded Qwen4 DFlash2 weights in NVFP4 dense mode (BARBATOS_QWEN4_DFLASH2_NVFP4=1)"
            );
        }

        Ok(Self {
            cfg,
            target_layers,
            total_vram_bytes: total_vram,
            load_elapsed_ms: t0.elapsed().as_millis() as u64,
            nvfp4_enabled,
            fc,
            hidden_norm,
            norm,
            mask_vec,
            selector_hidden,
            selector_pred,
            selector_succ,
            cpu_selector,
            layers,
        })
    }
}

struct Qdf2RingSnap {
    k_ring: Vec<DeviceBuf>,
    v_ring: Vec<DeviceBuf>,
    lo: i64,
    hi: i64,
    pos: usize,
}

/// Per-slot 5-layer FP16 sliding-window KV ring (~20 MiB VRAM total!).
pub struct Qwen4Dflash2SlotState {
    pub slot_uid: u64,
    pub cap: usize,
    pub k_ring: Vec<DeviceBuf>,
    pub v_ring: Vec<DeviceBuf>,
    pub lo: i64,
    pub hi: i64,
    /// Optional system-prompt prefix snapshot of this slot's KV ring (~20 MiB) so warm prefix hits stay spec-hot!
    prefix_snap: Option<Qdf2RingSnap>,
    /// Separate rolling conversation prefix snapshot so `save_conv_snap` never clobbers `prefix_snap`!
    conv_snap: Option<Qdf2RingSnap>,
}

impl Qwen4Dflash2SlotState {
    pub fn alloc(n_layers: usize, stream: &CudaStream) -> Result<Self> {
        let cap = QDF2_RING_CAP;
        let ring_bytes = cap * QDF2_KV_HEADS * QDF2_HEAD_DIM * 2;
        let mut k_ring = Vec::with_capacity(n_layers);
        let mut v_ring = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            let mut k = DeviceBuf::alloc(ring_bytes)?;
            let mut v = DeviceBuf::alloc(ring_bytes)?;
            k.zero_async(stream)?;
            v.zero_async(stream)?;
            k_ring.push(k);
            v_ring.push(v);
        }
        stream.sync()?;
        Ok(Self {
            slot_uid: NEXT_QDF2_SLOT_UID.fetch_add(1, Ordering::Relaxed),
            cap,
            k_ring,
            v_ring,
            lo: 0,
            hi: 0,
            prefix_snap: None,
            conv_snap: None,
        })
    }

    pub fn identity_key(&self) -> u64 {
        self.k_ring.first().map(|b| b.device_addr()).unwrap_or(0)
    }

    pub fn reset(&mut self) {
        self.lo = 0;
        self.hi = 0;
    }

    pub fn invalidate_snaps(&mut self) {
        if let Some(ref mut s) = self.prefix_snap {
            s.pos = 0;
        }
        if let Some(ref mut s) = self.conv_snap {
            s.pos = 0;
        }
    }

    pub fn invalidate_conv_snap(&mut self) {
        if let Some(ref mut s) = self.conv_snap {
            s.pos = 0;
        }
    }

    pub fn note(&mut self, pos0: usize, rows: usize) {
        let (lo, hi) = ring_note_bounds(self.lo, self.hi, self.cap, pos0, rows);
        self.lo = lo;
        self.hi = hi;
    }

    pub fn truncate_hi(&mut self, new_hi: usize) {
        let (lo, hi) = ring_truncate_hi_bounds(self.lo, self.hi, new_hi);
        self.lo = lo;
        self.hi = hi;
    }

    pub fn can_draft(&self, pos: usize) -> bool {
        can_draft_bounds(self.lo, self.hi, pos, qdf2_min_warm())
    }

    fn save_ring_snap(
        target: &mut Option<Qdf2RingSnap>,
        k_ring: &[DeviceBuf],
        v_ring: &[DeviceBuf],
        lo: i64,
        hi: i64,
        snap_pos: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        if snap_pos == 0 {
            return Ok(());
        }
        if target.is_none() {
            let needed: u64 = k_ring
                .iter()
                .chain(v_ring.iter())
                .map(|b| b.bytes() as u64)
                .sum();
            let min_free = crate::qwen4::graphs::snap_alloc_min_free_bytes();
            if !crate::qwen4::graphs::has_free_vram_for_alloc(needed, min_free) {
                tracing::warn!(
                    needed_mib = needed / (1024 * 1024),
                    free_mib = crate::qwen4::graphs::cuda_free_vram_bytes().unwrap_or(0) / (1024 * 1024),
                    min_free_mib = min_free / (1024 * 1024),
                    "skipping optional DFlash2 ring snapshot allocation to preserve GPU VRAM reserve"
                );
                return Ok(());
            }
            let alloc_res: barbatos_cuda_sys::Result<(Vec<DeviceBuf>, Vec<DeviceBuf>)> = (|| {
                let mut ks = Vec::with_capacity(k_ring.len());
                let mut vs = Vec::with_capacity(v_ring.len());
                for (k, v) in k_ring.iter().zip(v_ring.iter()) {
                    ks.push(DeviceBuf::alloc(k.bytes())?);
                    vs.push(DeviceBuf::alloc(v.bytes())?);
                }
                Ok((ks, vs))
            })();
            let (ks, vs) = match alloc_res {
                Ok(bufs) => bufs,
                Err(e) => {
                    tracing::warn!(
                        needed_mib = needed / (1024 * 1024),
                        error = %e,
                        "skipping optional DFlash2 ring snapshot allocation after GPU allocation failure"
                    );
                    return Ok(());
                }
            };
            *target = Some(Qdf2RingSnap {
                k_ring: ks,
                v_ring: vs,
                lo,
                hi,
                pos: snap_pos,
            });
        }
        let snap = target.as_mut().unwrap();
        for (dst, src) in snap.k_ring.iter_mut().zip(k_ring.iter()) {
            dst.copy_from_device_async(src, stream)?;
        }
        for (dst, src) in snap.v_ring.iter_mut().zip(v_ring.iter()) {
            dst.copy_from_device_async(src, stream)?;
        }
        snap.lo = lo;
        snap.hi = hi;
        snap.pos = snap_pos;
        Ok(())
    }

    fn restore_ring_snap(
        src_snap: &Option<Qdf2RingSnap>,
        k_ring: &mut [DeviceBuf],
        v_ring: &mut [DeviceBuf],
        lo: &mut i64,
        hi: &mut i64,
        expected_pos: usize,
        stream: &CudaStream,
    ) -> Result<bool> {
        let Some(ref snap) = src_snap else {
            return Ok(false);
        };
        if snap.pos == 0 || snap.pos != expected_pos {
            return Ok(false);
        }
        for (dst, src) in k_ring.iter_mut().zip(snap.k_ring.iter()) {
            dst.copy_from_device_async(src, stream)?;
        }
        for (dst, src) in v_ring.iter_mut().zip(snap.v_ring.iter()) {
            dst.copy_from_device_async(src, stream)?;
        }
        *lo = snap.lo;
        *hi = snap.hi;
        Ok(true)
    }

    pub fn save_prefix_snap(&mut self, snap_pos: usize, stream: &CudaStream) -> Result<()> {
        Self::save_ring_snap(
            &mut self.prefix_snap,
            &self.k_ring,
            &self.v_ring,
            self.lo,
            self.hi,
            snap_pos,
            stream,
        )
    }

    pub fn restore_prefix_snap(&mut self, expected_pos: usize, stream: &CudaStream) -> Result<bool> {
        Self::restore_ring_snap(
            &self.prefix_snap,
            &mut self.k_ring,
            &mut self.v_ring,
            &mut self.lo,
            &mut self.hi,
            expected_pos,
            stream,
        )
    }

    pub fn save_conv_snap(&mut self, snap_pos: usize, stream: &CudaStream) -> Result<()> {
        Self::save_ring_snap(
            &mut self.conv_snap,
            &self.k_ring,
            &self.v_ring,
            self.lo,
            self.hi,
            snap_pos,
            stream,
        )
    }

    pub fn restore_conv_snap(&mut self, expected_pos: usize, stream: &CudaStream) -> Result<bool> {
        Self::restore_ring_snap(
            &self.conv_snap,
            &mut self.k_ring,
            &mut self.v_ring,
            &mut self.lo,
            &mut self.hi,
            expected_pos,
            stream,
        )
    }
}

/// GPU-resident Qwen4 DFlash2 speculative engine with CUDA Graph capture.
pub struct Qwen4Dflash2Runtime {
    pub(crate) graph_probe: crate::qwen4::graph_probe::Probe,
    pub dflash2_uid: u64,
    pub weights: Qwen4Dflash2Weights,
    pub tap_mode: Qwen4TapMode,
    pub tap_first_pass: bool,
    max_exec_rows: usize,
    /// Target tap capture buffer `[5, max_exec_rows, 2048]` FP32.
    pub tap_buf: DeviceBuf,

    // Context commit scratch
    tap_q8: DeviceBuf, // [QWEN4_MAX_EXEC_ROWS, 320] SmemQ8_1
    c_raw: DeviceBuf,  // [QWEN4_MAX_EXEC_ROWS, 2048] F32

    // Block-8 draft scratch, sized to the active policy before graph capture.
    x: DeviceBuf,        // [B*8, 2048] F32
    xn: DeviceBuf,       // [B*8, 2048] F32
    z: DeviceBuf,        // [B*8, 2048] F32
    dyn_buf: DeviceBuf,  // [B*8, 512] F32
    q: DeviceBuf,        // [B*8, 2048] F32
    q_rot: DeviceBuf,    // [B*8, 2048] F32
    kb: DeviceBuf,       // [QWEN4_MAX_EXEC_ROWS, 256] F32
    vb: DeviceBuf,       // [QWEN4_MAX_EXEC_ROWS, 256] F32
    mlp_h: DeviceBuf,    // [B*8, 6144] F32
    mlp_up: Option<DeviceBuf>, // [B*8, 6144] F32 (allocated only when NVFP4 DFlash2 weights are active)
    nvfp4_scratch: Option<DeviceBuf>, // NVFP4 activation quant scratch (allocated only when NVFP4 active)
    act_q8: DeviceBuf,   // [QWEN4_MAX_EXEC_ROWS, max_q8_blocks] SmemQ8_1
    hd: DeviceBuf,       // [MAX_BATCH_DRAFTS, 2048] F32
    g: DeviceBuf,        // [MAX_BATCH_DRAFTS, 256] F32
    logits: DeviceBuf,   // [MAX_BATCH_DRAFTS, 248320] F32
    top_scr: DeviceBuf,  // [MAX_BATCH_DRAFTS, chunks, 17] float2
    cand: DeviceBuf,     // [MAX_BATCH_DRAFTS, 32] i32
    tail_lse: DeviceBuf, // [MAX_BATCH_DRAFTS, 2] f32

    // Device & pinned I/O (zero pageable H2D/D2H on hot path!)
    meta_dev: DeviceBuf,         // [B * 3] i32: {anchor_id, pos0, lo}
    anchor_embd_bf16: DeviceBuf, // [B, 2048] u16: fallback when target token_embd is Q8_0/CPU
    anchor_zero_meta: DeviceBuf, // [1] i32 = 0 for single-row fallback path
    ids_dev: DeviceBuf,          // [MAX_BATCH_DRAFTS] i32
    conf_dev: DeviceBuf,         // [MAX_BATCH_DRAFTS] f32
    k_rings_dev: DeviceBuf,      // [n_layers * B] u64 (draft path)
    v_rings_dev: DeviceBuf,      // [n_layers * B] u64 (draft path)
    meta_pinned: PinnedBuf,      // [B * 3] i32
    ids_pinned: PinnedBuf,       // [MAX_BATCH_DRAFTS] i32
    conf_pinned: PinnedBuf,      // [MAX_BATCH_DRAFTS] f32
    rings_pinned: PinnedBuf,     // [n_layers * B * 2] u64 (draft path)

    // Sampled draft selector staging for exact speculative rejection (tiny: ~6 KiB total)
    draft_sample_params_dev: DeviceBuf,     // [B] SampleTopKpParamsGpu
    draft_sample_params_pinned: PinnedBuf,  // [B] SampleTopKpParamsGpu
    draft_q_ids_dev: DeviceBuf,             // [MAX_BATCH_DRAFTS, 16] i32
    draft_q_probs_dev: DeviceBuf,           // [MAX_BATCH_DRAFTS, 16] f32
    draft_q_ids_pinned: PinnedBuf,          // [MAX_BATCH_DRAFTS, 16] i32
    draft_q_probs_pinned: PinnedBuf,        // [MAX_BATCH_DRAFTS, 16] f32
    cached_pen_ptrs: Option<(usize, usize, usize)>,

    // Dedicated commit-taps staging buffers (disjoint from draft_block_many pinned/device staging
    // so async post-sync commit_taps_batch can overlap safely with the next draft_block_many H2D!)
    k_norm_ptrs_dev: DeviceBuf,      // [n_layers] u64 (static, uploaded once)
    commit_meta_dev: DeviceBuf,      // [QDF2_MAX_COMMIT_ROWS * 3] i32: {src_row, dst_pos, lane_idx}
    commit_meta_pinned: PinnedBuf,   // [QDF2_MAX_COMMIT_ROWS * 3] i32
    commit_k_rings_dev: DeviceBuf,   // [n_layers * QDF2_MAX_COMMIT_LANES] u64
    commit_v_rings_dev: DeviceBuf,   // [n_layers * QDF2_MAX_COMMIT_LANES] u64
    commit_rings_pinned: PinnedBuf,  // [n_layers * QDF2_MAX_COMMIT_LANES * 2] u64

    // Fork/join side stream & notiming events for parallel lm_head || selector_hidden inside captured graphs
    side_stream: CudaStream,
    ev_fork: CudaEvent,
    ev_join: CudaEvent,

    // Optional L2-resident compact draft head (Q8_0 SoA 32K=68 MiB or NVFP4 64K=72 MiB!)
    // plus optional col_map mapping compact columns -> full vocab IDs and O(1) inverse tok_to_col map.
    draft_head_q8_soa: Option<(DeviceBuf, usize)>,
    draft_head_nvfp4: Option<(Nvfp4DenseMatrix, usize)>,
    draft_head_col_map: Option<DeviceBuf>,
    draft_head_tok_to_col: Option<DeviceBuf>,
    draft_head_init_done: bool,

    // Slot-UID-agnostic draft CUDA Graphs keyed by `(batch, n_drafts, short_head, flags)` for all enabled batch widths.
    draft_many_graphs: DraftCache<CudaGraphExec, QDF2_MAX_BATCH_DRAFT_GRAPH_CACHE>,
    // Slot-UID-agnostic tap-commit CUDA Graphs keyed by `(ring_stride, total_rows, cap0)`.
    // On CUDA `ring_stride == QDF2_MAX_COMMIT_LANES` (24), so all B=1..=24 share ONE compact bank!
    commit_taps_graphs: HashMap<(usize, usize, usize), CudaGraphExec>,
    pub graph_captures: u64,
    pub graph_replays: u64,
    pub total_steps: u64,
    pub total_accepted_tokens: u64,
    pub batch_stats: Qwen4Dflash2BatchStats,
}

/// Per-batch-size DFlash2 acceptance counters (`steps` = per-lane verified blocks,
/// matching `total_steps` / `total_accepted_tokens` so sums across buckets equal global totals).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Qwen4Dflash2BucketStat {
    pub steps: u64,
    pub accepted: u64,
}

impl Qwen4Dflash2BucketStat {
    #[inline]
    pub fn record(&mut self, accepted_tokens: u64) {
        self.steps += 1;
        self.accepted += accepted_tokens;
    }

    #[inline]
    pub fn mean_accept_len(&self) -> f64 {
        if self.steps > 0 {
            ((self.accepted as f64 / self.steps as f64) * 100.0).round() / 100.0
        } else {
            0.0
        }
    }

    pub fn to_json_value(&self) -> serde_json::Value {
        serde_json::json!({
            "steps": self.steps,
            "accepted": self.accepted,
            "mean_accept_len": self.mean_accept_len(),
        })
    }
}

/// Additive per-batch-size DFlash2 acceptance telemetry buckets matching Blackwell's
/// adaptive draft-cap tiers (`B=1`, `B=2..=6`, `B=7..=8`, `B=9..=12`, `B=13..=16`, `B=17..=24`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Qwen4Dflash2BatchStats {
    pub b1: Qwen4Dflash2BucketStat,
    pub b2_6: Qwen4Dflash2BucketStat,
    pub b7_8: Qwen4Dflash2BucketStat,
    pub b9_12: Qwen4Dflash2BucketStat,
    pub b13_16: Qwen4Dflash2BucketStat,
    pub b17_24: Qwen4Dflash2BucketStat,
}

impl Qwen4Dflash2BatchStats {
    /// Record one lane's verified block (`accepted_tokens` committed tokens) executed at batch width `b_len`.
    #[inline]
    pub fn record_lane(&mut self, b_len: usize, accepted_tokens: u64) {
        match b_len {
            0 => {}
            1 => self.b1.record(accepted_tokens),
            2..=6 => self.b2_6.record(accepted_tokens),
            7..=8 => self.b7_8.record(accepted_tokens),
            9..=12 => self.b9_12.record(accepted_tokens),
            13..=16 => self.b13_16.record(accepted_tokens),
            _ => self.b17_24.record(accepted_tokens),
        }
    }

    pub fn to_json_value(&self) -> serde_json::Value {
        serde_json::json!({
            "b1": self.b1.to_json_value(),
            "b2_6": self.b2_6.to_json_value(),
            "b7_8": self.b7_8.to_json_value(),
            "b9_12": self.b9_12.to_json_value(),
            "b13_16": self.b13_16.to_json_value(),
            "b17_24": self.b17_24.to_json_value(),
        })
    }
}
const QDF2_MAX_BATCH_DRAFT_GRAPH_CACHE: usize = 32;
const QDF2_MAX_COMMIT_GRAPH_CACHE: usize = 64;
const QDF2_COMMIT_GRAPH_MAX_ROWS: usize = 64;

#[inline]
pub(crate) fn commit_taps_ring_stride(is_cuda: bool, batch: usize) -> usize {
    if is_cuda {
        QDF2_MAX_COMMIT_LANES
    } else {
        batch
    }
}

#[inline]
pub(crate) fn commit_taps_graph_eligible(
    supports_graphs: bool,
    graphs_enabled: bool,
    total_rows: usize,
) -> bool {
    supports_graphs && graphs_enabled && total_rows > 0 && total_rows <= QDF2_COMMIT_GRAPH_MAX_ROWS
}

/// Dispatch `out_f32 = W * x_q8_1` for either Q8_0 SoA or NVFP4 DFlash2 linear weights.
#[allow(clippy::too_many_arguments)]
#[inline]
fn qdf2_linear_q8_1_f32(
    w: &Qwen4Dflash2Linear,
    x_q8_1: *const std::ffi::c_void,
    out_f32: *mut f32,
    rows: i32,
    out_dim: i32,
    in_dim: i32,
    nvfp4_scratch: Option<&mut DeviceBuf>,
    st: *mut std::ffi::c_void,
) -> Result<()> {
    match w {
        Qwen4Dflash2Linear::Q8Soa(buf) => {
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    buf.as_ptr(),
                    x_q8_1,
                    out_f32,
                    rows,
                    out_dim,
                    in_dim,
                    st,
                )
            })?;
        }
        Qwen4Dflash2Linear::Nvfp4(mat) => {
            #[cfg(target_os = "linux")]
            {
                let scr = nvfp4_scratch
                    .ok_or_else(|| anyhow!("missing NVFP4 scratch buffer for DFlash2 GEMM"))?;
                check(unsafe {
                    ffi::barbatos_qwen4_nvfp4_dense_gemm_q8_1_f32(
                        mat.buf.as_ptr(),
                        mat.global_scale,
                        x_q8_1,
                        out_f32,
                        rows,
                        out_dim,
                        in_dim,
                        scr.as_mut_ptr(),
                        st,
                    )
                })?;
            }
            #[cfg(not(target_os = "linux"))]
            {
                let _ = (mat, nvfp4_scratch);
                bail!("NVFP4 DFlash2 dense weights are only supported on Linux CUDA");
            }
        }
    }
    Ok(())
}

/// Dispatch `out_f32 = W_nvfp4 * x_f32` (FP32 activations).
#[allow(clippy::too_many_arguments)]
#[inline]
fn qdf2_nvfp4_f32(
    mat: &Nvfp4DenseMatrix,
    x_f32: *const f32,
    out_f32: *mut f32,
    rows: i32,
    out_dim: i32,
    in_dim: i32,
    nvfp4_scratch: Option<&mut DeviceBuf>,
    st: *mut std::ffi::c_void,
) -> Result<()> {
    #[cfg(target_os = "linux")]
    {
        let scr = nvfp4_scratch
            .ok_or_else(|| anyhow!("missing NVFP4 scratch buffer for DFlash2 FP32 GEMM"))?;
        check(unsafe {
            ffi::barbatos_qwen4_nvfp4_dense_gemm_f32(
                mat.buf.as_ptr(),
                mat.global_scale,
                x_f32,
                out_f32,
                rows,
                out_dim,
                in_dim,
                scr.as_mut_ptr(),
                st,
            )
        })?;
        Ok(())
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (mat, x_f32, out_f32, rows, out_dim, in_dim, nvfp4_scratch, st);
        bail!("NVFP4 DFlash2 dense weights are only supported on Linux CUDA");
    }
}

impl Qwen4Dflash2Runtime {
    /// Record one lane's verified DFlash2 block into both global and per-`B`-bucket counters.
    #[inline]
    pub fn record_accept(&mut self, b_len: usize, accepted_tokens: u64) {
        self.total_steps += 1;
        self.total_accepted_tokens += accepted_tokens;
        self.batch_stats.record_lane(b_len, accepted_tokens);
    }
    /// Clears cached DFlash2 slot-agnostic CUDA Graphs to reclaim driver memory.
    pub fn clear_cached_graphs(&mut self) -> usize {
        let n = self.draft_many_graphs.len() + self.commit_taps_graphs.len();
        self.draft_many_graphs.clear();
        self.commit_taps_graphs.clear();
        n
    }
    pub fn new(weights: Qwen4Dflash2Weights) -> Result<Self> {
        Self::new_with_max_rows(weights, QWEN4_MAX_EXEC_ROWS)
    }

    pub fn new_with_max_rows(weights: Qwen4Dflash2Weights, max_exec_rows: usize) -> Result<Self> {
        let max_rows = max_exec_rows.clamp(QDF2_BLOCK, QWEN4_MAX_EXEC_ROWS);
        let n_ff = weights.cfg.intermediate_size;
        let n_vocab = weights.cfg.vocab_size;
        let n_layers = weights.layers.len().max(1);
        let chunks = n_vocab.div_ceil(QDF2_TOP_CHUNK);
        let max_q8_blocks = (n_ff / 32).max(QDF2_WIDTH / 32);
        let max_batch = crate::qwen4::qwen4_batch_spec_max_b();
        let max_blk_rows = max_batch * QDF2_BLOCK;
        // Draft kernels consume a full eight-position block per lane, even
        // with one proposal. At B=16 this needs 128 rows even if prefill is 32.
        let work_rows = max_rows.max(max_blk_rows);
        let kv_rows = kv_workspace_rows(max_rows, n_layers, max_blk_rows);
        let max_draft_rows = QDF2_MAX_BATCH_DRAFTS.max(QDF2_MAX_DRAFTS);

        let tap_buf = DeviceBuf::alloc(QDF2_TAPS * max_rows * QDF2_WIDTH * 4)?;
        let tap_q8 = DeviceBuf::alloc(max_rows * (QDF2_TAPS * QDF2_WIDTH / 32) * 48)?;
        let c_raw = DeviceBuf::alloc(max_rows * QDF2_WIDTH * 4)?;

        let x = DeviceBuf::alloc(max_blk_rows * QDF2_WIDTH * 4)?;
        let xn = DeviceBuf::alloc(max_blk_rows * QDF2_WIDTH * 4)?;
        let z = DeviceBuf::alloc(max_blk_rows * QDF2_WIDTH * 4)?;
        let dyn_buf = DeviceBuf::alloc(max_blk_rows * QDF2_DYN * 4)?;
        let q = DeviceBuf::alloc(max_blk_rows * (QDF2_HEADS * QDF2_HEAD_DIM) * 4)?;
        let q_rot = DeviceBuf::alloc(max_blk_rows * (QDF2_HEADS * QDF2_HEAD_DIM) * 4)?;
        let kb = DeviceBuf::alloc(kv_rows * (QDF2_KV_HEADS * QDF2_HEAD_DIM) * 4)?;
        let vb = DeviceBuf::alloc(kv_rows * (QDF2_KV_HEADS * QDF2_HEAD_DIM) * 4)?;
        let mlp_h = DeviceBuf::alloc(max_blk_rows * n_ff * 4)?;
        let mlp_up = if weights.nvfp4_enabled {
            Some(DeviceBuf::alloc(max_blk_rows * n_ff * 4)?)
        } else {
            None
        };
        let nvfp4_scratch = if weights.nvfp4_enabled || qdf2_nvfp4_enabled() {
            #[cfg(target_os = "linux")]
            let bytes = {
                let b_fc = unsafe {
                    ffi::barbatos_qwen4_nvfp4_dense_scratch_bytes(
                        max_rows as i32,
                        (QDF2_TAPS * QDF2_WIDTH) as i32,
                    )
                };
                let b_ff = unsafe {
                    ffi::barbatos_qwen4_nvfp4_dense_scratch_bytes(
                        max_blk_rows as i32,
                        n_ff as i32,
                    )
                };
                b_fc.max(b_ff).max(256)
            };
            #[cfg(not(target_os = "linux"))]
            let bytes = 256usize;
            Some(DeviceBuf::alloc(bytes)?)
        } else {
            None
        };
        let act_q8 = DeviceBuf::alloc(work_rows * max_q8_blocks * 48)?;
        let hd = DeviceBuf::alloc(max_draft_rows * QDF2_WIDTH * 4)?;
        let g = DeviceBuf::alloc(max_draft_rows * QDF2_RANK * 4)?;
        let logits = DeviceBuf::alloc(max_draft_rows * n_vocab * 4)?;
        let top_scr = DeviceBuf::alloc(max_draft_rows * chunks * (QDF2_TOPK + 1) * 8)?;
        let cand = DeviceBuf::alloc(max_draft_rows * 2 * QDF2_TOPK * 4)?;
        let tail_lse = DeviceBuf::alloc(max_draft_rows * 2 * 4)?;
        let meta_dev = DeviceBuf::alloc(max_batch * 3 * 4)?;
        let anchor_embd_bf16 = DeviceBuf::alloc(max_batch * QDF2_WIDTH * 2)?;
        let anchor_zero_meta = DeviceBuf::alloc(4)?;
        let ids_dev = DeviceBuf::alloc(max_draft_rows * 4)?;
        let conf_dev = DeviceBuf::alloc(max_draft_rows * 4)?;
        let k_rings_dev = DeviceBuf::alloc(n_layers * max_batch * 8)?;
        let v_rings_dev = DeviceBuf::alloc(n_layers * max_batch * 8)?;
        let meta_pinned = PinnedBuf::alloc(max_batch * 3 * 4)?;
        let ids_pinned = PinnedBuf::alloc(max_draft_rows * 4)?;
        let conf_pinned = PinnedBuf::alloc(max_draft_rows * 4)?;
        let rings_pinned = PinnedBuf::alloc(n_layers * max_batch * 2 * 8)?;
        let sp_stride = std::mem::size_of::<SampleTopKpParamsGpu>();
        let draft_sample_params_dev = DeviceBuf::alloc(max_batch * sp_stride)?;
        let draft_sample_params_pinned = PinnedBuf::alloc(max_batch * sp_stride)?;
        let draft_q_ids_dev = DeviceBuf::alloc(max_draft_rows * QDF2_TOPK * 4)?;
        let draft_q_probs_dev = DeviceBuf::alloc(max_draft_rows * QDF2_TOPK * 4)?;
        let draft_q_ids_pinned = PinnedBuf::alloc(max_draft_rows * QDF2_TOPK * 4)?;
        let draft_q_probs_pinned = PinnedBuf::alloc(max_draft_rows * QDF2_TOPK * 4)?;
        let side_stream = CudaStream::new()?;
        let ev_fork = CudaEvent::new_notiming()?;
        let ev_join = CudaEvent::new_notiming()?;

        let mut k_norm_ptrs_dev = DeviceBuf::alloc(n_layers * 8)?;
        let k_norm_ptrs_h: Vec<u64> = weights
            .layers
            .iter()
            .map(|lw| lw.k_norm.as_ptr() as u64)
            .collect();
        if !k_norm_ptrs_h.is_empty() {
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    k_norm_ptrs_h.as_ptr() as *const u8,
                    k_norm_ptrs_h.len() * 8,
                )
            };
            k_norm_ptrs_dev.copy_from_host_async(bytes, &side_stream)?;
            side_stream.sync()?;
        }
        let commit_meta_dev = DeviceBuf::alloc(QDF2_MAX_COMMIT_ROWS * 3 * 4)?;
        let commit_meta_pinned = PinnedBuf::alloc(QDF2_MAX_COMMIT_ROWS * 3 * 4)?;
        let commit_k_rings_dev = DeviceBuf::alloc(n_layers * QDF2_MAX_COMMIT_LANES * 8)?;
        let commit_v_rings_dev = DeviceBuf::alloc(n_layers * QDF2_MAX_COMMIT_LANES * 8)?;
        let commit_rings_pinned = PinnedBuf::alloc(n_layers * QDF2_MAX_COMMIT_LANES * 2 * 8)?;

        let tap_first_pass = std::env::var("BARBATOS_QWEN4_DFLASH2_TAP_PASS")
            .map(|v| v.eq_ignore_ascii_case("first") || v == "0")
            .unwrap_or(false);

        Ok(Self {
            dflash2_uid: NEXT_QDF2_RUNTIME_UID.fetch_add(1, Ordering::Relaxed),
            graph_probe: crate::qwen4::graph_probe::Probe::from_env(),
            weights,
            tap_mode: Qwen4TapMode::from_env(),
            tap_first_pass,
            max_exec_rows: max_rows,
            tap_buf,
            tap_q8,
            c_raw,
            x,
            xn,
            z,
            dyn_buf,
            q,
            q_rot,
            kb,
            vb,
            mlp_h,
            mlp_up,
            nvfp4_scratch,
            act_q8,
            hd,
            g,
            logits,
            top_scr,
            cand,
            tail_lse,
            meta_dev,
            anchor_embd_bf16,
            anchor_zero_meta,
            ids_dev,
            conf_dev,
            k_rings_dev,
            v_rings_dev,
            meta_pinned,
            ids_pinned,
            conf_pinned,
            rings_pinned,
            draft_sample_params_dev,
            draft_sample_params_pinned,
            draft_q_ids_dev,
            draft_q_probs_dev,
            draft_q_ids_pinned,
            draft_q_probs_pinned,
            cached_pen_ptrs: None,
            k_norm_ptrs_dev,
            commit_meta_dev,
            commit_meta_pinned,
            commit_k_rings_dev,
            commit_v_rings_dev,
            commit_rings_pinned,
            side_stream,
            ev_fork,
            ev_join,
            draft_head_q8_soa: None,
            draft_head_nvfp4: None,
            draft_head_col_map: None,
            draft_head_tok_to_col: None,
            draft_head_init_done: false,
            draft_many_graphs: DraftCache::new(
                std::env::var("BARBATOS_QWEN4_DRAFT_LRU").as_deref() == Ok("1"),
            ),
            commit_taps_graphs: HashMap::new(),
            graph_captures: 0,
            graph_replays: 0,
            total_steps: 0,
            total_accepted_tokens: 0,
            batch_stats: Qwen4Dflash2BatchStats::default(),
        })
    }

    pub fn tap_slot_ptr(&mut self, tap_idx: usize) -> *mut f32 {
        assert!(
            tap_idx < QDF2_TAPS,
            "DFlash2 tap_idx {tap_idx} out of bounds (QDF2_TAPS={QDF2_TAPS})"
        );
        unsafe {
            (self.tap_buf.as_mut_ptr() as *mut f32)
                .add(tap_idx * self.max_exec_rows * QDF2_WIDTH)
        }
    }

    /// Commit `rows` accepted target taps (starting at `row0` in `self.tap_buf`, sequence positions
    /// `pos0..pos0+rows`) into `df2_slot`'s 5-layer FP16 KV rings.
    pub fn commit_taps(
        &mut self,
        df2_slot: &mut Qwen4Dflash2SlotState,
        row0: usize,
        rows: usize,
        pos0: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let n_layers = self.weights.layers.len().max(1);
        let max_fused = fused_commit_limit(self.max_exec_rows, n_layers);
        if rows <= max_fused {
            let mut slots = [df2_slot];
            return self.commit_taps_batch(&mut slots, &[row0], &[rows], &[pos0], stream);
        }
        let row_end = row0
            .checked_add(rows)
            .ok_or_else(|| anyhow!("DFlash2 commit_taps overflow: row0={row0} + rows={rows}"))?;
        if row_end > self.max_exec_rows {
            bail!(
                "DFlash2 commit_taps out of bounds: row0={row0} + rows={rows} > max_exec_rows ({})",
                self.max_exec_rows
            );
        }
        let st = stream.raw();
        let eps = self.weights.cfg.rms_norm_eps;
        let rope_theta = self.weights.cfg.rope_theta;
        let kv_dim = (QDF2_KV_HEADS * QDF2_HEAD_DIM) as i32;

        check(unsafe {
            ffi::barbatos_qdf2_pack_taps_q8_1(
                self.tap_buf.as_ptr() as *const f32,
                self.max_exec_rows as i32,
                row0 as i32,
                rows as i32,
                self.tap_q8.as_mut_ptr(),
                st,
            )
        })?;

        qdf2_linear_q8_1_f32(
            &self.weights.fc,
            self.tap_q8.as_ptr(),
            self.c_raw.as_mut_ptr() as *mut f32,
            rows as i32,
            QDF2_WIDTH as i32,
            (QDF2_TAPS * QDF2_WIDTH) as i32,
            self.nvfp4_scratch.as_mut(),
            st,
        )?;

        check(unsafe {
            ffi::barbatos_rmsnorm_multi_f32(
                self.c_raw.as_ptr() as *const f32,
                self.weights.hidden_norm.as_ptr() as *const f32,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
                self.act_q8.as_mut_ptr(),
                1,
                rows as i32,
                QDF2_WIDTH as i32,
                eps,
                st,
            )
        })?;

        for l in 0..self.weights.layers.len() {
            let lw = &self.weights.layers[l];
            if let (Some(wk_q8), Some(wv_q8)) = (lw.wk.as_q8_ptr(), lw.wv.as_q8_ptr()) {
                check(unsafe {
                    ffi::barbatos_q8_0_soa_gemm_q6_preq_f32(
                        wk_q8,
                        self.kb.as_mut_ptr() as *mut f32,
                        kv_dim,
                        wv_q8,
                        self.vb.as_mut_ptr() as *mut f32,
                        kv_dim,
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        0,
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        0,
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        0,
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        0,
                        self.act_q8.as_ptr(),
                        rows as i32,
                        QDF2_WIDTH as i32,
                        st,
                    )
                })?;
            } else {
                qdf2_linear_q8_1_f32(
                    &lw.wk,
                    self.act_q8.as_ptr(),
                    self.kb.as_mut_ptr() as *mut f32,
                    rows as i32,
                    kv_dim,
                    QDF2_WIDTH as i32,
                    self.nvfp4_scratch.as_mut(),
                    st,
                )?;
                qdf2_linear_q8_1_f32(
                    &lw.wv,
                    self.act_q8.as_ptr(),
                    self.vb.as_mut_ptr() as *mut f32,
                    rows as i32,
                    kv_dim,
                    QDF2_WIDTH as i32,
                    self.nvfp4_scratch.as_mut(),
                    st,
                )?;
            }

            check(unsafe {
                ffi::barbatos_qdf2_kv_commit(
                    self.kb.as_ptr() as *const f32,
                    self.vb.as_ptr() as *const f32,
                    lw.k_norm.as_ptr() as *const f32,
                    eps,
                    rope_theta,
                    pos0 as i32,
                    rows as i32,
                    df2_slot.k_ring[l].as_mut_ptr() as *mut u16,
                    df2_slot.v_ring[l].as_mut_ptr() as *mut u16,
                    df2_slot.cap as i32,
                    st,
                )
            })?;
        }
        df2_slot.note(pos0, rows);
        Ok(())
    }

    /// Fused batched target tap commit across `B` lanes (`1 <= B <= QDF2_MAX_COMMIT_LANES`) and
    /// all 5 DFlash2 layers in 6 GPU launches total (reads `fc` and 5×`wk/wv` ONCE instead of `B×`!).
    pub fn commit_taps_batch(
        &mut self,
        df2_slots: &mut [&mut Qwen4Dflash2SlotState],
        row0s: &[usize],
        counts: &[usize],
        pos0s: &[usize],
        stream: &CudaStream,
    ) -> Result<()> {
        let batch = df2_slots.len();
        if batch == 0 {
            return Ok(());
        }
        if batch != row0s.len() || batch != counts.len() || batch != pos0s.len() {
            bail!(
                "DFlash2 commit_taps_batch length mismatch: slots={batch} row0s={} counts={} pos0s={}",
                row0s.len(),
                counts.len(),
                pos0s.len()
            );
        }
        let total_rows = counts.iter().try_fold(0usize, |n, &count| n.checked_add(count))
            .ok_or_else(|| anyhow!("DFlash2 commit row count overflow"))?;
        if total_rows == 0 {
            return Ok(());
        }
        let n_layers = self.weights.layers.len().max(1);
        let max_fused = fused_commit_limit(self.max_exec_rows, n_layers);
        let cap0 = df2_slots[0].cap;
        let uniform_cap = df2_slots.iter().all(|s| s.cap == cap0);
        if batch > QDF2_MAX_COMMIT_LANES || total_rows > max_fused || !uniform_cap {
            for bi in 0..batch {
                if counts[bi] > 0 {
                    self.commit_taps(df2_slots[bi], row0s[bi], counts[bi], pos0s[bi], stream)?;
                }
            }
            return Ok(());
        }
        for bi in 0..batch {
            let end = row0s[bi]
                .checked_add(counts[bi])
                .ok_or_else(|| anyhow!("DFlash2 commit_taps_batch overflow on lane {bi}"))?;
            if end > self.max_exec_rows {
                bail!(
                    "DFlash2 commit_taps_batch out of bounds: lane {bi} row0={} + count={} > {}",
                    row0s[bi],
                    counts[bi],
                    self.max_exec_rows
                );
            }
        }

        // Stage compact per-row metadata {src_row, dst_pos, lane_idx} + per-layer ring pointers via pinned memory.
        let meta_i32 = unsafe {
            std::slice::from_raw_parts_mut(
                self.commit_meta_pinned.as_mut_ptr() as *mut i32,
                total_rows * 3,
            )
        };
        let mut r_idx = 0usize;
        for bi in 0..batch {
            for k in 0..counts[bi] {
                meta_i32[r_idx * 3] = (row0s[bi] + k) as i32;
                meta_i32[r_idx * 3 + 1] = (pos0s[bi] + k) as i32;
                meta_i32[r_idx * 3 + 2] = bi as i32;
                r_idx += 1;
            }
        }
        let is_cuda = barbatos_cuda_sys::backend_caps().backend_kind
            == barbatos_cuda_sys::GpuBackendKind::Cuda;
        let ring_stride = commit_taps_ring_stride(is_cuda, batch);
        let half = n_layers * ring_stride;
        let rings_u64 = unsafe {
            std::slice::from_raw_parts_mut(
                self.commit_rings_pinned.as_mut_ptr() as *mut u64,
                half * 2,
            )
        };
        for l in 0..n_layers {
            let k0 = df2_slots[0].k_ring[l].as_ptr() as u64;
            let v0 = df2_slots[0].v_ring[l].as_ptr() as u64;
            for bi in 0..ring_stride {
                let (kr, vr) = if bi < batch {
                    (
                        df2_slots[bi].k_ring[l].as_ptr() as u64,
                        df2_slots[bi].v_ring[l].as_ptr() as u64,
                    )
                } else {
                    (k0, v0)
                };
                rings_u64[l * ring_stride + bi] = kr;
                rings_u64[half + l * ring_stride + bi] = vr;
            }
        }
        let meta_bytes = total_rows * 3 * 4;
        let rings_bytes = half * 8;
        self.commit_meta_dev
            .copy_from_host_async(&self.commit_meta_pinned.as_slice()[..meta_bytes], stream)?;
        self.commit_k_rings_dev
            .copy_from_host_async(&self.commit_rings_pinned.as_slice()[..rings_bytes], stream)?;
        self.commit_v_rings_dev.copy_from_host_async(
            &self.commit_rings_pinned.as_slice()[rings_bytes..rings_bytes * 2],
            stream,
        )?;

        static DISABLE_COMMIT_GRAPH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let graphs_enabled = !*DISABLE_COMMIT_GRAPH.get_or_init(|| {
            let d1 = std::env::var("BARBATOS_QWEN4_DFLASH2_DISABLE_GRAPH")
                .map(|v| !v.is_empty() && v != "0" && !v.eq_ignore_ascii_case("false"))
                .unwrap_or(false);
            let d2 = std::env::var("BARBATOS_QWEN4_DISABLE_GRAPH")
                .map(|v| !v.is_empty() && v != "0" && !v.eq_ignore_ascii_case("false"))
                .unwrap_or(false);
            let prof = std::env::var("BARBATOS_QWEN4_PROFILE").as_deref() == Ok("1");
            d1 || d2 || prof
        });
        let use_graph = commit_taps_graph_eligible(
            barbatos_cuda_sys::backend_caps().supports_graphs,
            graphs_enabled,
            total_rows,
        );
        let gkey = (ring_stride, total_rows, cap0);
        let shape = GraphShape::new(GraphBank::CommitTaps, ring_stride, total_rows, is_cuda);
        let mut ran_via_graph = false;
        if use_graph {
            if let Some(graph) = self.commit_taps_graphs.get(&gkey) {
                graph.launch(stream)?;
                self.graph_probe.hit(shape);
                self.graph_replays += 1;
                ran_via_graph = true;
            } else {
                self.graph_probe.miss(shape);
                let min_free = crate::qwen4::graphs::graph_capture_min_free_bytes();
                let mut can_capture = crate::qwen4::graphs::has_free_vram_bytes(min_free);
                if !can_capture {
                    let evicted = self.clear_cached_graphs();
                    can_capture = crate::qwen4::graphs::has_free_vram_bytes(min_free);
                    if !can_capture {
                        tracing::warn!(
                            batch,
                            total_rows,
                            evicted,
                            free_mib = crate::qwen4::graphs::cuda_free_vram_bytes().unwrap_or(0)
                                / (1024 * 1024),
                            min_free_mib = min_free / (1024 * 1024),
                            "skipping DFlash2 commit_taps_batch CUDA graph capture due to low free VRAM; running eager"
                        );
                    }
                }
                if can_capture {
                    let mut measurement = self.graph_probe.start();
                    stream.sync()?;
                    measurement.synced();
                    CudaGraphExec::begin_capture(stream)?;
                    let res =
                        self.launch_commit_taps_batch_kernels(ring_stride, total_rows, cap0, stream);
                    measurement.recorded();
                    let graph = CudaGraphExec::end_capture(stream);
                    measurement.instantiated();
                    res?;
                    match graph {
                        Ok(graph) => {
                            let before_insert = self.commit_taps_graphs.len().saturating_add(1);
                            crate::qwen4::graphs::evict_one_prefer_pred(
                                &mut self.commit_taps_graphs,
                                QDF2_MAX_COMMIT_GRAPH_CACHE,
                                |k| k.1 > 48,
                            );
                            graph.launch(stream)?;
                            self.commit_taps_graphs.insert(gkey, graph);
                            self.graph_probe.filled(
                                shape,
                                measurement,
                                before_insert.saturating_sub(self.commit_taps_graphs.len()),
                            );
                            self.graph_captures += 1;
                            ran_via_graph = true;
                        }
                        Err(e) => {
                            let evicted = self.clear_cached_graphs();
                            tracing::warn!(
                                batch,
                                total_rows,
                                evicted,
                                error = %e,
                                "DFlash2 commit_taps_batch CUDA graph instantiate failed; falling back to eager"
                            );
                        }
                    }
                }
            }
        }
        if !ran_via_graph {
            self.launch_commit_taps_batch_kernels(ring_stride, total_rows, cap0, stream)?;
        }

        for bi in 0..batch {
            if counts[bi] > 0 {
                df2_slots[bi].note(pos0s[bi], counts[bi]);
            }
        }
        Ok(())
    }

    /// Commit non-contiguous accepted tree tap rows `src_rows[0..keep_len-1]` into a single
    /// DFlash2 slot's KV ring at contiguous target positions `pos0 .. pos0 + keep_len - 1`,
    /// reusing `qdf2_pack_taps_q8_1_indexed_kernel` and the existing `commit_taps_graphs` cache!
    #[cfg(target_os = "linux")]
    pub(crate) fn commit_taps_indexed(
        &mut self,
        df2_slot: &mut Qwen4Dflash2SlotState,
        src_rows: &[usize],
        pos0: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let total_rows = src_rows.len();
        if total_rows == 0 {
            return Ok(());
        }
        for &r in src_rows {
            if r >= self.max_exec_rows {
                bail!(
                    "DFlash2 commit_taps_indexed out of bounds: src_row={r} >= {}",
                    self.max_exec_rows
                );
            }
        }
        let n_layers = self.weights.layers.len().max(1);
        let cap0 = df2_slot.cap;
        let meta_i32 = unsafe {
            std::slice::from_raw_parts_mut(
                self.commit_meta_pinned.as_mut_ptr() as *mut i32,
                total_rows * 3,
            )
        };
        for (k, &src_row) in src_rows.iter().enumerate() {
            meta_i32[k * 3] = src_row as i32;
            meta_i32[k * 3 + 1] = (pos0 + k) as i32;
            meta_i32[k * 3 + 2] = 0;
        }
        let is_cuda = barbatos_cuda_sys::backend_caps().backend_kind
            == barbatos_cuda_sys::GpuBackendKind::Cuda;
        let ring_stride = commit_taps_ring_stride(is_cuda, 1);
        let half = n_layers * ring_stride;
        let rings_u64 = unsafe {
            std::slice::from_raw_parts_mut(
                self.commit_rings_pinned.as_mut_ptr() as *mut u64,
                half * 2,
            )
        };
        for l in 0..n_layers {
            let k0 = df2_slot.k_ring[l].as_ptr() as u64;
            let v0 = df2_slot.v_ring[l].as_ptr() as u64;
            for bi in 0..ring_stride {
                rings_u64[l * ring_stride + bi] = k0;
                rings_u64[half + l * ring_stride + bi] = v0;
            }
        }
        let meta_bytes = total_rows * 3 * 4;
        let rings_bytes = half * 8;
        self.commit_meta_dev
            .copy_from_host_async(&self.commit_meta_pinned.as_slice()[..meta_bytes], stream)?;
        self.commit_k_rings_dev
            .copy_from_host_async(&self.commit_rings_pinned.as_slice()[..rings_bytes], stream)?;
        self.commit_v_rings_dev.copy_from_host_async(
            &self.commit_rings_pinned.as_slice()[rings_bytes..rings_bytes * 2],
            stream,
        )?;

        let gkey = (ring_stride, total_rows, cap0);
        if let Some(graph) = self.commit_taps_graphs.get(&gkey) {
            graph.launch(stream)?;
            self.graph_replays += 1;
        } else {
            self.launch_commit_taps_batch_kernels(ring_stride, total_rows, cap0, stream)?;
        }
        df2_slot.note(pos0, total_rows);
        Ok(())
    }

    /// Pre-stage `commit_meta_dev` and per-layer KV ring pointers onto `primary_stream` so
    /// `fork_overlapped_commit_taps_batch` can launch the entire 5-layer tap commit on
    /// `self.side_stream` right after tap #4 finishes (overlapped with target layers 36..39 + LM head).
    /// Returns `Ok(None)` if the batch/rows are ineligible for fused commit (caller falls back to
    /// post-accept `commit_taps_batch`).
    pub(crate) fn stage_commit_taps_batch_meta(
        &mut self,
        df2_slots: &[&Qwen4Dflash2SlotState],
        row0s: &[usize],
        counts: &[usize],
        pos0s: &[usize],
        primary_stream: &CudaStream,
    ) -> Result<Option<OverlapTapCommitSpec>> {
        let batch = df2_slots.len();
        if batch == 0
            || batch != row0s.len()
            || batch != counts.len()
            || batch != pos0s.len()
            || batch > QDF2_MAX_COMMIT_LANES
        {
            return Ok(None);
        }
        let total_rows = match counts
            .iter()
            .try_fold(0usize, |n, &count| n.checked_add(count))
        {
            Some(r) if r > 0 => r,
            _ => return Ok(None),
        };
        let n_layers = self.weights.layers.len().max(1);
        let max_fused = fused_commit_limit(self.max_exec_rows, n_layers);
        let cap0 = df2_slots[0].cap;
        let uniform_cap = df2_slots.iter().all(|s| s.cap == cap0);
        if total_rows > max_fused || !uniform_cap || cap0 != QDF2_RING_CAP {
            return Ok(None);
        }
        for bi in 0..batch {
            let Some(end) = row0s[bi].checked_add(counts[bi]) else {
                return Ok(None);
            };
            if end > self.max_exec_rows {
                return Ok(None);
            }
        }
        let is_cuda = barbatos_cuda_sys::backend_caps().backend_kind
            == barbatos_cuda_sys::GpuBackendKind::Cuda;
        if !is_cuda {
            return Ok(None);
        }
        let meta_i32 = unsafe {
            std::slice::from_raw_parts_mut(
                self.commit_meta_pinned.as_mut_ptr() as *mut i32,
                total_rows * 3,
            )
        };
        let mut r_idx = 0usize;
        for bi in 0..batch {
            for k in 0..counts[bi] {
                meta_i32[r_idx * 3] = (row0s[bi] + k) as i32;
                meta_i32[r_idx * 3 + 1] = (pos0s[bi] + k) as i32;
                meta_i32[r_idx * 3 + 2] = bi as i32;
                r_idx += 1;
            }
        }
        let ring_stride = commit_taps_ring_stride(true, batch);
        let half = n_layers * ring_stride;
        let rings_u64 = unsafe {
            std::slice::from_raw_parts_mut(
                self.commit_rings_pinned.as_mut_ptr() as *mut u64,
                half * 2,
            )
        };
        for l in 0..n_layers {
            let k0 = df2_slots[0].k_ring[l].as_ptr() as u64;
            let v0 = df2_slots[0].v_ring[l].as_ptr() as u64;
            for bi in 0..ring_stride {
                let (kr, vr) = if bi < batch {
                    (
                        df2_slots[bi].k_ring[l].as_ptr() as u64,
                        df2_slots[bi].v_ring[l].as_ptr() as u64,
                    )
                } else {
                    (k0, v0)
                };
                rings_u64[l * ring_stride + bi] = kr;
                rings_u64[half + l * ring_stride + bi] = vr;
            }
        }
        let meta_bytes = total_rows * 3 * 4;
        let rings_bytes = half * 8;
        self.commit_meta_dev.copy_from_host_async(
            &self.commit_meta_pinned.as_slice()[..meta_bytes],
            primary_stream,
        )?;
        self.commit_k_rings_dev.copy_from_host_async(
            &self.commit_rings_pinned.as_slice()[..rings_bytes],
            primary_stream,
        )?;
        self.commit_v_rings_dev.copy_from_host_async(
            &self.commit_rings_pinned.as_slice()[rings_bytes..rings_bytes * 2],
            primary_stream,
        )?;
        Ok(Some(OverlapTapCommitSpec {
            ring_stride,
            total_rows,
            cap0,
        }))
    }

    /// Fork `self.side_stream` from `primary_stream` after tap #4 completes and launch the
    /// disjoint 5-layer DFlash2 tap commit in parallel with target layers 36..39 + LM head.
    /// Capture-safe inside CUDA Graphs; caller MUST invoke [`Self::join_overlapped_commit_taps_batch`]
    /// on `primary_stream` before graph capture ends.
    pub(crate) fn fork_overlapped_commit_taps_batch(
        &mut self,
        spec: OverlapTapCommitSpec,
        primary_stream: &CudaStream,
    ) -> Result<()> {
        self.ev_fork.record(primary_stream)?;
        self.side_stream.wait_event(&self.ev_fork)?;
        let side_raw = self.side_stream.raw();
        let launch_res = self.launch_commit_taps_batch_kernels_raw(
            spec.ring_stride,
            spec.total_rows,
            spec.cap0,
            side_raw,
        );
        // Always record `ev_join` on `side_stream` so a subsequent join never waits on a stale event.
        let rec_res = self.ev_join.record(&self.side_stream);
        launch_res?;
        rec_res?;
        Ok(())
    }

    /// Join `self.side_stream` back into `primary_stream` before CUDA Graph end_capture / step exit.
    pub(crate) fn join_overlapped_commit_taps_batch(
        &self,
        primary_stream: &CudaStream,
    ) -> Result<()> {
        primary_stream.wait_event(&self.ev_join)?;
        Ok(())
    }

    fn launch_commit_taps_batch_kernels(
        &mut self,
        ring_stride: usize,
        total_rows: usize,
        cap0: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        self.launch_commit_taps_batch_kernels_raw(ring_stride, total_rows, cap0, stream.raw())
    }

    fn launch_commit_taps_batch_kernels_raw(
        &mut self,
        ring_stride: usize,
        total_rows: usize,
        cap0: usize,
        st: *mut std::ffi::c_void,
    ) -> Result<()> {
        let n_layers = self.weights.layers.len().max(1);
        let eps = self.weights.cfg.rms_norm_eps;
        let rope_theta = self.weights.cfg.rope_theta;
        let kv_dim = (QDF2_KV_HEADS * QDF2_HEAD_DIM) as i32;
        let kv_dim_u = QDF2_KV_HEADS * QDF2_HEAD_DIM;
        let total_rows_i = total_rows as i32;

        // 1. Pack all R rows across all B lanes -> tap_q8[0..R]
        check(unsafe {
            ffi::barbatos_qdf2_pack_taps_q8_1_indexed(
                self.tap_buf.as_ptr() as *const f32,
                self.max_exec_rows as i32,
                self.commit_meta_dev.as_ptr() as *const i32,
                total_rows_i,
                self.tap_q8.as_mut_ptr(),
                st,
            )
        })?;

        // 2. Single fc GEMM over all R rows (reads fc weight ONCE!)
        qdf2_linear_q8_1_f32(
            &self.weights.fc,
            self.tap_q8.as_ptr(),
            self.c_raw.as_mut_ptr() as *mut f32,
            total_rows_i,
            QDF2_WIDTH as i32,
            (QDF2_TAPS * QDF2_WIDTH) as i32,
            self.nvfp4_scratch.as_mut(),
            st,
        )?;

        // 3. Single hidden_norm + Q8_1 quantize over all R rows
        check(unsafe {
            ffi::barbatos_rmsnorm_multi_f32(
                self.c_raw.as_ptr() as *const f32,
                self.weights.hidden_norm.as_ptr() as *const f32,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
                self.act_q8.as_mut_ptr(),
                1,
                total_rows_i,
                QDF2_WIDTH as i32,
                eps,
                st,
            )
        })?;

        // 4. Multi-layer wk/wv projections (fused Q6 for Q8_0 SoA, or native NVFP4 GEMM)
        let layer_stride_f32 = total_rows * kv_dim_u;
        let kb_base = self.kb.as_mut_ptr() as *mut f32;
        let vb_base = self.vb.as_mut_ptr() as *mut f32;
        if self.weights.nvfp4_enabled {
            for l in 0..n_layers {
                let lw = &self.weights.layers[l];
                qdf2_linear_q8_1_f32(
                    &lw.wk,
                    self.act_q8.as_ptr(),
                    unsafe { kb_base.add(l * layer_stride_f32) },
                    total_rows_i,
                    kv_dim,
                    QDF2_WIDTH as i32,
                    self.nvfp4_scratch.as_mut(),
                    st,
                )?;
                qdf2_linear_q8_1_f32(
                    &lw.wv,
                    self.act_q8.as_ptr(),
                    unsafe { vb_base.add(l * layer_stride_f32) },
                    total_rows_i,
                    kv_dim,
                    QDF2_WIDTH as i32,
                    self.nvfp4_scratch.as_mut(),
                    st,
                )?;
            }
        } else {
            let mut l0 = 0usize;
            while l0 < n_layers {
                let l1 = l0 + 1;
                let l2 = l0 + 2;
                let (w0, y0, n0) = (
                    self.weights.layers[l0].wk.as_q8_ptr().unwrap(),
                    unsafe { kb_base.add(l0 * layer_stride_f32) },
                    kv_dim,
                );
                let (w1, y1, n1) = (
                    self.weights.layers[l0].wv.as_q8_ptr().unwrap(),
                    unsafe { vb_base.add(l0 * layer_stride_f32) },
                    kv_dim,
                );
                let (w2, y2, n2, w3, y3, n3) = if l1 < n_layers {
                    (
                        self.weights.layers[l1].wk.as_q8_ptr().unwrap(),
                        unsafe { kb_base.add(l1 * layer_stride_f32) },
                        kv_dim,
                        self.weights.layers[l1].wv.as_q8_ptr().unwrap(),
                        unsafe { vb_base.add(l1 * layer_stride_f32) },
                        kv_dim,
                    )
                } else {
                    (
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        0,
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        0,
                    )
                };
                let (w4, y4, n4, w5, y5, n5) = if l2 < n_layers {
                    (
                        self.weights.layers[l2].wk.as_q8_ptr().unwrap(),
                        unsafe { kb_base.add(l2 * layer_stride_f32) },
                        kv_dim,
                        self.weights.layers[l2].wv.as_q8_ptr().unwrap(),
                        unsafe { vb_base.add(l2 * layer_stride_f32) },
                        kv_dim,
                    )
                } else {
                    (
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        0,
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        0,
                    )
                };
                check(unsafe {
                    ffi::barbatos_q8_0_soa_gemm_q6_preq_f32(
                        w0,
                        y0,
                        n0,
                        w1,
                        y1,
                        n1,
                        w2,
                        y2,
                        n2,
                        w3,
                        y3,
                        n3,
                        w4,
                        y4,
                        n4,
                        w5,
                        y5,
                        n5,
                        self.act_q8.as_ptr(),
                        total_rows_i,
                        QDF2_WIDTH as i32,
                        st,
                    )
                })?;
                l0 += 3;
            }
        }

        // 5. Single fused k_norm + RoPE + FP16 ring write across ALL layers x ALL R rows x ALL B lanes!
        check(unsafe {
            ffi::barbatos_qdf2_kv_commit_all_layers_batch(
                self.kb.as_ptr() as *const f32,
                self.vb.as_ptr() as *const f32,
                self.k_norm_ptrs_dev.as_ptr() as *const u64,
                eps,
                rope_theta,
                self.commit_meta_dev.as_ptr() as *const i32,
                self.commit_k_rings_dev.as_ptr() as *const u64,
                self.commit_v_rings_dev.as_ptr() as *const u64,
                n_layers as i32,
                ring_stride as i32,
                total_rows_i,
                cap0 as i32,
                st,
            )
        })?;
        Ok(())
    }

    #[allow(dead_code)]
    fn launch_draft_kernels(
        &mut self,
        df2_slot: &mut Qwen4Dflash2SlotState,
        n_drafts: usize,
        target_weights: &Qwen4Weights,
        stream: &CudaStream,
    ) -> Result<()> {
        let st = stream.raw();
        let eps = self.weights.cfg.rms_norm_eps;
        let rope_theta = self.weights.cfg.rope_theta;
        let window = self.weights.cfg.sliding_window as i32;
        let n_ff = self.weights.cfg.intermediate_size as i32;
        let n_vocab = self.weights.cfg.vocab_size as i32;
        let cap = self.weights.cfg.dflash_config.final_logit_softcapping.unwrap_or(0.0);
        let q_dim = (QDF2_HEADS * QDF2_HEAD_DIM) as i32;
        let kv_dim = (QDF2_KV_HEADS * QDF2_HEAD_DIM) as i32;
        let blk = QDF2_BLOCK as i32;
        let ring_cap = df2_slot.cap as i32;

        let (te_ptr, te_meta_ptr) = if let Some(ref te_dev) = target_weights.token_embd {
            (
                te_dev.as_ptr() as *const u16,
                self.meta_dev.as_ptr() as *const i32,
            )
        } else {
            (
                self.anchor_embd_bf16.as_ptr() as *const u16,
                self.anchor_zero_meta.as_ptr() as *const i32,
            )
        };
        check(unsafe {
            ffi::barbatos_qdf2_block_inputs_norm_q8(
                te_ptr,
                te_meta_ptr,
                self.weights.mask_vec.as_ptr() as *const f32,
                self.weights.layers[0].attn_norm.as_ptr() as *const f32,
                eps,
                self.x.as_mut_ptr() as *mut f32,
                self.xn.as_mut_ptr() as *mut f32,
                self.act_q8.as_mut_ptr(),
                st,
            )
        })?;

        let n_layers = self.weights.layers.len();
        let use_tc_attn = cfg!(not(target_os = "macos")) && qdf2_tc_attn_enabled();
        let prune_l4_on = cfg!(not(target_os = "macos")) && qdf2_prune_l4_enabled();
        for l in 0..n_layers {
            let lw = &self.weights.layers[l];
            let prune_l4 = prune_l4_on && (l + 1 == n_layers) && n_drafts < QDF2_MAX_DRAFTS;
            let out_rows_per_blk = if prune_l4 { (n_drafts + 1) as i32 } else { blk };

            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    lw.conv_a.as_ptr(),
                    self.act_q8.as_ptr(),
                    self.dyn_buf.as_mut_ptr() as *mut f32,
                    blk,
                    QDF2_DYN as i32,
                    QDF2_WIDTH as i32,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_qdf2_conv2_pre_q8(
                    self.xn.as_ptr() as *const f32,
                    self.dyn_buf.as_ptr() as *const f32,
                    lw.base_a.as_ptr() as *const f32,
                    self.act_q8.as_mut_ptr(),
                    st,
                )
            })?;

            if let (Some(wq_q8), Some(wk_q8), Some(wv_q8)) =
                (lw.wq.as_q8_ptr(), lw.wk.as_q8_ptr(), lw.wv.as_q8_ptr())
            {
                check(unsafe {
                    ffi::barbatos_q8_0_soa_gemm_q6_preq_f32(
                        wq_q8,
                        self.q.as_mut_ptr() as *mut f32,
                        q_dim,
                        wk_q8,
                        self.kb.as_mut_ptr() as *mut f32,
                        kv_dim,
                        wv_q8,
                        self.vb.as_mut_ptr() as *mut f32,
                        kv_dim,
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        0,
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        0,
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        0,
                        self.act_q8.as_ptr(),
                        blk,
                        QDF2_WIDTH as i32,
                        st,
                    )
                })?;
            } else {
                qdf2_linear_q8_1_f32(
                    &lw.wq,
                    self.act_q8.as_ptr(),
                    self.q.as_mut_ptr() as *mut f32,
                    blk,
                    q_dim,
                    QDF2_WIDTH as i32,
                    self.nvfp4_scratch.as_mut(),
                    st,
                )?;
                qdf2_linear_q8_1_f32(
                    &lw.wk,
                    self.act_q8.as_ptr(),
                    self.kb.as_mut_ptr() as *mut f32,
                    blk,
                    kv_dim,
                    QDF2_WIDTH as i32,
                    self.nvfp4_scratch.as_mut(),
                    st,
                )?;
                qdf2_linear_q8_1_f32(
                    &lw.wv,
                    self.act_q8.as_ptr(),
                    self.vb.as_mut_ptr() as *mut f32,
                    blk,
                    kv_dim,
                    QDF2_WIDTH as i32,
                    self.nvfp4_scratch.as_mut(),
                    st,
                )?;
            }

            check(unsafe {
                ffi::barbatos_qdf2_block_qk_prep(
                    self.q.as_ptr() as *const f32,
                    self.kb.as_ptr() as *const f32,
                    self.vb.as_ptr() as *const f32,
                    lw.q_norm.as_ptr() as *const f32,
                    lw.k_norm.as_ptr() as *const f32,
                    eps,
                    rope_theta,
                    self.meta_dev.as_ptr() as *const i32,
                    self.q_rot.as_mut_ptr() as *mut f32,
                    df2_slot.k_ring[l].as_mut_ptr() as *mut u16,
                    df2_slot.v_ring[l].as_mut_ptr() as *mut u16,
                    ring_cap,
                    st,
                )
            })?;

            #[cfg(not(target_os = "macos"))]
            if use_tc_attn {
                check(unsafe {
                    ffi::barbatos_qdf2_block_attn_q8_tc(
                        self.q_rot.as_ptr() as *const f32,
                        df2_slot.k_ring[l].as_ptr() as *const u16,
                        df2_slot.v_ring[l].as_ptr() as *const u16,
                        self.meta_dev.as_ptr() as *const i32,
                        ring_cap,
                        window,
                        out_rows_per_blk,
                        self.act_q8.as_mut_ptr(),
                        st,
                    )
                })?;
            } else {
                check(unsafe {
                    ffi::barbatos_qdf2_block_attn_q8(
                        self.q_rot.as_ptr() as *const f32,
                        df2_slot.k_ring[l].as_ptr() as *const u16,
                        df2_slot.v_ring[l].as_ptr() as *const u16,
                        self.meta_dev.as_ptr() as *const i32,
                        ring_cap,
                        window,
                        self.act_q8.as_mut_ptr(),
                        st,
                    )
                })?;
            }
            #[cfg(target_os = "macos")]
            {
                let _ = (use_tc_attn, out_rows_per_blk);
                check(unsafe {
                    ffi::barbatos_qdf2_block_attn_q8(
                        self.q_rot.as_ptr() as *const f32,
                        df2_slot.k_ring[l].as_ptr() as *const u16,
                        df2_slot.v_ring[l].as_ptr() as *const u16,
                        self.meta_dev.as_ptr() as *const i32,
                        ring_cap,
                        window,
                        self.act_q8.as_mut_ptr(),
                        st,
                    )
                })?;
            }

            let post_rows = if use_tc_attn && prune_l4 { out_rows_per_blk } else { blk };
            let use_strided = use_tc_attn && prune_l4;

            qdf2_linear_q8_1_f32(
                &lw.wo,
                self.act_q8.as_ptr(),
                self.z.as_mut_ptr() as *mut f32,
                post_rows,
                QDF2_WIDTH as i32,
                q_dim,
                self.nvfp4_scratch.as_mut(),
                st,
            )?;

            #[cfg(not(target_os = "macos"))]
            if use_strided {
                check(unsafe {
                    ffi::barbatos_qdf2_conv2_post_add_norm_q8_strided(
                        self.z.as_ptr() as *const f32,
                        self.dyn_buf.as_ptr() as *const f32,
                        lw.base_a.as_ptr() as *const f32,
                        self.x.as_mut_ptr() as *mut f32,
                        lw.post_norm.as_ptr() as *const f32,
                        eps,
                        1,
                        post_rows,
                        blk,
                        self.xn.as_mut_ptr() as *mut f32,
                        self.act_q8.as_mut_ptr(),
                        st,
                    )
                })?;
            } else {
                check(unsafe {
                    ffi::barbatos_qdf2_conv2_post_add_norm_q8(
                        self.z.as_ptr() as *const f32,
                        self.dyn_buf.as_ptr() as *const f32,
                        lw.base_a.as_ptr() as *const f32,
                        self.x.as_mut_ptr() as *mut f32,
                        lw.post_norm.as_ptr() as *const f32,
                        eps,
                        self.xn.as_mut_ptr() as *mut f32,
                        self.act_q8.as_mut_ptr(),
                        st,
                    )
                })?;
            }
            #[cfg(target_os = "macos")]
            {
                let _ = use_strided;
                check(unsafe {
                    ffi::barbatos_qdf2_conv2_post_add_norm_q8(
                        self.z.as_ptr() as *const f32,
                        self.dyn_buf.as_ptr() as *const f32,
                        lw.base_a.as_ptr() as *const f32,
                        self.x.as_mut_ptr() as *mut f32,
                        lw.post_norm.as_ptr() as *const f32,
                        eps,
                        self.xn.as_mut_ptr() as *mut f32,
                        self.act_q8.as_mut_ptr(),
                        st,
                    )
                })?;
            }

            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    lw.conv_f.as_ptr(),
                    self.act_q8.as_ptr(),
                    self.dyn_buf.as_mut_ptr() as *mut f32,
                    post_rows,
                    QDF2_DYN as i32,
                    QDF2_WIDTH as i32,
                    st,
                )
            })?;
            #[cfg(not(target_os = "macos"))]
            if use_strided {
                check(unsafe {
                    ffi::barbatos_qdf2_conv2_pre_q8_strided(
                        self.xn.as_ptr() as *const f32,
                        self.dyn_buf.as_ptr() as *const f32,
                        lw.base_f.as_ptr() as *const f32,
                        1,
                        post_rows,
                        self.act_q8.as_mut_ptr(),
                        st,
                    )
                })?;
            } else {
                check(unsafe {
                    ffi::barbatos_qdf2_conv2_pre_q8(
                        self.xn.as_ptr() as *const f32,
                        self.dyn_buf.as_ptr() as *const f32,
                        lw.base_f.as_ptr() as *const f32,
                        self.act_q8.as_mut_ptr(),
                        st,
                    )
                })?;
            }
            #[cfg(target_os = "macos")]
            check(unsafe {
                ffi::barbatos_qdf2_conv2_pre_q8(
                    self.xn.as_ptr() as *const f32,
                    self.dyn_buf.as_ptr() as *const f32,
                    lw.base_f.as_ptr() as *const f32,
                    self.act_q8.as_mut_ptr(),
                    st,
                )
            })?;

            if let (Some(gate_q8), Some(up_q8), Some(down_q8)) =
                (lw.gate.as_q8_ptr(), lw.up.as_q8_ptr(), lw.down.as_q8_ptr())
            {
                check(unsafe {
                    ffi::barbatos_q8_0_soa_swiglu_preq_f32(
                        gate_q8,
                        up_q8,
                        self.act_q8.as_ptr(),
                        self.mlp_h.as_mut_ptr() as *mut f32,
                        post_rows,
                        n_ff,
                        QDF2_WIDTH as i32,
                        st,
                    )
                })?;
                check(unsafe {
                    ffi::barbatos_quantize_q8_1_f32(
                        self.mlp_h.as_ptr() as *const f32,
                        self.act_q8.as_mut_ptr(),
                        post_rows,
                        n_ff,
                        st,
                    )
                })?;
                check(unsafe {
                    ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        down_q8,
                        self.act_q8.as_ptr(),
                        self.z.as_mut_ptr() as *mut f32,
                        post_rows,
                        QDF2_WIDTH as i32,
                        n_ff,
                        st,
                    )
                })?;
            } else {
                let mlp_up_ptr = self
                    .mlp_up
                    .as_mut()
                    .ok_or_else(|| anyhow!("missing mlp_up buffer for NVFP4 DFlash2 MLP"))?
                    .as_mut_ptr() as *mut f32;
                qdf2_linear_q8_1_f32(
                    &lw.gate,
                    self.act_q8.as_ptr(),
                    self.mlp_h.as_mut_ptr() as *mut f32,
                    post_rows,
                    n_ff,
                    QDF2_WIDTH as i32,
                    self.nvfp4_scratch.as_mut(),
                    st,
                )?;
                qdf2_linear_q8_1_f32(
                    &lw.up,
                    self.act_q8.as_ptr(),
                    mlp_up_ptr,
                    post_rows,
                    n_ff,
                    QDF2_WIDTH as i32,
                    self.nvfp4_scratch.as_mut(),
                    st,
                )?;
                #[cfg(target_os = "linux")]
                check(unsafe {
                    ffi::barbatos_qwen4_nvfp4_dense_swiglu_f32(
                        self.mlp_h.as_ptr() as *const f32,
                        mlp_up_ptr as *const f32,
                        self.mlp_h.as_mut_ptr() as *mut f32,
                        post_rows * n_ff,
                        st,
                    )
                })?;
                let down_mat = lw
                    .down
                    .as_nvfp4()
                    .ok_or_else(|| anyhow!("mixed Q8/NVFP4 MLP down weight"))?;
                qdf2_nvfp4_f32(
                    down_mat,
                    self.mlp_h.as_ptr() as *const f32,
                    self.z.as_mut_ptr() as *mut f32,
                    post_rows,
                    QDF2_WIDTH as i32,
                    n_ff,
                    self.nvfp4_scratch.as_mut(),
                    st,
                )?;
            }

            let next_norm_ptr = if l + 1 < n_layers {
                self.weights.layers[l + 1].attn_norm.as_ptr() as *const f32
            } else {
                std::ptr::null()
            };
            #[cfg(not(target_os = "macos"))]
            if use_strided {
                check(unsafe {
                    ffi::barbatos_qdf2_conv2_post_add_norm_q8_strided(
                        self.z.as_ptr() as *const f32,
                        self.dyn_buf.as_ptr() as *const f32,
                        lw.base_f.as_ptr() as *const f32,
                        self.x.as_mut_ptr() as *mut f32,
                        next_norm_ptr,
                        eps,
                        1,
                        post_rows,
                        post_rows,
                        self.xn.as_mut_ptr() as *mut f32,
                        self.act_q8.as_mut_ptr(),
                        st,
                    )
                })?;
            } else {
                check(unsafe {
                    ffi::barbatos_qdf2_conv2_post_add_norm_q8(
                        self.z.as_ptr() as *const f32,
                        self.dyn_buf.as_ptr() as *const f32,
                        lw.base_f.as_ptr() as *const f32,
                        self.x.as_mut_ptr() as *mut f32,
                        next_norm_ptr,
                        eps,
                        self.xn.as_mut_ptr() as *mut f32,
                        self.act_q8.as_mut_ptr(),
                        st,
                    )
                })?;
            }
            #[cfg(target_os = "macos")]
            check(unsafe {
                ffi::barbatos_qdf2_conv2_post_add_norm_q8(
                    self.z.as_ptr() as *const f32,
                    self.dyn_buf.as_ptr() as *const f32,
                    lw.base_f.as_ptr() as *const f32,
                    self.x.as_mut_ptr() as *mut f32,
                    next_norm_ptr,
                    eps,
                    self.xn.as_mut_ptr() as *mut f32,
                    self.act_q8.as_mut_ptr(),
                    st,
                )
            })?;
        }

        let nd = n_drafts as i32;
        let use_q8_head = self.draft_head_nvfp4.is_none()
            && (self.draft_head_q8_soa.is_some() || target_weights.output_q8_soa.is_some());
        check(unsafe {
            ffi::barbatos_qdf2_norm_draft_rows(
                self.x.as_ptr() as *const f32,
                self.weights.norm.as_ptr() as *const f32,
                eps,
                nd,
                self.hd.as_mut_ptr() as *mut f32,
                if use_q8_head { self.act_q8.as_mut_ptr() } else { std::ptr::null_mut() },
                st,
            )
        })?;

        // Fork `side_stream` so `selector_hidden` runs IN PARALLEL with `lm_head` + `top16`
        // inside the captured CUDA Graph DAG!
        self.ev_fork.record(stream)?;
        self.side_stream.wait_event(&self.ev_fork)?;
        check(unsafe {
            ffi::barbatos_bf16_gemm_f32(
                self.weights.selector_hidden.as_ptr() as *const u16,
                self.hd.as_ptr() as *const f32,
                self.g.as_mut_ptr() as *mut f32,
                nd,
                QDF2_RANK as i32,
                QDF2_WIDTH as i32,
                self.side_stream.raw(),
            )
        })?;
        self.ev_join.record(&self.side_stream)?;

        let mut head_vocab = n_vocab;
        if let Some((ref draft_nv, dv)) = self.draft_head_nvfp4 {
            head_vocab = dv as i32;
            qdf2_nvfp4_f32(
                draft_nv,
                self.hd.as_ptr() as *const f32,
                self.logits.as_mut_ptr() as *mut f32,
                nd,
                head_vocab,
                QDF2_WIDTH as i32,
                self.nvfp4_scratch.as_mut(),
                st,
            )?;
        } else if let Some((ref draft_q8, dv)) = self.draft_head_q8_soa {
            head_vocab = dv as i32;
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    draft_q8.as_ptr(),
                    self.act_q8.as_ptr(),
                    self.logits.as_mut_ptr() as *mut f32,
                    nd,
                    head_vocab,
                    QDF2_WIDTH as i32,
                    st,
                )
            })?;
        } else if let Some(ref out_q8) = target_weights.output_q8_soa {
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    out_q8.as_ptr(),
                    self.act_q8.as_ptr(),
                    self.logits.as_mut_ptr() as *mut f32,
                    nd,
                    n_vocab,
                    QDF2_WIDTH as i32,
                    st,
                )
            })?;
        } else if let Some(ref out_nv) = target_weights.output_nvfp4 {
            qdf2_nvfp4_f32(
                out_nv,
                self.hd.as_ptr() as *const f32,
                self.logits.as_mut_ptr() as *mut f32,
                nd,
                n_vocab,
                QDF2_WIDTH as i32,
                self.nvfp4_scratch.as_mut(),
                st,
            )?;
        } else if let Some(ref out_bf) = target_weights.output {
            check(unsafe {
                ffi::barbatos_bf16_gemm_f32(
                    out_bf.as_ptr() as *const u16,
                    self.hd.as_ptr() as *const f32,
                    self.logits.as_mut_ptr() as *mut f32,
                    nd,
                    n_vocab,
                    QDF2_WIDTH as i32,
                    st,
                )
            })?;
        }

        check(unsafe {
            ffi::barbatos_qdf2_top16(
                self.logits.as_ptr() as *const f32,
                nd,
                head_vocab,
                cap,
                self.top_scr.as_mut_ptr(),
                self.cand.as_mut_ptr() as *mut i32,
                self.tail_lse.as_mut_ptr() as *mut f32,
                st,
            )
        })?;

        stream.wait_event(&self.ev_join)?;

        if let (Some(ref pred), Some(ref succ)) =
            (&self.weights.selector_pred, &self.weights.selector_succ)
        {
            check(unsafe {
                ffi::barbatos_qdf2_select(
                    self.meta_dev.as_ptr() as *const i32,
                    self.cand.as_ptr() as *const i32,
                    self.tail_lse.as_ptr() as *const f32,
                    self.g.as_ptr() as *const f32,
                    pred.as_ptr() as *const u16,
                    succ.as_ptr() as *const u16,
                    nd,
                    cap,
                    self.ids_dev.as_mut_ptr() as *mut i32,
                    self.conf_dev.as_mut_ptr() as *mut f32,
                    st,
                )
            })?;
        }
        Ok(())
    }

    /// Launch batched 5-layer Block-8 draft kernels across `batch` slots up to the active lane cap
    /// using slot-agnostic `k_rings_dev`/`v_rings_dev` indirection and parallel `lm_head || selector_hidden`!
    fn launch_draft_kernels_batch(
        &mut self,
        batch: usize,
        n_drafts: usize,
        target_weights: &Qwen4Weights,
        penalties: Option<DraftPenaltyPtrs>,
        sampled_select: bool,
        stream: &CudaStream,
    ) -> Result<()> {
        let te_ptr = if let Some(ref te_dev) = target_weights.token_embd {
            te_dev.as_ptr() as *const u16
        } else {
            self.anchor_embd_bf16.as_ptr() as *const u16
        };
        let st = stream.raw();
        let eps = self.weights.cfg.rms_norm_eps;
        let rope_theta = self.weights.cfg.rope_theta;
        let window = self.weights.cfg.sliding_window as i32;
        let cap = self
            .weights
            .cfg
            .dflash_config
            .final_logit_softcapping
            .unwrap_or(0.0);
        let n_ff = self.weights.cfg.intermediate_size as i32;
        let n_vocab = self.weights.cfg.vocab_size as i32;
        let q_dim = (QDF2_HEADS * QDF2_HEAD_DIM) as i32;
        let kv_dim = (QDF2_KV_HEADS * QDF2_HEAD_DIM) as i32;
        let b_i = batch as i32;
        let blk = (batch * QDF2_BLOCK) as i32;
        let ring_cap = QDF2_RING_CAP as i32;

        check(unsafe {
            ffi::barbatos_qdf2_block_inputs_norm_q8_batch(
                te_ptr,
                self.meta_dev.as_ptr() as *const i32,
                self.weights.mask_vec.as_ptr() as *const f32,
                self.weights.layers[0].attn_norm.as_ptr() as *const f32,
                eps,
                b_i,
                self.x.as_mut_ptr() as *mut f32,
                self.xn.as_mut_ptr() as *mut f32,
                self.act_q8.as_mut_ptr(),
                st,
            )
        })?;

        let n_layers = self.weights.layers.len();
        let use_tc_attn = cfg!(not(target_os = "macos")) && qdf2_tc_attn_enabled();
        let prune_l4_on = cfg!(not(target_os = "macos")) && qdf2_prune_l4_enabled();
        for l in 0..n_layers {
            let lw = &self.weights.layers[l];
            let k_rings_l = unsafe { (self.k_rings_dev.as_ptr() as *const u64).add(l * batch) };
            let v_rings_l = unsafe { (self.v_rings_dev.as_ptr() as *const u64).add(l * batch) };
            let prune_l4 = prune_l4_on && (l + 1 == n_layers) && n_drafts < QDF2_MAX_DRAFTS;
            let out_rows_per_blk = if prune_l4 { (n_drafts + 1) as i32 } else { QDF2_BLOCK as i32 };
            let post_rows = (batch as i32) * out_rows_per_blk;

            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    lw.conv_a.as_ptr(),
                    self.act_q8.as_ptr(),
                    self.dyn_buf.as_mut_ptr() as *mut f32,
                    blk,
                    QDF2_DYN as i32,
                    QDF2_WIDTH as i32,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_qdf2_conv2_pre_q8_batch(
                    self.xn.as_ptr() as *const f32,
                    self.dyn_buf.as_ptr() as *const f32,
                    lw.base_a.as_ptr() as *const f32,
                    b_i,
                    self.act_q8.as_mut_ptr(),
                    st,
                )
            })?;
            if let (Some(wq_q8), Some(wk_q8), Some(wv_q8)) =
                (lw.wq.as_q8_ptr(), lw.wk.as_q8_ptr(), lw.wv.as_q8_ptr())
            {
                check(unsafe {
                    ffi::barbatos_q8_0_soa_gemm_q6_preq_f32(
                        wq_q8,
                        self.q.as_mut_ptr() as *mut f32,
                        q_dim,
                        wk_q8,
                        self.kb.as_mut_ptr() as *mut f32,
                        kv_dim,
                        wv_q8,
                        self.vb.as_mut_ptr() as *mut f32,
                        kv_dim,
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        0,
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        0,
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        0,
                        self.act_q8.as_ptr(),
                        blk,
                        QDF2_WIDTH as i32,
                        st,
                    )
                })?;
            } else {
                qdf2_linear_q8_1_f32(
                    &lw.wq,
                    self.act_q8.as_ptr(),
                    self.q.as_mut_ptr() as *mut f32,
                    blk,
                    q_dim,
                    QDF2_WIDTH as i32,
                    self.nvfp4_scratch.as_mut(),
                    st,
                )?;
                qdf2_linear_q8_1_f32(
                    &lw.wk,
                    self.act_q8.as_ptr(),
                    self.kb.as_mut_ptr() as *mut f32,
                    blk,
                    kv_dim,
                    QDF2_WIDTH as i32,
                    self.nvfp4_scratch.as_mut(),
                    st,
                )?;
                qdf2_linear_q8_1_f32(
                    &lw.wv,
                    self.act_q8.as_ptr(),
                    self.vb.as_mut_ptr() as *mut f32,
                    blk,
                    kv_dim,
                    QDF2_WIDTH as i32,
                    self.nvfp4_scratch.as_mut(),
                    st,
                )?;
            }
            check(unsafe {
                ffi::barbatos_qdf2_block_qk_prep_batch(
                    self.q.as_ptr() as *const f32,
                    self.kb.as_ptr() as *const f32,
                    self.vb.as_ptr() as *const f32,
                    lw.q_norm.as_ptr() as *const f32,
                    lw.k_norm.as_ptr() as *const f32,
                    eps,
                    rope_theta,
                    self.meta_dev.as_ptr() as *const i32,
                    self.q_rot.as_mut_ptr() as *mut f32,
                    k_rings_l,
                    v_rings_l,
                    b_i,
                    ring_cap,
                    st,
                )
            })?;
            #[cfg(not(target_os = "macos"))]
            if use_tc_attn {
                check(unsafe {
                    ffi::barbatos_qdf2_block_attn_q8_tc_batch(
                        self.q_rot.as_ptr() as *const f32,
                        k_rings_l,
                        v_rings_l,
                        self.meta_dev.as_ptr() as *const i32,
                        b_i,
                        ring_cap,
                        window,
                        out_rows_per_blk,
                        self.act_q8.as_mut_ptr(),
                        st,
                    )
                })?;
            } else if prune_l4 {
                check(unsafe {
                    ffi::barbatos_qdf2_block_attn_q8_batch_rows(
                        self.q_rot.as_ptr() as *const f32,
                        k_rings_l,
                        v_rings_l,
                        self.meta_dev.as_ptr() as *const i32,
                        b_i,
                        ring_cap,
                        window,
                        out_rows_per_blk,
                        self.act_q8.as_mut_ptr(),
                        st,
                    )
                })?;
            } else {
                check(unsafe {
                    ffi::barbatos_qdf2_block_attn_q8_batch(
                        self.q_rot.as_ptr() as *const f32,
                        k_rings_l,
                        v_rings_l,
                        self.meta_dev.as_ptr() as *const i32,
                        b_i,
                        ring_cap,
                        window,
                        self.act_q8.as_mut_ptr(),
                        st,
                    )
                })?;
            }
            #[cfg(target_os = "macos")]
            {
                let _ = (use_tc_attn, out_rows_per_blk);
                check(unsafe {
                    ffi::barbatos_qdf2_block_attn_q8_batch(
                        self.q_rot.as_ptr() as *const f32,
                        k_rings_l,
                        v_rings_l,
                        self.meta_dev.as_ptr() as *const i32,
                        b_i,
                        ring_cap,
                        window,
                        self.act_q8.as_mut_ptr(),
                        st,
                    )
                })?;
            }
            qdf2_linear_q8_1_f32(
                &lw.wo,
                self.act_q8.as_ptr(),
                self.z.as_mut_ptr() as *mut f32,
                post_rows,
                QDF2_WIDTH as i32,
                q_dim,
                self.nvfp4_scratch.as_mut(),
                st,
            )?;
            #[cfg(not(target_os = "macos"))]
            if prune_l4 {
                check(unsafe {
                    ffi::barbatos_qdf2_conv2_post_add_norm_q8_strided(
                        self.z.as_ptr() as *const f32,
                        self.dyn_buf.as_ptr() as *const f32,
                        lw.base_a.as_ptr() as *const f32,
                        self.x.as_mut_ptr() as *mut f32,
                        lw.post_norm.as_ptr() as *const f32,
                        eps,
                        b_i,
                        out_rows_per_blk,
                        QDF2_BLOCK as i32,
                        self.xn.as_mut_ptr() as *mut f32,
                        self.act_q8.as_mut_ptr(),
                        st,
                    )
                })?;
            } else {
                check(unsafe {
                    ffi::barbatos_qdf2_conv2_post_add_norm_q8_batch(
                        self.z.as_ptr() as *const f32,
                        self.dyn_buf.as_ptr() as *const f32,
                        lw.base_a.as_ptr() as *const f32,
                        self.x.as_mut_ptr() as *mut f32,
                        lw.post_norm.as_ptr() as *const f32,
                        eps,
                        b_i,
                        self.xn.as_mut_ptr() as *mut f32,
                        self.act_q8.as_mut_ptr(),
                        st,
                    )
                })?;
            }
            #[cfg(target_os = "macos")]
            check(unsafe {
                ffi::barbatos_qdf2_conv2_post_add_norm_q8_batch(
                    self.z.as_ptr() as *const f32,
                    self.dyn_buf.as_ptr() as *const f32,
                    lw.base_a.as_ptr() as *const f32,
                    self.x.as_mut_ptr() as *mut f32,
                    lw.post_norm.as_ptr() as *const f32,
                    eps,
                    b_i,
                    self.xn.as_mut_ptr() as *mut f32,
                    self.act_q8.as_mut_ptr(),
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    lw.conv_f.as_ptr(),
                    self.act_q8.as_ptr(),
                    self.dyn_buf.as_mut_ptr() as *mut f32,
                    post_rows,
                    QDF2_DYN as i32,
                    QDF2_WIDTH as i32,
                    st,
                )
            })?;
            #[cfg(not(target_os = "macos"))]
            if prune_l4 {
                check(unsafe {
                    ffi::barbatos_qdf2_conv2_pre_q8_strided(
                        self.xn.as_ptr() as *const f32,
                        self.dyn_buf.as_ptr() as *const f32,
                        lw.base_f.as_ptr() as *const f32,
                        b_i,
                        out_rows_per_blk,
                        self.act_q8.as_mut_ptr(),
                        st,
                    )
                })?;
            } else {
                check(unsafe {
                    ffi::barbatos_qdf2_conv2_pre_q8_batch(
                        self.xn.as_ptr() as *const f32,
                        self.dyn_buf.as_ptr() as *const f32,
                        lw.base_f.as_ptr() as *const f32,
                        b_i,
                        self.act_q8.as_mut_ptr(),
                        st,
                    )
                })?;
            }
            #[cfg(target_os = "macos")]
            check(unsafe {
                ffi::barbatos_qdf2_conv2_pre_q8_batch(
                    self.xn.as_ptr() as *const f32,
                    self.dyn_buf.as_ptr() as *const f32,
                    lw.base_f.as_ptr() as *const f32,
                    b_i,
                    self.act_q8.as_mut_ptr(),
                    st,
                )
            })?;
            if let (Some(gate_q8), Some(up_q8), Some(down_q8)) =
                (lw.gate.as_q8_ptr(), lw.up.as_q8_ptr(), lw.down.as_q8_ptr())
            {
                check(unsafe {
                    ffi::barbatos_q8_0_soa_swiglu_preq_f32(
                        gate_q8,
                        up_q8,
                        self.act_q8.as_ptr(),
                        self.mlp_h.as_mut_ptr() as *mut f32,
                        post_rows,
                        n_ff,
                        QDF2_WIDTH as i32,
                        st,
                    )
                })?;
                check(unsafe {
                    ffi::barbatos_quantize_q8_1_f32(
                        self.mlp_h.as_ptr() as *const f32,
                        self.act_q8.as_mut_ptr(),
                        post_rows,
                        n_ff,
                        st,
                    )
                })?;
                check(unsafe {
                    ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        down_q8,
                        self.act_q8.as_ptr(),
                        self.z.as_mut_ptr() as *mut f32,
                        post_rows,
                        QDF2_WIDTH as i32,
                        n_ff,
                        st,
                    )
                })?;
            } else {
                let mlp_up_ptr = self
                    .mlp_up
                    .as_mut()
                    .ok_or_else(|| anyhow!("missing mlp_up buffer for NVFP4 DFlash2 MLP"))?
                    .as_mut_ptr() as *mut f32;
                qdf2_linear_q8_1_f32(
                    &lw.gate,
                    self.act_q8.as_ptr(),
                    self.mlp_h.as_mut_ptr() as *mut f32,
                    post_rows,
                    n_ff,
                    QDF2_WIDTH as i32,
                    self.nvfp4_scratch.as_mut(),
                    st,
                )?;
                qdf2_linear_q8_1_f32(
                    &lw.up,
                    self.act_q8.as_ptr(),
                    mlp_up_ptr,
                    post_rows,
                    n_ff,
                    QDF2_WIDTH as i32,
                    self.nvfp4_scratch.as_mut(),
                    st,
                )?;
                #[cfg(target_os = "linux")]
                check(unsafe {
                    ffi::barbatos_qwen4_nvfp4_dense_swiglu_f32(
                        self.mlp_h.as_ptr() as *const f32,
                        mlp_up_ptr as *const f32,
                        self.mlp_h.as_mut_ptr() as *mut f32,
                        post_rows * n_ff,
                        st,
                    )
                })?;
                let down_mat = lw
                    .down
                    .as_nvfp4()
                    .ok_or_else(|| anyhow!("mixed Q8/NVFP4 MLP down weight"))?;
                qdf2_nvfp4_f32(
                    down_mat,
                    self.mlp_h.as_ptr() as *const f32,
                    self.z.as_mut_ptr() as *mut f32,
                    post_rows,
                    QDF2_WIDTH as i32,
                    n_ff,
                    self.nvfp4_scratch.as_mut(),
                    st,
                )?;
            }
            let next_norm_ptr = if l + 1 < n_layers {
                self.weights.layers[l + 1].attn_norm.as_ptr() as *const f32
            } else {
                std::ptr::null()
            };
            #[cfg(not(target_os = "macos"))]
            if prune_l4 {
                check(unsafe {
                    ffi::barbatos_qdf2_conv2_post_add_norm_q8_strided(
                        self.z.as_ptr() as *const f32,
                        self.dyn_buf.as_ptr() as *const f32,
                        lw.base_f.as_ptr() as *const f32,
                        self.x.as_mut_ptr() as *mut f32,
                        next_norm_ptr,
                        eps,
                        b_i,
                        out_rows_per_blk,
                        out_rows_per_blk,
                        self.xn.as_mut_ptr() as *mut f32,
                        self.act_q8.as_mut_ptr(),
                        st,
                    )
                })?;
            } else {
                check(unsafe {
                    ffi::barbatos_qdf2_conv2_post_add_norm_q8_batch(
                        self.z.as_ptr() as *const f32,
                        self.dyn_buf.as_ptr() as *const f32,
                        lw.base_f.as_ptr() as *const f32,
                        self.x.as_mut_ptr() as *mut f32,
                        next_norm_ptr,
                        eps,
                        b_i,
                        self.xn.as_mut_ptr() as *mut f32,
                        self.act_q8.as_mut_ptr(),
                        st,
                    )
                })?;
            }
            #[cfg(target_os = "macos")]
            check(unsafe {
                ffi::barbatos_qdf2_conv2_post_add_norm_q8_batch(
                    self.z.as_ptr() as *const f32,
                    self.dyn_buf.as_ptr() as *const f32,
                    lw.base_f.as_ptr() as *const f32,
                    self.x.as_mut_ptr() as *mut f32,
                    next_norm_ptr,
                    eps,
                    b_i,
                    self.xn.as_mut_ptr() as *mut f32,
                    self.act_q8.as_mut_ptr(),
                    st,
                )
            })?;
        }

        let nd = n_drafts as i32;
        let total_nd = (batch * n_drafts) as i32;
        let use_q8_head = self.draft_head_nvfp4.is_none()
            && (self.draft_head_q8_soa.is_some() || target_weights.output_q8_soa.is_some());
        check(unsafe {
            ffi::barbatos_qdf2_norm_draft_rows_batch(
                self.x.as_ptr() as *const f32,
                self.weights.norm.as_ptr() as *const f32,
                eps,
                b_i,
                nd,
                self.hd.as_mut_ptr() as *mut f32,
                if use_q8_head { self.act_q8.as_mut_ptr() } else { std::ptr::null_mut() },
                st,
            )
        })?;

        self.ev_fork.record(stream)?;
        self.side_stream.wait_event(&self.ev_fork)?;
        check(unsafe {
            ffi::barbatos_bf16_gemm_f32(
                self.weights.selector_hidden.as_ptr() as *const u16,
                self.hd.as_ptr() as *const f32,
                self.g.as_mut_ptr() as *mut f32,
                total_nd,
                QDF2_RANK as i32,
                QDF2_WIDTH as i32,
                self.side_stream.raw(),
            )
        })?;
        self.ev_join.record(&self.side_stream)?;

        let mut head_vocab = n_vocab;
        if let Some((ref draft_nv, dv)) = self.draft_head_nvfp4 {
            head_vocab = dv as i32;
            qdf2_nvfp4_f32(
                draft_nv,
                self.hd.as_ptr() as *const f32,
                self.logits.as_mut_ptr() as *mut f32,
                total_nd,
                head_vocab,
                QDF2_WIDTH as i32,
                self.nvfp4_scratch.as_mut(),
                st,
            )?;
        } else if let Some((ref draft_q8, dv)) = self.draft_head_q8_soa {
            head_vocab = dv as i32;
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    draft_q8.as_ptr(),
                    self.act_q8.as_ptr(),
                    self.logits.as_mut_ptr() as *mut f32,
                    total_nd,
                    head_vocab,
                    QDF2_WIDTH as i32,
                    st,
                )
            })?;
        } else if let Some(ref out_q8) = target_weights.output_q8_soa {
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    out_q8.as_ptr(),
                    self.act_q8.as_ptr(),
                    self.logits.as_mut_ptr() as *mut f32,
                    total_nd,
                    n_vocab,
                    QDF2_WIDTH as i32,
                    st,
                )
            })?;
        } else if let Some(ref out_nv) = target_weights.output_nvfp4 {
            qdf2_nvfp4_f32(
                out_nv,
                self.hd.as_ptr() as *const f32,
                self.logits.as_mut_ptr() as *mut f32,
                total_nd,
                n_vocab,
                QDF2_WIDTH as i32,
                self.nvfp4_scratch.as_mut(),
                st,
            )?;
        } else if let Some(ref out_bf) = target_weights.output {
            check(unsafe {
                ffi::barbatos_bf16_gemm_f32(
                    out_bf.as_ptr() as *const u16,
                    self.hd.as_ptr() as *const f32,
                    self.logits.as_mut_ptr() as *mut f32,
                    total_nd,
                    n_vocab,
                    QDF2_WIDTH as i32,
                    st,
                )
            })?;
        }

        // Penalty-aware drafting: apply pre-staged slot presence/frequency/repetition penalties
        // to draft logits BEFORE top-16 extraction (<10 us, zero overhead when `penalties` is None).
        // When `draft_head_tok_to_col` is Some (general O(1) inverse table for frequency-ranked /
        // ASCII-prioritized / special-mapped draft vocabularies), every mapped token penalty lands
        // on its exact column with zero mid-vocab aliasing!
        if let Some(pen) = penalties {
            #[cfg(not(target_os = "macos"))]
            if let Some(ref t2c) = self.draft_head_tok_to_col {
                check(unsafe {
                    ffi::barbatos_qdf2_apply_penalties_invmap_f32(
                        self.logits.as_mut_ptr() as *mut f32,
                        total_nd,
                        head_vocab,
                        n_vocab,
                        t2c.as_ptr() as *const i32,
                        pen.descs_dev,
                        pen.ids_dev,
                        pen.counts_dev,
                        st,
                    )
                })?;
            } else if let Some(ref cmap) = self.draft_head_col_map {
                let base_rows = (head_vocab as usize).saturating_sub(QDF2_SPECIAL_COUNT);
                let spec_ptr = unsafe { (cmap.as_ptr() as *const i32).add(base_rows) };
                check(unsafe {
                    ffi::barbatos_qdf2_apply_penalties_mapped_f32(
                        self.logits.as_mut_ptr() as *mut f32,
                        total_nd,
                        head_vocab,
                        base_rows as i32,
                        spec_ptr,
                        pen.descs_dev,
                        pen.ids_dev,
                        pen.counts_dev,
                        st,
                    )
                })?;
            } else {
                check(unsafe {
                    ffi::barbatos_apply_penalties_f32(
                        self.logits.as_mut_ptr() as *mut f32,
                        total_nd,
                        head_vocab,
                        pen.descs_dev,
                        pen.ids_dev,
                        pen.counts_dev,
                        st,
                    )
                })?;
            }
            #[cfg(target_os = "macos")]
            if let Some(ref cmap) = self.draft_head_col_map {
                let base_rows = (head_vocab as usize).saturating_sub(QDF2_SPECIAL_COUNT);
                let spec_ptr = unsafe { (cmap.as_ptr() as *const i32).add(base_rows) };
                check(unsafe {
                    ffi::barbatos_qdf2_apply_penalties_mapped_f32(
                        self.logits.as_mut_ptr() as *mut f32,
                        total_nd,
                        head_vocab,
                        base_rows as i32,
                        spec_ptr,
                        pen.descs_dev,
                        pen.ids_dev,
                        pen.counts_dev,
                        st,
                    )
                })?;
            } else {
                check(unsafe {
                    ffi::barbatos_apply_penalties_f32(
                        self.logits.as_mut_ptr() as *mut f32,
                        total_nd,
                        head_vocab,
                        pen.descs_dev,
                        pen.ids_dev,
                        pen.counts_dev,
                        st,
                    )
                })?;
            }
        }

        if let Some(ref cmap) = self.draft_head_col_map {
            check(unsafe {
                ffi::barbatos_qdf2_top16_mapped(
                    self.logits.as_ptr() as *const f32,
                    total_nd,
                    n_vocab,
                    head_vocab,
                    cmap.as_ptr() as *const i32,
                    cap,
                    self.top_scr.as_mut_ptr(),
                    self.cand.as_mut_ptr() as *mut i32,
                    self.tail_lse.as_mut_ptr() as *mut f32,
                    st,
                )
            })?;
        } else {
            check(unsafe {
                ffi::barbatos_qdf2_top16(
                    self.logits.as_ptr() as *const f32,
                    total_nd,
                    head_vocab,
                    cap,
                    self.top_scr.as_mut_ptr(),
                    self.cand.as_mut_ptr() as *mut i32,
                    self.tail_lse.as_mut_ptr() as *mut f32,
                    st,
                )
            })?;
        }

        stream.wait_event(&self.ev_join)?;

        if let (Some(ref pred), Some(ref succ)) =
            (&self.weights.selector_pred, &self.weights.selector_succ)
        {
            #[cfg(not(target_os = "macos"))]
            if sampled_select {
                check(unsafe {
                    ffi::barbatos_qdf2_select_sampled_batch(
                        self.meta_dev.as_ptr() as *const i32,
                        self.cand.as_ptr() as *const i32,
                        self.tail_lse.as_ptr() as *const f32,
                        self.g.as_ptr() as *const f32,
                        pred.as_ptr() as *const u16,
                        succ.as_ptr() as *const u16,
                        self.draft_sample_params_dev.as_ptr(),
                        b_i,
                        nd,
                        cap,
                        self.ids_dev.as_mut_ptr() as *mut i32,
                        self.conf_dev.as_mut_ptr() as *mut f32,
                        self.draft_q_ids_dev.as_mut_ptr() as *mut i32,
                        self.draft_q_probs_dev.as_mut_ptr() as *mut f32,
                        st,
                    )
                })?;
            } else {
                check(unsafe {
                    ffi::barbatos_qdf2_select_batch(
                        self.meta_dev.as_ptr() as *const i32,
                        self.cand.as_ptr() as *const i32,
                        self.tail_lse.as_ptr() as *const f32,
                        self.g.as_ptr() as *const f32,
                        pred.as_ptr() as *const u16,
                        succ.as_ptr() as *const u16,
                        b_i,
                        nd,
                        cap,
                        self.ids_dev.as_mut_ptr() as *mut i32,
                        self.conf_dev.as_mut_ptr() as *mut f32,
                        st,
                    )
                })?;
            }
            #[cfg(target_os = "macos")]
            {
                let _ = sampled_select;
                check(unsafe {
                    ffi::barbatos_qdf2_select_batch(
                        self.meta_dev.as_ptr() as *const i32,
                        self.cand.as_ptr() as *const i32,
                        self.tail_lse.as_ptr() as *const f32,
                        self.g.as_ptr() as *const f32,
                        pred.as_ptr() as *const u16,
                        succ.as_ptr() as *const u16,
                        b_i,
                        nd,
                        cap,
                        self.ids_dev.as_mut_ptr() as *mut i32,
                        self.conf_dev.as_mut_ptr() as *mut f32,
                        st,
                    )
                })?;
            }
        }
        Ok(())
    }

    /// Lazily build an L2-resident compact draft LM head (`draft_vocab` rows, default 32,768 Q8_0
    /// = 68 MiB or 65,536 NVFP4 = 72 MiB when `BARBATOS_QWEN4_DFLASH2_NVFP4=1`) with smart
    /// `col_map` construction (guaranteed Qwen4 special tokens + optional frequency rank file
    /// `BARBATOS_QWEN4_DFLASH2_VOCAB_RANK_FILE` or low-ID BPE + ASCII/code/punct prioritization)
    /// and an O(1) inverse `tok_to_col` map for exact penalty alignment.
    fn ensure_draft_head(&mut self, target_weights: &Qwen4Weights, stream: &CudaStream) -> Result<()> {
        if self.draft_head_init_done {
            return Ok(());
        }
        // Ensure NVFP4 scratch exists whenever target LM head itself is NVFP4 (even under FULL_HEAD=1).
        #[cfg(target_os = "linux")]
        if self.nvfp4_scratch.is_none()
            && (qdf2_nvfp4_enabled() || target_weights.output_nvfp4.is_some())
        {
            let max_draft_rows = QDF2_MAX_BATCH_DRAFTS.max(QDF2_MAX_DRAFTS) as i32;
            let bytes = unsafe {
                ffi::barbatos_qwen4_nvfp4_dense_scratch_bytes(max_draft_rows, QDF2_WIDTH as i32)
            }
            .max(256);
            self.nvfp4_scratch = Some(DeviceBuf::alloc(bytes)?);
        }

        let default_full_head = cfg!(target_os = "macos");
        if std::env::var("BARBATOS_QWEN4_DFLASH2_FULL_HEAD")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(default_full_head)
        {
            self.draft_head_init_done = true;
            return Ok(());
        }
        let n_vocab = self.weights.cfg.vocab_size;
        let use_nvfp4_head = cfg!(target_os = "linux") && qdf2_nvfp4_enabled();
        let dv_raw = std::env::var("BARBATOS_QWEN4_DFLASH2_DRAFT_VOCAB").ok();
        let dv = resolve_draft_vocab(dv_raw.as_deref(), use_nvfp4_head);
        if dv == 0 || dv >= n_vocab || (dv & 63) != 0 {
            self.draft_head_init_done = true;
            return Ok(());
        }
        if target_weights.output_q8_soa.is_none()
            && target_weights.output_nvfp4.is_none()
            && (!use_nvfp4_head || target_weights.output.is_none())
        {
            self.draft_head_init_done = true;
            return Ok(());
        }

        let enable_special_map = std::env::var("BARBATOS_QWEN4_DFLASH2_SPECIAL_MAP")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true);
        let rank_file_path = std::env::var("BARBATOS_QWEN4_DFLASH2_VOCAB_RANK_FILE")
            .ok()
            .filter(|s| !s.trim().is_empty());
        let ranked_ids: Option<Vec<u32>> = if let Some(ref path) = rank_file_path {
            let contents = std::fs::read_to_string(path)
                .with_context(|| format!("reading BARBATOS_QWEN4_DFLASH2_VOCAB_RANK_FILE '{path}'"))?;
            Some(parse_vocab_rank_file(&contents)?)
        } else {
            None
        };
        let (vocab_pieces, extra_specials) = if enable_special_map && ranked_ids.is_none() {
            load_vocab_pieces_and_specials(target_weights, n_vocab)
        } else {
            (None, Vec::new())
        };

        let cmap_opt = if enable_special_map || ranked_ids.is_some() {
            Some(build_draft_col_map(
                n_vocab,
                dv,
                enable_special_map,
                ranked_ids.as_deref(),
                vocab_pieces.as_deref(),
                &extra_specials,
            )?)
        } else {
            None
        };

        let mut col_map_dev: Option<DeviceBuf> = None;
        let mut tok_to_col_dev: Option<DeviceBuf> = None;
        if let Some(ref dcm) = cmap_opt {
            let mut cm = DeviceBuf::alloc(dv * 4)?;
            let cm_bytes = unsafe {
                std::slice::from_raw_parts(dcm.col_map.as_ptr() as *const u8, dv * 4)
            };
            cm.copy_from_host_async(cm_bytes, stream)?;
            let mut t2c = DeviceBuf::alloc(n_vocab * 4)?;
            let t2c_bytes = unsafe {
                std::slice::from_raw_parts(dcm.tok_to_col.as_ptr() as *const u8, n_vocab * 4)
            };
            t2c.copy_from_host_async(t2c_bytes, stream)?;
            stream.sync()?;
            col_map_dev = Some(cm);
            tok_to_col_dev = Some(t2c);
        }

        let st = stream.raw();
        let blocks_per_row = QDF2_WIDTH / 32; // 64
        let qs_row_bytes = QDF2_WIDTH;        // 2048
        let ds_row_bytes = blocks_per_row * 2; // 128
        let src_qs_total = n_vocab * qs_row_bytes;
        let dst_qs_total = dv * qs_row_bytes;
        let dst_ds_total = dv * ds_row_bytes;

        if use_nvfp4_head {
            #[cfg(target_os = "linux")]
            {
                let nv_row_bytes = (QDF2_WIDTH / 64) * 36; // 1152 bytes/row -> 72 MiB at 64K
                if let Some(ref out_nv) = target_weights.output_nvfp4 {
                    let mut dst = DeviceBuf::alloc(dv * nv_row_bytes)?;
                    if let Some(ref cm) = col_map_dev {
                        check(unsafe {
                            ffi::barbatos_qdf2_gather_nvfp4_rows(
                                out_nv.buf.as_ptr(),
                                n_vocab as i32,
                                cm.as_ptr() as *const i32,
                                dv as i32,
                                nv_row_bytes as i32,
                                dst.as_mut_ptr(),
                                st,
                            )
                        })?;
                    } else {
                        check(unsafe {
                            ffi::barbatos_cuda_memcpy_d2d_async(
                                dst.as_mut_ptr(),
                                out_nv.buf.as_ptr(),
                                dv * nv_row_bytes,
                                st,
                            )
                        })?;
                    }
                    stream.sync()?;
                    self.draft_head_nvfp4 = Some((
                        Nvfp4DenseMatrix {
                            buf: dst,
                            global_scale: out_nv.global_scale,
                            out_dim: dv,
                            in_dim: QDF2_WIDTH,
                        },
                        dv,
                    ));
                } else if let Some(ref out_q8) = target_weights.output_q8_soa {
                    let mut tmp_q8 = DeviceBuf::alloc(dst_qs_total + dst_ds_total)?;
                    if let Some(ref cm) = col_map_dev {
                        check(unsafe {
                            ffi::barbatos_qdf2_gather_q8_soa_rows(
                                out_q8.as_ptr(),
                                n_vocab as i32,
                                cm.as_ptr() as *const i32,
                                dv as i32,
                                QDF2_WIDTH as i32,
                                tmp_q8.as_mut_ptr(),
                                st,
                            )
                        })?;
                    } else {
                        check(unsafe {
                            ffi::barbatos_cuda_memcpy_d2d_async(
                                tmp_q8.as_mut_ptr(),
                                out_q8.as_ptr(),
                                dst_qs_total,
                                st,
                            )
                        })?;
                        check(unsafe {
                            ffi::barbatos_cuda_memcpy_d2d_async(
                                (tmp_q8.as_mut_ptr() as *mut u8).add(dst_qs_total)
                                    as *mut std::ffi::c_void,
                                (out_q8.as_ptr() as *const u8).add(src_qs_total)
                                    as *const std::ffi::c_void,
                                dst_ds_total,
                                st,
                            )
                        })?;
                    }
                    let mut q8_host = vec![0u8; dst_qs_total + dst_ds_total];
                    tmp_q8.copy_to_host_async(&mut q8_host, stream)?;
                    stream.sync()?;
                    drop(tmp_q8);
                    let (nv_bytes, global_scale) =
                        crate::qwen4::nvfp4_dense::q8_0_soa_to_nvfp4_blocks(
                            &q8_host, dv, QDF2_WIDTH,
                        )
                        .map_err(|e| anyhow!("NVFP4 draft head quantize: {e}"))?;
                    let mut dst = DeviceBuf::alloc(nv_bytes.len())?;
                    dst.copy_from_host_async(&nv_bytes, stream)?;
                    stream.sync()?;
                    self.draft_head_nvfp4 = Some((
                        Nvfp4DenseMatrix {
                            buf: dst,
                            global_scale,
                            out_dim: dv,
                            in_dim: QDF2_WIDTH,
                        },
                        dv,
                    ));
                } else if let Some(ref out_bf16) = target_weights.output {
                    // Fallback when target LM head is raw BF16: read selected rows, quantize to NVFP4.
                    let mut bf16_all = vec![0u8; n_vocab * QDF2_WIDTH * 2];
                    out_bf16.copy_to_host_async(&mut bf16_all, stream)?;
                    stream.sync()?;
                    let mut f32_sel = Vec::with_capacity(dv * QDF2_WIDTH);
                    for c in 0..dv {
                        let tok = cmap_opt
                            .as_ref()
                            .map(|m| m.col_map[c] as usize)
                            .unwrap_or(c);
                        let row = &bf16_all[tok * QDF2_WIDTH * 2..(tok + 1) * QDF2_WIDTH * 2];
                        for ch in row.chunks_exact(2) {
                            let u = u16::from_le_bytes([ch[0], ch[1]]);
                            f32_sel.push(f32::from_bits((u as u32) << 16));
                        }
                    }
                    let (nv_bytes, global_scale) =
                        crate::qwen4::nvfp4_dense::f32_to_nvfp4_blocks(&f32_sel, dv, QDF2_WIDTH)
                            .map_err(|e| anyhow!("NVFP4 draft head BF16 quantize: {e}"))?;
                    let mut dst = DeviceBuf::alloc(nv_bytes.len())?;
                    dst.copy_from_host_async(&nv_bytes, stream)?;
                    stream.sync()?;
                    self.draft_head_nvfp4 = Some((
                        Nvfp4DenseMatrix {
                            buf: dst,
                            global_scale,
                            out_dim: dv,
                            in_dim: QDF2_WIDTH,
                        },
                        dv,
                    ));
                }
                tracing::info!(
                    draft_vocab = dv,
                    mib = (dv * nv_row_bytes) as f64 / (1024.0 * 1024.0),
                    ranked = rank_file_path.is_some(),
                    specials = cmap_opt.as_ref().map(|m| m.special_count).unwrap_or(0),
                    "initialized NVFP4 DFlash2 compact draft head"
                );
            }
        } else if let Some(ref out_q8) = target_weights.output_q8_soa {
            let mut buf = DeviceBuf::alloc(dst_qs_total + dst_ds_total)?;
            #[cfg(not(target_os = "macos"))]
            if let Some(ref cm) = col_map_dev {
                check(unsafe {
                    ffi::barbatos_qdf2_gather_q8_soa_rows(
                        out_q8.as_ptr(),
                        n_vocab as i32,
                        cm.as_ptr() as *const i32,
                        dv as i32,
                        QDF2_WIDTH as i32,
                        buf.as_mut_ptr(),
                        st,
                    )
                })?;
                stream.sync()?;
            } else {
                check(unsafe {
                    ffi::barbatos_cuda_memcpy_d2d_async(
                        buf.as_mut_ptr(),
                        out_q8.as_ptr(),
                        dst_qs_total,
                        st,
                    )
                })?;
                check(unsafe {
                    ffi::barbatos_cuda_memcpy_d2d_async(
                        (buf.as_mut_ptr() as *mut u8).add(dst_qs_total) as *mut std::ffi::c_void,
                        (out_q8.as_ptr() as *const u8).add(src_qs_total) as *const std::ffi::c_void,
                        dst_ds_total,
                        st,
                    )
                })?;
                stream.sync()?;
            }
            #[cfg(target_os = "macos")]
            {
                if let Some(ref dcm) = cmap_opt {
                    if dcm.is_legacy_contiguous_specials() && dcm.special_count > 0 {
                        let base_rows = dv - dcm.special_count;
                        let base_qs_bytes = base_rows * qs_row_bytes;
                        let spec_qs_bytes = dcm.special_count * qs_row_bytes;
                        let base_ds_bytes = base_rows * ds_row_bytes;
                        let spec_ds_bytes = dcm.special_count * ds_row_bytes;
                        check(unsafe {
                            ffi::barbatos_cuda_memcpy_d2d_async(
                                buf.as_mut_ptr(),
                                out_q8.as_ptr(),
                                base_qs_bytes,
                                st,
                            )
                        })?;
                        check(unsafe {
                            ffi::barbatos_cuda_memcpy_d2d_async(
                                (buf.as_mut_ptr() as *mut u8).add(base_qs_bytes)
                                    as *mut std::ffi::c_void,
                                (out_q8.as_ptr() as *const u8)
                                    .add(QDF2_SPECIAL_START * qs_row_bytes)
                                    as *const std::ffi::c_void,
                                spec_qs_bytes,
                                st,
                            )
                        })?;
                        check(unsafe {
                            ffi::barbatos_cuda_memcpy_d2d_async(
                                (buf.as_mut_ptr() as *mut u8).add(dst_qs_total)
                                    as *mut std::ffi::c_void,
                                (out_q8.as_ptr() as *const u8).add(src_qs_total)
                                    as *const std::ffi::c_void,
                                base_ds_bytes,
                                st,
                            )
                        })?;
                        check(unsafe {
                            ffi::barbatos_cuda_memcpy_d2d_async(
                                (buf.as_mut_ptr() as *mut u8).add(dst_qs_total + base_ds_bytes)
                                    as *mut std::ffi::c_void,
                                (out_q8.as_ptr() as *const u8)
                                    .add(src_qs_total + QDF2_SPECIAL_START * ds_row_bytes)
                                    as *const std::ffi::c_void,
                                spec_ds_bytes,
                                st,
                            )
                        })?;
                    } else {
                        check(unsafe {
                            ffi::barbatos_cuda_memcpy_d2d_async(
                                buf.as_mut_ptr(),
                                out_q8.as_ptr(),
                                dst_qs_total,
                                st,
                            )
                        })?;
                        check(unsafe {
                            ffi::barbatos_cuda_memcpy_d2d_async(
                                (buf.as_mut_ptr() as *mut u8).add(dst_qs_total)
                                    as *mut std::ffi::c_void,
                                (out_q8.as_ptr() as *const u8).add(src_qs_total)
                                    as *const std::ffi::c_void,
                                dst_ds_total,
                                st,
                            )
                        })?;
                    }
                    stream.sync()?;
                } else {
                    check(unsafe {
                        ffi::barbatos_cuda_memcpy_d2d_async(
                            buf.as_mut_ptr(),
                            out_q8.as_ptr(),
                            dst_qs_total,
                            st,
                        )
                    })?;
                    check(unsafe {
                        ffi::barbatos_cuda_memcpy_d2d_async(
                            (buf.as_mut_ptr() as *mut u8).add(dst_qs_total)
                                as *mut std::ffi::c_void,
                            (out_q8.as_ptr() as *const u8).add(src_qs_total)
                                as *const std::ffi::c_void,
                            dst_ds_total,
                            st,
                        )
                    })?;
                    stream.sync()?;
                }
            }
            self.draft_head_q8_soa = Some((buf, dv));
        }

        self.draft_head_col_map = col_map_dev;
        self.draft_head_tok_to_col = tok_to_col_dev;
        self.draft_head_init_done = true;
        Ok(())
    }
}

/// Device-resident pointers produced by `draft_block_many_async_gpu` for zero-sync GPU
/// Draft -> Verify handoff on the same CUDA stream (no mid-step `stream.sync()` or D2H copy).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Dflash2AsyncDraftPtrs {
    pub ids_dev: *const i32,
    pub q_ids_dev: *const i32,
    pub q_probs_dev: *const f32,
}

impl Qwen4Dflash2Runtime {
    /// True when the drafter runs 100% on GPU (`cpu_selector` disabled), allowing zero-sync
    /// GPU Draft -> Verify handoff without a mid-step host readback.
    #[inline]
    pub(crate) fn can_async_gpu_draft(&self) -> bool {
        self.weights.cpu_selector.is_none()
    }

    /// Draft up to 7 speculative tokens in ONE slot-agnostic CUDA-Graphed 5-layer pass (~0.5 ms!).
    /// Delegates to `draft_block_many(B=1)` so all 22+ KV slots share ONE cached graph per `n_drafts`
    /// with zero per-slot graph cache churn!
    pub fn draft_block(
        &mut self,
        df2_slot: &mut Qwen4Dflash2SlotState,
        anchor_id: u32,
        pos0: usize,
        n_drafts: usize,
        target_weights: &Qwen4Weights,
        stream: &CudaStream,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let mut slots = [df2_slot];
        let mut out =
            self.draft_block_many(&mut slots, &[anchor_id], &[pos0], n_drafts, target_weights, stream)?;
        Ok(out.pop().unwrap())
    }

    /// Batched DFlash2 drafting across all supported slots in ONE slot-agnostic
    /// CUDA Graph launch + ONE `stream.sync()` (reads drafter & LM head weights ONCE instead of B×!).
    pub fn draft_block_many(
        &mut self,
        df2_slots: &mut [&mut Qwen4Dflash2SlotState],
        anchors: &[u32],
        pos0s: &[usize],
        n_drafts: usize,
        target_weights: &Qwen4Weights,
        stream: &CudaStream,
    ) -> Result<Vec<(Vec<u32>, Vec<f32>)>> {
        let out = self.draft_block_many_with_opts(
            df2_slots,
            anchors,
            pos0s,
            n_drafts,
            target_weights,
            None,
            None,
            stream,
        )?;
        Ok(out.into_iter().map(|(ids, confs, _)| (ids, confs)).collect())
    }

    /// Single-lane penalty-aware & optionally sampled DFlash2 drafting for exact speculative rejection.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draft_block_with_opts(
        &mut self,
        df2_slot: &mut Qwen4Dflash2SlotState,
        anchor_id: u32,
        pos0: usize,
        n_drafts: usize,
        target_weights: &Qwen4Weights,
        penalties: Option<DraftPenaltyPtrs>,
        sampling_opts: Option<(Qwen4SamplingParams, SampleTopKpParamsGpu)>,
        stream: &CudaStream,
    ) -> Result<(Vec<u32>, Vec<f32>, Vec<DraftTokenDist>)> {
        let mut slots = [df2_slot];
        let sp_arr = sampling_opts.map(|pair| [pair]);
        let mut out = self.draft_block_many_with_opts(
            &mut slots,
            &[anchor_id],
            &[pos0],
            n_drafts,
            target_weights,
            penalties,
            sp_arr.as_ref().map(|a| a.as_slice()),
            stream,
        )?;
        Ok(out.pop().unwrap())
    }

    /// Shared setup + CUDA Graph launch for batched DFlash2 drafting (no D2H readback or sync).
    /// Returns `sampled_select` indicating whether `draft_q_ids_dev`/`draft_q_probs_dev` were populated.
    #[allow(clippy::too_many_arguments)]
    fn launch_draft_block_many_gpu(
        &mut self,
        df2_slots: &mut [&mut Qwen4Dflash2SlotState],
        anchors: &[u32],
        pos0s: &[usize],
        n_drafts: usize,
        target_weights: &Qwen4Weights,
        penalties: Option<DraftPenaltyPtrs>,
        sampling_opts: Option<&[(Qwen4SamplingParams, SampleTopKpParamsGpu)]>,
        stream: &CudaStream,
    ) -> Result<bool> {
        let batch = df2_slots.len();
        for (bi, &aid) in anchors.iter().enumerate() {
            if (aid as usize) >= self.weights.cfg.vocab_size {
                bail!(
                    "DFlash2 draft_block_many anchor[{bi}]={aid} >= vocab_size={}",
                    self.weights.cfg.vocab_size
                );
            }
        }
        self.ensure_draft_head(target_weights, stream)?;

        let apply_pen = penalties.is_some();
        if let Some(pen) = penalties {
            if apply_pen {
                let key = pen.addr_key();
                if self.cached_pen_ptrs != Some(key) {
                    self.draft_many_graphs.retain(|k| (k.3 & 1) == 0);
                    self.cached_pen_ptrs = Some(key);
                }
            }
        }
        let sampled_select = sampling_opts
            .map(|sp| sp.iter().any(|(s, _)| s.temperature > 0.0))
            .unwrap_or(false);
        if let Some(sp_slice) = sampling_opts {
            if sampled_select {
                let sp_bytes = batch * std::mem::size_of::<SampleTopKpParamsGpu>();
                unsafe {
                    let dst = std::slice::from_raw_parts_mut(
                        self.draft_sample_params_pinned.as_mut_ptr() as *mut SampleTopKpParamsGpu,
                        batch,
                    );
                    for (bi, &(_, mut gpu_p)) in sp_slice.iter().enumerate() {
                        gpu_p.per_row = 1;
                        dst[bi] = gpu_p;
                    }
                }
                self.draft_sample_params_dev.copy_from_host_async(
                    &self.draft_sample_params_pinned.as_slice()[..sp_bytes],
                    stream,
                )?;
            }
        }

        let cpu_embd = target_weights.token_embd.is_none();
        if cpu_embd {
            let mut rows_f32 = vec![0.0f32; batch * QDF2_WIDTH];
            target_weights
                .pack
                .read_token_embd_rows_f32(anchors, &mut rows_f32)?;
            let mut rows_bf16 = vec![0u16; batch * QDF2_WIDTH];
            for (dst, &v) in rows_bf16.iter_mut().zip(rows_f32.iter()) {
                let u = v.to_bits();
                *dst = if (u & 0x7fff_ffff) > 0x7f80_0000 {
                    ((u >> 16) | 0x0040) as u16
                } else {
                    let rb = 0x0000_7fffu32 + ((u >> 16) & 1);
                    (u.wrapping_add(rb) >> 16) as u16
                };
            }
            let bf16_bytes = unsafe {
                std::slice::from_raw_parts(rows_bf16.as_ptr() as *const u8, batch * QDF2_WIDTH * 2)
            };
            self.anchor_embd_bf16
                .copy_from_host_async(bf16_bytes, stream)?;
            self.anchor_zero_meta
                .copy_from_host_async(&0i32.to_le_bytes(), stream)?;
        }

        // Stage per-lane metadata + per-layer KV ring pointer tables via pinned memory (1 async H2D each)
        let n_layers = self.weights.layers.len();
        let meta_i32 = unsafe {
            std::slice::from_raw_parts_mut(self.meta_pinned.as_mut_ptr() as *mut i32, batch * 3)
        };
        for bi in 0..batch {
            meta_i32[bi * 3] = if cpu_embd { bi as i32 } else { anchors[bi] as i32 };
            meta_i32[bi * 3 + 1] = pos0s[bi] as i32;
            meta_i32[bi * 3 + 2] = df2_slots[bi].lo as i32;
        }
        let rings_u64 = unsafe {
            std::slice::from_raw_parts_mut(
                self.rings_pinned.as_mut_ptr() as *mut u64,
                n_layers * batch * 2,
            )
        };
        let half = n_layers * batch;
        for l in 0..n_layers {
            for bi in 0..batch {
                rings_u64[l * batch + bi] = df2_slots[bi].k_ring[l].as_ptr() as u64;
                rings_u64[half + l * batch + bi] = df2_slots[bi].v_ring[l].as_ptr() as u64;
            }
        }
        let rings_bytes = half * 8;
        self.meta_dev
            .copy_from_host_async(&self.meta_pinned.as_slice()[..batch * 3 * 4], stream)?;
        self.k_rings_dev
            .copy_from_host_async(&self.rings_pinned.as_slice()[..rings_bytes], stream)?;
        self.v_rings_dev.copy_from_host_async(
            &self.rings_pinned.as_slice()[rings_bytes..rings_bytes * 2],
            stream,
        )?;

        let graph_flags: u8 = (if apply_pen { 1 } else { 0 }) | (if sampled_select { 2 } else { 0 });
        let has_short_head =
            self.draft_head_q8_soa.is_some() || self.draft_head_nvfp4.is_some();
        let gkey = (batch, n_drafts, has_short_head, graph_flags);
        static DISABLE_QDF2_GRAPH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let disable_graph = *DISABLE_QDF2_GRAPH.get_or_init(|| {
            std::env::var("BARBATOS_QWEN4_DFLASH2_DISABLE_GRAPH")
                .map(|v| !v.is_empty() && v != "0" && !v.eq_ignore_ascii_case("false"))
                .unwrap_or(false)
        });
        let shape = GraphShape::new(GraphBank::Draft, batch, n_drafts, gkey.2);
        let mut ran_via_graph = false;
        if !disable_graph {
            if self.draft_many_graphs.try_hit(gkey, |graph| graph.launch(stream))? {
                self.graph_probe.hit(shape);
                self.graph_replays += 1;
                ran_via_graph = true;
            } else {
                self.graph_probe.miss(shape);
                let min_free = crate::qwen4::graphs::graph_capture_min_free_bytes();
                let mut can_capture = crate::qwen4::graphs::has_free_vram_bytes(min_free);
                if !can_capture {
                    let evicted = self.clear_cached_graphs();
                    can_capture = crate::qwen4::graphs::has_free_vram_bytes(min_free);
                    if !can_capture {
                        tracing::warn!(
                            batch,
                            n_drafts,
                            evicted,
                            free_mib = crate::qwen4::graphs::cuda_free_vram_bytes().unwrap_or(0) / (1024 * 1024),
                            min_free_mib = min_free / (1024 * 1024),
                            "skipping DFlash2 batched draft CUDA graph capture due to low free VRAM; running eager"
                        );
                    }
                }
                if can_capture {
                    let mut measurement = self.graph_probe.start();
                    stream.sync()?;
                    measurement.synced();
                    CudaGraphExec::begin_capture(stream)?;
                    let res = self.launch_draft_kernels_batch(
                        batch,
                        n_drafts,
                        target_weights,
                        if apply_pen { penalties } else { None },
                        sampled_select,
                        stream,
                    );
                    measurement.recorded();
                    let graph = CudaGraphExec::end_capture(stream);
                    measurement.instantiated();
                    res?;
                    match graph {
                        Ok(graph) => {
                            let before_insert = self.draft_many_graphs.len().saturating_add(1);
                            self.draft_many_graphs.admit(
                                gkey,
                                graph,
                                |map, limit| {
                                    crate::qwen4::graphs::evict_one_prefer_pred(map, limit, |k| {
                                        let cap = crate::qwen4::qwen4_batch_spec_max_b();
                                        let steady = if k.0 > 1 {
                                            crate::qwen4::batch_draft_limit(k.0, cap)
                                        } else {
                                            QDF2_MAX_DRAFTS
                                        };
                                        k.1 != steady
                                    });
                                },
                                |exec| exec.launch(stream),
                            )?;
                            self.graph_probe.filled(
                                shape, measurement,
                                before_insert.saturating_sub(self.draft_many_graphs.len()),
                            );
                            self.graph_captures += 1;
                            ran_via_graph = true;
                        }
                        Err(e) => {
                            let evicted = self.clear_cached_graphs();
                            tracing::warn!(
                                batch,
                                n_drafts,
                                evicted,
                                error = %e,
                                "DFlash2 batched draft CUDA graph instantiate failed; evicted graphs and falling back to eager"
                            );
                        }
                    }
                }
            }
        }
        if !ran_via_graph {
            self.launch_draft_kernels_batch(
                batch,
                n_drafts,
                target_weights,
                if apply_pen { penalties } else { None },
                sampled_select,
                stream,
            )?;
        }
        Ok(sampled_select)
    }

    /// Zero-sync GPU batched draft launch: enqueues the DFlash2 CUDA Graph on `stream` with
    /// NO D2H copy and NO `stream.sync()`, returning device pointers for direct GPU Draft->Verify handoff.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draft_block_many_async_gpu(
        &mut self,
        df2_slots: &mut [&mut Qwen4Dflash2SlotState],
        anchors: &[u32],
        pos0s: &[usize],
        n_drafts: usize,
        target_weights: &Qwen4Weights,
        penalties: Option<DraftPenaltyPtrs>,
        sampling_opts: Option<&[(Qwen4SamplingParams, SampleTopKpParamsGpu)]>,
        stream: &CudaStream,
    ) -> Result<Dflash2AsyncDraftPtrs> {
        let batch = df2_slots.len();
        if batch == 0 || batch != anchors.len() || batch != pos0s.len() {
            bail!(
                "DFlash2 draft_block_many_async_gpu invalid lengths: slots={batch} anchors={} pos0s={}",
                anchors.len(),
                pos0s.len()
            );
        }
        if let Some(sp) = sampling_opts {
            if sp.len() != batch {
                bail!(
                    "DFlash2 draft_block_many_async_gpu sampling_opts mismatch: slots={batch} sampling={}",
                    sp.len()
                );
            }
        }
        if self.weights.cpu_selector.is_some() {
            bail!("DFlash2 draft_block_many_async_gpu requires GPU selector");
        }
        let n_drafts = n_drafts.clamp(1, QDF2_MAX_DRAFTS);
        if !draft_fits_one_launch(batch, n_drafts, crate::qwen4::qwen4_batch_spec_max_b()) {
            bail!(
                "DFlash2 draft_block_many_async_gpu shape B={batch} n_drafts={n_drafts} exceeds single-launch cap"
            );
        }
        let sampled_select = self.launch_draft_block_many_gpu(
            df2_slots,
            anchors,
            pos0s,
            n_drafts,
            target_weights,
            penalties,
            sampling_opts,
            stream,
        )?;
        Ok(Dflash2AsyncDraftPtrs {
            ids_dev: self.ids_dev.as_ptr() as *const i32,
            q_ids_dev: if sampled_select {
                self.draft_q_ids_dev.as_ptr() as *const i32
            } else {
                std::ptr::null()
            },
            q_probs_dev: if sampled_select {
                self.draft_q_probs_dev.as_ptr() as *const f32
            } else {
                std::ptr::null()
            },
        })
    }

    /// Zero-extra-forward-pass DDTree bilinear beam draft for B=1:
    /// runs the SINGLE cached DFlash2 forward pass to produce top-16 `cand` + `tail_lse` + `g`,
    /// then immediately launches `barbatos_qdf2_select_tree_f32` into `out_tree_dev`.
    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draft_tree_async_gpu(
        &mut self,
        df2_slot: &mut Qwen4Dflash2SlotState,
        anchor_token: u32,
        pos0: usize,
        n_drafts: usize,
        tree_nodes: usize,
        max_branches: usize,
        target_weights: &Qwen4Weights,
        penalties: Option<DraftPenaltyPtrs>,
        out_tree_dev: *mut ffi::BarbatosQwen4TreeMeta,
        stream: &CudaStream,
    ) -> Result<()> {
        let mut slot_refs = [df2_slot];
        let _ = self.draft_block_many_async_gpu(
            &mut slot_refs,
            &[anchor_token],
            &[pos0],
            n_drafts,
            target_weights,
            penalties,
            None,
            stream,
        )?;
        let cap = self
            .weights
            .cfg
            .dflash_config
            .final_logit_softcapping
            .unwrap_or(0.0);
        let (pred_ptr, succ_ptr) = match (&self.weights.selector_pred, &self.weights.selector_succ) {
            (Some(p), Some(s)) => (p.as_ptr() as *const u16, s.as_ptr() as *const u16),
            _ => (std::ptr::null(), std::ptr::null()),
        };
        check(unsafe {
            ffi::barbatos_qdf2_select_tree_f32(
                self.meta_dev.as_ptr() as *const i32,
                self.cand.as_ptr() as *const i32,
                self.tail_lse.as_ptr() as *const f32,
                self.g.as_ptr() as *const f32,
                pred_ptr,
                succ_ptr,
                n_drafts as i32,
                tree_nodes as i32,
                max_branches as i32,
                cap,
                out_tree_dev,
                stream.raw(),
            )
        })?;
        Ok(())
    }

    /// Batched DFlash2 drafting with optional GPU logit penalties and optional top-16 sampled
    /// candidate selection (returning exact `DraftTokenDist` per drafted position).
    ///
    /// When `penalties` is `None` and `sampling_opts` is `None`, runs the exact zero-overhead
    /// greedy CUDA Graph path.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draft_block_many_with_opts(
        &mut self,
        df2_slots: &mut [&mut Qwen4Dflash2SlotState],
        anchors: &[u32],
        pos0s: &[usize],
        n_drafts: usize,
        target_weights: &Qwen4Weights,
        penalties: Option<DraftPenaltyPtrs>,
        sampling_opts: Option<&[(Qwen4SamplingParams, SampleTopKpParamsGpu)]>,
        stream: &CudaStream,
    ) -> Result<Vec<(Vec<u32>, Vec<f32>, Vec<DraftTokenDist>)>> {
        let batch = df2_slots.len();
        if batch == 0 {
            return Ok(Vec::new());
        }
        if batch != anchors.len() || batch != pos0s.len() {
            bail!(
                "DFlash2 draft_block_many length mismatch: slots={batch} anchors={} pos0s={}",
                anchors.len(),
                pos0s.len()
            );
        }
        if let Some(sp) = sampling_opts {
            if sp.len() != batch {
                bail!(
                    "DFlash2 draft_block_many sampling_opts mismatch: slots={batch} sampling={}",
                    sp.len()
                );
            }
        }
        let n_drafts = n_drafts.clamp(1, QDF2_MAX_DRAFTS);
        if !draft_fits_one_launch(batch, n_drafts, crate::qwen4::qwen4_batch_spec_max_b()) {
            // Chunk fallback if called with oversized batch
            let mut out = Vec::with_capacity(batch);
            for i in 0..batch {
                out.push(self.draft_block_with_opts(
                    df2_slots[i],
                    anchors[i],
                    pos0s[i],
                    n_drafts,
                    target_weights,
                    if i == 0 { penalties } else { None },
                    sampling_opts.map(|s| s[i]),
                    stream,
                )?);
            }
            return Ok(out);
        }
        let sampled_select = self.launch_draft_block_many_gpu(
            df2_slots,
            anchors,
            pos0s,
            n_drafts,
            target_weights,
            penalties,
            sampling_opts,
            stream,
        )?;

        let total_nd = batch * n_drafts;
        if let Some(ref cpu_sel) = self.weights.cpu_selector {
            let mut cand_h = vec![0i32; total_nd * 2 * QDF2_TOPK];
            let mut tail_h = vec![0.0f32; total_nd * 2];
            let mut g_h = vec![0.0f32; total_nd * QDF2_RANK];
            unsafe {
                self.cand.copy_to_host_async(
                    std::slice::from_raw_parts_mut(
                        cand_h.as_mut_ptr() as *mut u8,
                        cand_h.len() * 4,
                    ),
                    stream,
                )?;
                self.tail_lse.copy_to_host_async(
                    std::slice::from_raw_parts_mut(
                        tail_h.as_mut_ptr() as *mut u8,
                        tail_h.len() * 4,
                    ),
                    stream,
                )?;
                self.g.copy_to_host_async(
                    std::slice::from_raw_parts_mut(g_h.as_mut_ptr() as *mut u8, g_h.len() * 4),
                    stream,
                )?;
            }
            stream.sync()?;
            let cap = self
                .weights
                .cfg
                .dflash_config
                .final_logit_softcapping
                .unwrap_or(0.0);
            let mut out = Vec::with_capacity(batch);
            for bi in 0..batch {
                let c_stride = n_drafts * 2 * QDF2_TOPK;
                let t_stride = n_drafts * 2;
                let g_stride = n_drafts * QDF2_RANK;
                if let Some(sp_slice) = sampling_opts {
                    let (sp, gpu_p) = sp_slice[bi];
                    out.push(cpu_sel.select_sampled(
                        anchors[bi] as i32,
                        &cand_h[bi * c_stride..(bi + 1) * c_stride],
                        &tail_h[bi * t_stride..(bi + 1) * t_stride],
                        &g_h[bi * g_stride..(bi + 1) * g_stride],
                        n_drafts,
                        cap,
                        sp,
                        gpu_p.seed,
                    ));
                } else {
                    let (ids, confs) = cpu_sel.select(
                        anchors[bi] as i32,
                        &cand_h[bi * c_stride..(bi + 1) * c_stride],
                        &tail_h[bi * t_stride..(bi + 1) * t_stride],
                        &g_h[bi * g_stride..(bi + 1) * g_stride],
                        n_drafts,
                        cap,
                    );
                    let dists = ids.iter().map(|&id| DraftTokenDist::one_hot(id)).collect();
                    out.push((ids, confs, dists));
                }
            }
            return Ok(out);
        }

        let nbytes = total_nd * 4;
        self.ids_dev
            .copy_to_host_async(&mut self.ids_pinned.as_mut_slice()[..nbytes], stream)?;
        self.conf_dev
            .copy_to_host_async(&mut self.conf_pinned.as_mut_slice()[..nbytes], stream)?;
        let q_bytes = total_nd * QDF2_TOPK * 4;
        #[cfg(not(target_os = "macos"))]
        if sampled_select {
            self.draft_q_ids_dev
                .copy_to_host_async(&mut self.draft_q_ids_pinned.as_mut_slice()[..q_bytes], stream)?;
            self.draft_q_probs_dev
                .copy_to_host_async(&mut self.draft_q_probs_pinned.as_mut_slice()[..q_bytes], stream)?;
        }
        #[cfg(target_os = "macos")]
        let _ = q_bytes;
        stream.sync()?;

        let ids_i32 = unsafe {
            std::slice::from_raw_parts(self.ids_pinned.as_ptr() as *const i32, total_nd)
        };
        let confs_f32 = unsafe {
            std::slice::from_raw_parts(self.conf_pinned.as_ptr() as *const f32, total_nd)
        };
        let q_ids_i32 = unsafe {
            std::slice::from_raw_parts(
                self.draft_q_ids_pinned.as_ptr() as *const i32,
                total_nd * QDF2_TOPK,
            )
        };
        let q_probs_f32 = unsafe {
            std::slice::from_raw_parts(
                self.draft_q_probs_pinned.as_ptr() as *const f32,
                total_nd * QDF2_TOPK,
            )
        };
        let mut out = Vec::with_capacity(batch);
        for bi in 0..batch {
            let off = bi * n_drafts;
            let ids: Vec<u32> = ids_i32[off..off + n_drafts]
                .iter()
                .map(|&x| x.max(0) as u32)
                .collect();
            let confs = confs_f32[off..off + n_drafts].to_vec();
            let mut dists = Vec::with_capacity(n_drafts);
            if sampled_select && cfg!(not(target_os = "macos")) {
                for d in 0..n_drafts {
                    let qoff = (off + d) * QDF2_TOPK;
                    let mut dist = DraftTokenDist::default();
                    dist.ids.copy_from_slice(&q_ids_i32[qoff..qoff + QDF2_TOPK]);
                    dist.probs
                        .copy_from_slice(&q_probs_f32[qoff..qoff + QDF2_TOPK]);
                    dists.push(dist);
                }
            } else {
                for &id in &ids {
                    dists.push(DraftTokenDist::one_hot(id));
                }
            }
            out.push((ids, confs, dists));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod batch_stats_tests {
    use super::*;

    #[test]
    fn dflash2_batch_stats_bucket_boundaries_and_json() {
        let mut s = Qwen4Dflash2BatchStats::default();
        // b_len=0 is ignored
        s.record_lane(0, 5);
        // B=1
        s.record_lane(1, 5);
        s.record_lane(1, 4);
        // B=2..=6
        s.record_lane(2, 3);
        s.record_lane(6, 4);
        // B=7..=8
        s.record_lane(7, 2);
        s.record_lane(8, 3);
        // B=9..=12
        s.record_lane(9, 2);
        s.record_lane(12, 1);
        // B=13..=16
        s.record_lane(13, 2);
        s.record_lane(16, 2);
        // B=17..=24
        s.record_lane(17, 2);
        s.record_lane(24, 1);

        assert_eq!(s.b1, Qwen4Dflash2BucketStat { steps: 2, accepted: 9 });
        assert_eq!(s.b2_6, Qwen4Dflash2BucketStat { steps: 2, accepted: 7 });
        assert_eq!(s.b7_8, Qwen4Dflash2BucketStat { steps: 2, accepted: 5 });
        assert_eq!(s.b9_12, Qwen4Dflash2BucketStat { steps: 2, accepted: 3 });
        assert_eq!(s.b13_16, Qwen4Dflash2BucketStat { steps: 2, accepted: 4 });
        assert_eq!(s.b17_24, Qwen4Dflash2BucketStat { steps: 2, accepted: 3 });

        let j = s.to_json_value();
        assert_eq!(j["b1"]["steps"], 2);
        assert_eq!(j["b1"]["accepted"], 9);
        assert_eq!(j["b1"]["mean_accept_len"], 4.5);
        assert_eq!(j["b2_6"]["mean_accept_len"], 3.5);
        assert_eq!(j["b7_8"]["mean_accept_len"], 2.5);
        assert_eq!(j["b9_12"]["mean_accept_len"], 1.5);
        assert_eq!(j["b13_16"]["mean_accept_len"], 2.0);
        assert_eq!(j["b17_24"]["steps"], 2);
        assert_eq!(j["b17_24"]["accepted"], 3);
        assert_eq!(j["b17_24"]["mean_accept_len"], 1.5);

        let empty = Qwen4Dflash2BatchStats::default().to_json_value();
        for key in ["b1", "b2_6", "b7_8", "b9_12", "b13_16", "b17_24"] {
            assert_eq!(empty[key]["steps"], 0);
            assert_eq!(empty[key]["accepted"], 0);
            assert_eq!(empty[key]["mean_accept_len"], 0.0);
        }
    }
}

#[cfg(test)]
mod drafter_turbo_tests {
    use super::*;

    fn assert_bijective_and_aligned(m: &DraftColMap, n_vocab: usize, dv: usize) {
        assert_eq!(m.col_map.len(), dv);
        assert_eq!(m.tok_to_col.len(), n_vocab);
        let mut seen = vec![false; n_vocab];
        for (col, &tok) in m.col_map.iter().enumerate() {
            assert!(tok >= 0 && (tok as usize) < n_vocab, "tok {tok} out of range");
            let u = tok as usize;
            assert!(!seen[u], "duplicate token {u} in col_map");
            seen[u] = true;
            assert_eq!(
                m.tok_to_col[u], col as i32,
                "inverse tok_to_col[{u}]={} != col {col}",
                m.tok_to_col[u]
            );
        }
        let mut mapped_count = 0usize;
        for tok in 0..n_vocab {
            if seen[tok] {
                mapped_count += 1;
                let col = m.tok_to_col[tok];
                assert!(col >= 0 && (col as usize) < dv);
                assert_eq!(m.col_map[col as usize], tok as i32);
            } else {
                assert_eq!(
                    m.tok_to_col[tok], -1,
                    "unmapped token {tok} must have tok_to_col=-1 (no penalty aliasing!)"
                );
            }
        }
        assert_eq!(mapped_count, dv);
    }

    #[test]
    fn env_flag_parsers_and_vocab_defaults() {
        assert!(parse_bool_default_on(None));
        assert!(parse_bool_default_on(Some("1")));
        assert!(parse_bool_default_on(Some("true")));
        assert!(!parse_bool_default_on(Some("0")));
        assert!(!parse_bool_default_on(Some("false")));
        assert!(!parse_bool_default_on(Some("FALSE")));
        assert!(!parse_bool_default_on(Some("")));

        assert!(!parse_bool_default_off(None));
        assert!(!parse_bool_default_off(Some("0")));
        assert!(!parse_bool_default_off(Some("false")));
        assert!(parse_bool_default_off(Some("1")));
        assert!(parse_bool_default_off(Some("true")));
        assert!(parse_bool_default_off(Some("TRUE")));

        assert_eq!(resolve_draft_vocab(None, false), 32_768);
        assert_eq!(resolve_draft_vocab(None, true), 65_536);
        assert_eq!(resolve_draft_vocab(Some("32768"), true), 32_768);
        assert_eq!(resolve_draft_vocab(Some("65536"), false), 65_536);
        assert_eq!(resolve_draft_vocab(Some("98304"), true), 98_304);
    }

    #[test]
    fn vocab_rank_file_parsers() {
        assert_eq!(parse_vocab_rank_file("").unwrap(), Vec::<u32>::new());
        assert_eq!(parse_vocab_rank_file("[10, 42, 7]").unwrap(), vec![10, 42, 7]);
        assert_eq!(
            parse_vocab_rank_file(r#"{"token_ids": [3, 1, 4]}"#).unwrap(),
            vec![3, 1, 4]
        );
        assert_eq!(
            parse_vocab_rank_file(r#"{"ids": [9, 8]}"#).unwrap(),
            vec![9, 8]
        );
        let tsv = "# top tokens\n\n100\t50000\n200, 40000\n300 30000\n400\n";
        assert_eq!(parse_vocab_rank_file(tsv).unwrap(), vec![100, 200, 300, 400]);
        assert!(parse_vocab_rank_file("not_a_number").is_err());
    }

    #[test]
    fn col_map_always_includes_qwen4_specials_across_sizes() {
        const N_VOCAB: usize = 248_320;
        // Key Qwen4 control/special token IDs in 248_044..248_108:
        // <|endoftext|>=248044, <|im_start|>=248045, <|im_end|>=248046,
        // <think>=248068, </think>=248069, <tool_call>=248070, </tool_call>=248071
        let required_specials = [248_044i32, 248_045, 248_046, 248_068, 248_069, 248_070, 248_071];
        for &dv in &[32_768usize, 65_536, 98_304] {
            let m = build_draft_col_map(N_VOCAB, dv, true, None, None, &[]).unwrap();
            assert_bijective_and_aligned(&m, N_VOCAB, dv);
            assert!(m.is_legacy_contiguous_specials());
            assert_eq!(m.special_count, QDF2_SPECIAL_COUNT);
            for &sid in &required_specials {
                let col = m.tok_to_col[sid as usize];
                assert!(col >= (dv - QDF2_SPECIAL_COUNT) as i32, "special {sid} missing from dv={dv}");
                assert_eq!(m.col_map[col as usize], sid);
            }
            // Mid-vocab token at index (dv - 64) must NOT alias onto special column!
            assert_eq!(m.tok_to_col[dv - QDF2_SPECIAL_COUNT], -1);
        }
    }

    #[test]
    fn col_map_frequency_ranked_bijective_with_specials_and_dedup() {
        const N_VOCAB: usize = 248_320;
        const DV: usize = 32_768;
        // Rank file intentionally omits specials, contains duplicates, out-of-range IDs,
        // and high-ID frequent tokens (> 100_000).
        let mut ranked: Vec<u32> = vec![
            150_000, 150_000, // duplicate
            999_999,          // out of range
            248_068,          // special (must stay in special suffix without duplication!)
            120_005, 80_001, 42, 7,
        ];
        for id in 50_000u32..60_000u32 {
            ranked.push(id);
        }
        let m = build_draft_col_map(N_VOCAB, DV, true, Some(&ranked), None, &[]).unwrap();
        assert_bijective_and_aligned(&m, N_VOCAB, DV);
        assert!(!m.is_legacy_contiguous_specials());
        // Top ranked non-special tokens land at the front of col_map
        assert_eq!(m.col_map[0], 150_000);
        assert_eq!(m.col_map[1], 120_005);
        assert_eq!(m.col_map[2], 80_001);
        assert_eq!(m.col_map[3], 42);
        assert_eq!(m.col_map[4], 7);
        // Backfill fills remaining body slots with lowest unused IDs (0, 1, 2, ...)
        assert!(m.tok_to_col[0] >= 0);
        // All 64 Qwen4 specials are still present and aligned
        for s in QDF2_SPECIAL_START..(QDF2_SPECIAL_START + QDF2_SPECIAL_COUNT) {
            let c = m.tok_to_col[s];
            assert!(c >= (DV - QDF2_SPECIAL_COUNT) as i32);
            assert_eq!(m.col_map[c as usize], s as i32);
        }
    }

    #[test]
    fn col_map_ascii_code_priority_promotes_ascii_over_non_ascii() {
        const N_VOCAB: usize = 248_320;
        const DV: usize = 65_536;
        // Build synthetic vocab pieces:
        // - 0..32_768: core low-ID BPE prefix (mix of ASCII & non-ASCII)
        // - 32_768..120_000: even IDs are CJK/UTF-8 bytes, odd IDs are ASCII code/punct tokens
        // - 120_000..248_320: non-ASCII
        let mut pieces: Vec<Vec<u8>> = Vec::with_capacity(N_VOCAB);
        for id in 0..N_VOCAB {
            if id < 32_768 {
                pieces.push(if id % 3 == 0 {
                    b"fn ".to_vec()
                } else {
                    vec![0xE4, 0xB8, 0xAD] // UTF-8 CJK
                });
            } else if id < 120_000 {
                if id % 2 == 1 {
                    pieces.push(b"pub fn\n\t{};".to_vec());
                } else {
                    pieces.push(vec![0xE6, 0x97, 0xA5]); // non-ASCII
                }
            } else {
                pieces.push(vec![0xF0, 0x9F, 0x9A, 0x80]); // emoji
            }
        }
        let m = build_draft_col_map(N_VOCAB, DV, true, None, Some(&pieces), &[]).unwrap();
        assert_bijective_and_aligned(&m, N_VOCAB, DV);
        // Core low-ID BPE prefix 0..32_736 (base_slots / 2) is 100% preserved
        for id in 0..32_736 {
            assert_eq!(m.tok_to_col[id], id as i32);
        }
        // High-ID ASCII code token 95_001 (odd, well past naive 65K cutoff!) is promoted into 64K!
        assert!(m.tok_to_col[95_001] >= 0, "ASCII code token 95_001 should be promoted");
        // High-ID non-ASCII token 95_000 (even) is excluded in favor of ASCII code tokens!
        assert_eq!(m.tok_to_col[95_000], -1, "non-ASCII token 95_000 should be excluded");
        // All Qwen4 special tokens remain present!
        assert!(m.tok_to_col[248_046] >= 0);
        assert!(m.tok_to_col[248_068] >= 0);
        assert!(m.tok_to_col[248_069] >= 0);
        assert!(m.tok_to_col[248_070] >= 0);
    }

    #[test]
    fn nvfp4_dflash2_footprint_matches_budget() {
        // 5-layer weights (wq/wk/wv/wo/gate/up/down) + fc:
        let layer_elems = (2048 * 2048) // wq
            + (256 * 2048)              // wk
            + (256 * 2048)              // wv
            + (2048 * 2048)             // wo
            + (6144 * 2048)             // gate
            + (6144 * 2048)             // up
            + (2048 * 6144);            // down
        let fc_elems = 2048 * 10_240;
        let total_elems = 5 * layer_elems + fc_elems;
        let q8_mib = (total_elems / 32 * 34) as f64 / (1024.0 * 1024.0);
        let nvfp4_mib = (total_elems / 64 * 36) as f64 / (1024.0 * 1024.0);
        assert!((q8_mib - 262.0).abs() < 2.0, "q8_mib={q8_mib}");
        assert!((nvfp4_mib - 139.0).abs() < 2.0, "nvfp4_mib={nvfp4_mib}");

        // 64K NVFP4 draft head: 65536 * 2048 / 64 * 36 = 72.0 MiB!
        let head_64k_nvfp4_mib = (65_536usize * (2048 / 64) * 36) as f64 / (1024.0 * 1024.0);
        assert!((head_64k_nvfp4_mib - 72.0).abs() < 0.01, "head_64k_nvfp4_mib={head_64k_nvfp4_mib}");
    }
}
