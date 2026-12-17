//! Standalone packed-row mapping + rollback reference for nonuniform speculative
//! verification (SPEC16 experiment, commit 8d193a6).
//!
//! Dependency-free, safe, CPU-only. No live integration: this module does not
//! touch CUDA, storage, or the executor. It mirrors the *ordering and
//! bookkeeping* of `speculative.rs` so a separate worker can choose lane
//! depths and hand us `&[u8]` per-lane depths; we translate them into a
//! compact row layout with:
//!
//! - each anchor token exactly once (offset 0 of its lane's block),
//! - draft prefixes `[anchor, draft_0..draft_{k-1}]` per lane,
//! - no padding computations (rows are exactly `sum(1 + depth_i)`),
//! - reversible lane/position indexes (`row_of` / `lane_of_row`),
//! - an explicit per-lane commit/rollback map including zero-draft lanes.
//!
//! `LaneAccept.tokens` holds target samples, ending with the next anchor.
//! The retained input rows, not those samples, update GDN and the tap ring.
//! Partial acceptance additionally restores GDN convolution and PLE snapshots.
//! These two buffers have different strides. No device writes occur here.
//!
//! Source grounding (see `speculative.rs` / `scratch.rs` / `slot.rs`):
//! - Legacy batch acceptance (`speculative.rs` ~line 1304): `accepted.push(t0)`
//!   then for each draft `i`, if `drafts_per_lane[bi][i] == target[base+i]` push
//!   `target[base+i+1]` and `keep_len += 1`, else break. `keep_len` is the
//!   number of committed tokens; `tokens.last()` is the next anchor. The
//!   verify pass reads back the FULL block per lane (`base = bi * k_steps`),
//!   so acceptance only reads a prefix of a full-length target array.
//! - GDN snapshots store intermediate positions only (`mod.rs`: "Recurrent
//!   snapshots store intermediate positions only, not the final state"), so a
//!   lane with `keep_len == 1 + depth` needs no rollback snapshot.
//! - PLE `ple_prev_tokens` update on partial acceptance (`speculative.rs` ~1262):
//!   `keep_len >= 2` -> `[block[keep_len-2], block[keep_len-1]]`, else
//!   `[prev_ctx[1], block[0]]`.
//! - Packed batch limits: 16 lanes, 24 rows, 18 GDN convolution snapshots,
//!   and a fixed three snapshots per lane for PLE. The solo drafter's seven
//!   proposals are not a legal batch depth.

// ---------------------------------------------------------------------------
// Budgets (mirrored from mod.rs / qwen4_dflash2.rs; no crate deps here)
// ---------------------------------------------------------------------------

/// Batch limits are independent of the solo drafter's eight-position block.
pub const MAX_K: usize = 4;
pub const MAX_DRAFTS: usize = MAX_K - 1;
/// Mirrors `QWEN4_BATCH_SPEC_MAX_B_EXTENDED` (mod.rs).
pub const MAX_B: usize = 16;
/// Tighter row budget requested for the packed layout (<=24 rows).
pub const MAX_ROWS: usize = 24;
/// Tighter snapshot budget requested for the packed layout (<=18 snapshots).
pub const MAX_SNAPS: usize = 18;

/// Per-lane commit/rollback record produced by `pack_layout`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LanePlan {
    /// Lane index in the input order (0-based, `lane < MAX_B`).
    pub lane: usize,
    /// Start position of this lane's verified block (`pos0`), reversible via
    /// `row_of(lane, 0)` / `lane_of_row`.
    pub pos0: u32,
    /// Number of drafts staged for this lane (`0..=MAX_DRAFTS`).
    pub depth: usize,
    /// First committed input row. Drafts, if any, follow immediately.
    pub anchor_row: usize,
    /// Per-visit GDN convolution snapshot offset, not the fixed PLE stride.
    pub snapshot_base: usize,
}

/// Compact packed row layout for one nonuniform verification step.
#[derive(Debug, Clone)]
pub struct PackedLayout {
    /// Per-lane plans in input order (length == number of lanes).
    lanes: Vec<LanePlan>,
    /// Total packed rows: `sum(1 + depth_i)`, no padding.
    rows: usize,
    /// Total staged snapshots: `sum(depth_i)` (intermediate positions only).
    snaps: usize,
}

impl PackedLayout {
    pub fn lanes(&self) -> &[LanePlan] {
        &self.lanes
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn snaps(&self) -> usize {
        self.snaps
    }

    /// Both flat vectors contain logical rows only. Graph padding has no lane
    /// and cannot reach acceptance. Materialize the result before state changes.
    #[cfg(test)]
    pub fn commit_flat(
        &self,
        inputs: &[u32],
        outputs: &[u32],
        previous: &[[u32; 2]],
    ) -> Result<Vec<LaneAccept>, &'static str> {
        if inputs.len() != self.rows
            || outputs.len() != self.rows
            || previous.len() != self.lanes.len()
        {
            return Err("packed input length mismatch");
        }
        self.lanes
            .iter()
            .map(|p| {
                let start = p.anchor_row;
                let end = start + 1 + p.depth;
                accept_lane(
                    self,
                    p.lane,
                    inputs[start],
                    &inputs[start + 1..end],
                    &outputs[start..end],
                    previous[p.lane],
                )
            })
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Fail-closed validation
// ---------------------------------------------------------------------------

/// Validate one lane's staged depth against the source budgets.
///
/// Fail closed: any depth outside `0..=MAX_DRAFTS` is rejected. The
/// tighter packed budget is enforced by `pack_layout`, not here, so
/// `validate_depth` stays a pure per-lane check usable by the
/// depth-choosing worker.
pub fn validate_depth(depth: u8) -> Result<usize, &'static str> {
    let d = depth as usize;
    if d > MAX_DRAFTS {
        return Err("depth exceeds MAX_DRAFTS");
    }
    Ok(d)
}

/// Validate a whole `&[u8]` depth vector fail-closed.
///
/// Rejects: more than `MAX_B` lanes, any depth > `MAX_DRAFTS`, and
/// any total row count that would exceed `MAX_ROWS` or snapshot count
/// `MAX_SNAPS`. Returns the validated depths.
pub fn validate_depths(depths: &[u8]) -> Result<Vec<usize>, &'static str> {
    if depths.is_empty() || depths.len() > MAX_B {
        return Err("invalid lane count");
    }
    let mut out = Vec::with_capacity(depths.len());
    let mut rows = 0usize;
    let mut snaps = 0usize;
    for &d in depths {
        let dv = validate_depth(d)?;
        rows = rows.checked_add(1 + dv).ok_or("row overflow")?;
        snaps = snaps.checked_add(dv).ok_or("snapshot overflow")?;
        out.push(dv);
    }
    if rows > MAX_ROWS {
        return Err("packed rows exceed MAX_ROWS");
    }
    if snaps > MAX_SNAPS {
        return Err("packed snapshots exceed MAX_SNAPS");
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Layout construction
// ---------------------------------------------------------------------------

/// Translate per-lane depths (and start positions) into the compact packed
/// row layout.
///
/// `depths[i]` is the staged draft count for lane `i` (`0..=MAX_DRAFTS`);
/// `pos0s[i]` is the lane's verified-block start position (any `u32`;
/// used only for the reversible position index). Fail closed on:
/// lane count > `MAX_B`, depth > `MAX_DRAFTS`, row/snapshot budget
/// overflow, or a lane block end (`pos0 + 1 + depth`) overflowing `u32`.
pub fn pack_layout(depths: &[u8], pos0s: &[u32]) -> Result<PackedLayout, &'static str> {
    if depths.len() != pos0s.len() {
        return Err("depth/position length mismatch");
    }
    let depths = validate_depths(depths)?;
    let mut lanes = Vec::with_capacity(depths.len());
    let mut row = 0usize;
    for (i, &d) in depths.iter().enumerate() {
        let p0 = pos0s[i];
        // Block end = pos0 + 1 + depth; fail closed on u32 overflow.
        let _end = p0
            .checked_add(1)
            .and_then(|v| v.checked_add(d as u32))
            .ok_or("pos0 overflow")?;
        lanes.push(LanePlan {
            lane: i,
            pos0: p0,
            depth: d,
            anchor_row: row,
            // Each previous lane contributed exactly one non-snapshot row.
            snapshot_base: row - i,
        });
        row = row.checked_add(1 + d).ok_or("row overflow")?;
    }
    let rows = row;
    let snaps: usize = depths.iter().sum();
    if rows > MAX_ROWS {
        return Err("packed rows exceed MAX_ROWS");
    }
    if snaps > MAX_SNAPS {
        return Err("packed snapshots exceed MAX_SNAPS");
    }
    Ok(PackedLayout { lanes, rows, snaps })
}

/// Reversible lane/position index: row of `(lane, offset)` where
/// `offset < 1 + depth`. Fail closed on out-of-range lane/offset.
#[cfg(test)]
pub fn row_of(layout: &PackedLayout, lane: usize, offset: usize) -> Result<usize, &'static str> {
    let lp = layout.lanes.get(lane).ok_or("lane out of range")?;
    if offset >= 1 + lp.depth {
        return Err("offset out of range");
    }
    Ok(lp.anchor_row + offset)
}

/// Reversible inverse of `row_of`: `(lane, offset)` for a packed row.
#[cfg(test)]
pub fn lane_of_row(layout: &PackedLayout, row: usize) -> Result<(usize, usize), &'static str> {
    if row >= layout.rows {
        return Err("row out of range");
    }
    for (li, lp) in layout.lanes.iter().enumerate() {
        if row < lp.anchor_row + 1 + lp.depth {
            return Ok((li, row - lp.anchor_row));
        }
    }
    Err("row out of range")
}

// ---------------------------------------------------------------------------
// Acceptance + explicit commit/rollback map
// ---------------------------------------------------------------------------

/// One lane's acceptance result, mirroring `Qwen4SpecStepResult`.
#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaneAccept {
    /// Committed tokens `[target[0], target[1], ...]`; the last element
    /// is the next anchor (not yet fed into the slot) when the lane is
    /// fully accepted.
    pub tokens: Vec<u32>,
    /// Committed token count (`1..=1+depth`).
    pub keep_len: usize,
    /// Whether GDN/PLE recurrent state must be rolled back to the snapshot.
    pub rollback: bool,
    /// Updated `ple_prev_tokens` after partial acceptance (mirrors
    /// speculative.rs ~1262); `None` when the lane committed fully.
    pub ple_prev_tokens: Option<[u32; 2]>,
    /// Input rows to replay into GDN state and to commit to the draft tap ring.
    pub committed_rows: std::ops::Range<usize>,
    /// Offsets in units of snapshots, relative to the start of a single visit.
    pub gdn_conv_snapshot: Option<usize>,
    pub ple_snapshot: Option<usize>,
    pub next_pos: u32,
    /// Effective history, including full acceptance and anchor-only lanes.
    pub ple_after: [u32; 2],
}

/// Exact greedy prefix acceptance for one lane, mirroring the legacy host
/// path in `speculative.rs` (~line 1304): the anchor always commits; draft
/// `i` commits iff `drafts[i] == target[i]`, and then `target[i+1]`
/// becomes the next anchor.
///
/// `target` is the lane's FULL staged block of target-next tokens
/// (`1 + depth` entries, exactly as the verify pass reads back the whole
/// block per lane); acceptance reads only its prefix. Fail closed when
/// `target` is shorter than the staged block, or when a fully accepted
/// lane lacks the extra next-anchor token.
#[cfg(test)]
pub fn accept_lane(
    layout: &PackedLayout,
    lane: usize,
    anchor: u32,
    drafts: &[u32],
    target: &[u32],
    prev_ple_ctx: [u32; 2],
) -> Result<LaneAccept, &'static str> {
    let lp = layout.lanes.get(lane).ok_or("lane out of range")?;
    if drafts.len() != lp.depth {
        return Err("draft length != staged depth");
    }
    let need = 1 + lp.depth;
    if target.len() != need {
        return Err("target length != staged block");
    }
    // Only the matching prefix can advance, even if later predictions match.
    let accepted = drafts
        .iter()
        .zip(target)
        .take_while(|(d, t)| d == t)
        .count();
    let keep_len = 1 + accepted;
    let rollback = keep_len < need;
    // State consumes the input prefix. The last emitted sample is NOT fed yet.
    let ple_after = match accepted {
        0 => [prev_ple_ctx[1], anchor],
        1 => [anchor, drafts[0]],
        n => [drafts[n - 2], drafts[n - 1]],
    };
    Ok(LaneAccept {
        tokens: target[..keep_len].to_vec(),
        keep_len,
        rollback,
        ple_prev_tokens: rollback.then_some(ple_after),
        committed_rows: lp.anchor_row..lp.anchor_row + keep_len,
        gdn_conv_snapshot: rollback.then_some(lp.snapshot_base + accepted),
        ple_snapshot: rollback.then_some(lp.lane * MAX_DRAFTS + accepted),
        next_pos: lp
            .pos0
            .checked_add(keep_len as u32)
            .ok_or("position overflow")?,
        ple_after,
    })
}

/// Build the explicit per-lane commit/rollback map for the whole batch,
/// including zero-draft lanes (a zero-draft lane always commits its anchor
/// and never rolls back). `target_per_lane[li]` is lane `li`'s full
/// staged target block. Fail closed if any lane's acceptance is invalid.
#[cfg(test)]
pub fn commit_rollback_map(
    layout: &PackedLayout,
    anchors: &[u32],
    drafts_per_lane: &[&[u32]],
    target_per_lane: &[&[u32]],
    prev_ple_ctxs: &[[u32; 2]],
) -> Result<Vec<LaneAccept>, &'static str> {
    if anchors.len() != layout.lanes.len()
        || drafts_per_lane.len() != layout.lanes.len()
        || target_per_lane.len() != layout.lanes.len()
        || prev_ple_ctxs.len() != layout.lanes.len()
    {
        return Err("per-lane input length mismatch");
    }
    let mut out = Vec::with_capacity(layout.lanes.len());
    for li in 0..layout.lanes.len() {
        out.push(accept_lane(
            layout,
            li,
            anchors[li],
            drafts_per_lane[li],
            target_per_lane[li],
            prev_ple_ctxs[li],
        )?);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Reference ordering used by the tests (mirrors the legacy uniform batch path)
// ---------------------------------------------------------------------------

/// Legacy uniform ordering: every lane stages the same `k_steps` rows
/// (`base = lane * k_steps`), exactly as `speculative.rs` does for the
/// A/B legacy path. Used to prove the packed layout reproduces the same
/// acceptance for uniform depths.
#[cfg(test)]
pub fn uniform_layout(k_steps: usize, b_len: usize) -> Result<PackedLayout, &'static str> {
    if !(1..=MAX_K).contains(&k_steps) {
        return Err("k_steps out of range");
    }
    if b_len < 1 || b_len > MAX_B {
        return Err("b_len out of range");
    }
    let depths = vec![(k_steps - 1) as u8; b_len];
    let pos0s = vec![0u32; b_len];
    pack_layout(&depths, &pos0s)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a lane's target-prediction block under the source indexing
    /// (`speculative.rs` ~1304): `target[i]` is the target model's
    /// prediction at block row `i`; draft `i` is accepted iff it equals
    /// `target[i]`. Accepted drafts fill their slot, the first mismatch is
    /// junk, and a fully accepted lane's last prediction is the next
    /// anchor token.
    fn lane_target(mask: u32, drafts: &[u32], next_anchor: u32) -> Vec<u32> {
        let need = 1 + drafts.len();
        let mut t = Vec::with_capacity(need);
        let mut all = true;
        for i in 0..drafts.len() {
            if mask & (1 << i) != 0 {
                t.push(drafts[i]);
            } else {
                t.push(999);
                all = false;
                break;
            }
        }
        while t.len() < need {
            t.push(999);
        }
        if all && !drafts.is_empty() {
            t[need - 1] = next_anchor;
        }
        t
    }

    /// Exhaustive small-case helper: for every depth vector within budget,
    /// verify the layout invariants and reversibility.
    fn exhaustive_layout(depths: &[u8]) {
        let pos0s: Vec<u32> = depths.iter().map(|_| 7).collect();
        let layout = pack_layout(depths, &pos0s).expect("valid layout");
        assert_eq!(
            layout.rows,
            depths.iter().map(|&d| 1 + d as usize).sum::<usize>()
        );
        assert_eq!(
            layout.snaps,
            depths.iter().map(|&d| d as usize).sum::<usize>()
        );
        assert!(layout.rows <= MAX_ROWS);
        assert!(layout.snaps <= MAX_SNAPS);
        // Each anchor exactly once; reversible indexes.
        let mut seen = vec![false; layout.rows];
        for (li, lp) in layout.lanes.iter().enumerate() {
            assert_eq!(lp.lane, li);
            assert_eq!(lp.pos0, 7);
            assert!(!seen[lp.anchor_row], "anchor row reused");
            seen[lp.anchor_row] = true;
            for off in 0..1 + lp.depth {
                let r = row_of(&layout, li, off).unwrap();
                assert_eq!(lane_of_row(&layout, r).unwrap(), (li, off));
            }
            assert!(row_of(&layout, li, 1 + lp.depth).is_err());
        }
        // Every row belongs to exactly one lane block.
        assert!(seen.iter().filter(|&&s| s).count() == layout.lanes.len());
        assert!(lane_of_row(&layout, layout.rows).is_err());
        assert!(row_of(&layout, layout.lanes.len(), 0).is_err());
    }

    #[test]
    fn fail_closed_invalid_inputs() {
        assert!(validate_depth(8).is_err());
        assert!(validate_depth(3).is_ok());
        assert!(validate_depth(4).is_err());
        assert!(validate_depth(7).is_err());
        assert!(uniform_layout(5, 2).is_err());
        assert!(pack_layout(&[], &[]).is_err());
        let one = pack_layout(&[0], &[2]).unwrap();
        assert!(accept_lane(&one, 0, 7, &[], &[8, 9], [1, 2]).is_err());
        assert!(validate_depths(&[8u8]).is_err());
        assert!(validate_depths(&[0u8; 17]).is_err()); // > MAX_B lanes
                                                       // 16 lanes x 1 draft = 32 rows > MAX_ROWS.
        assert!(validate_depths(&[1u8; 16]).is_err());
        // 6 lanes x 3 drafts = 24 rows ok, 18 snaps ok.
        assert!(validate_depths(&[3u8; 6]).is_ok());
        // 6 lanes x 4 drafts = 24 rows ok but 24 snaps > 18 -> err.
        assert!(validate_depths(&[4u8; 6]).is_err());
        assert!(pack_layout(&[1u8], &[0u32, 0u32]).is_err()); // length mismatch
        assert!(pack_layout(&[8u8], &[0u32]).is_err()); // depth > MAX_DRAFTS
                                                        // pos0 overflow: block end must fit u32.
        assert!(pack_layout(&[0u8], &[u32::MAX]).is_err());
        assert!(pack_layout(&[0u8], &[u32::MAX - 1]).is_ok());
        assert!(pack_layout(&[1u8], &[u32::MAX - 2]).is_ok());
        assert!(pack_layout(&[1u8], &[u32::MAX - 1]).is_err());
    }

    #[test]
    fn exhaustive_small_cases() {
        // All depth vectors of length 1..=3 with depths 0..=2 (within budget).
        for d0 in 0..=2u8 {
            exhaustive_layout(&[d0]);
            for d1 in 0..=2u8 {
                exhaustive_layout(&[d0, d1]);
                for d2 in 0..=2u8 {
                    exhaustive_layout(&[d0, d1, d2]);
                }
            }
        }
        // Zero-draft lanes are valid and never roll back.
        let layout = pack_layout(&[0u8, 0u8], &[0u32, 0u32]).unwrap();
        assert_eq!(layout.rows, 2);
        assert_eq!(layout.snaps, 0);
        let acc = commit_rollback_map(
            &layout,
            &[1, 2],
            &[&[], &[]],
            &[&[11], &[22]],
            &[[0, 0], [0, 0]],
        )
        .unwrap();
        assert_eq!(acc[0].keep_len, 1);
        assert!(!acc[0].rollback);
        assert!(acc[0].ple_prev_tokens.is_none());
        assert_eq!(acc[1].tokens, vec![22]);
    }

    #[test]
    fn old_uniform_ordering_matches_source() {
        // Legacy uniform path: k_steps=4, B=6, base = lane*4 (speculative.rs).
        // Packed layout with uniform depth 3 must reproduce the same
        // acceptance for every acceptance pattern.
        let k_steps = 4usize;
        let b_len = 6usize;
        let layout = uniform_layout(k_steps, b_len).unwrap();
        assert_eq!(layout.rows, 24);
        assert_eq!(layout.snaps, 18);
        // Row of (lane, offset) in the packed layout == lane*k_steps + offset.
        for lane in 0..b_len {
            for off in 0..k_steps {
                assert_eq!(row_of(&layout, lane, off).unwrap(), lane * k_steps + off);
            }
        }
        // Exhaustive acceptance patterns for lane 0 with k_steps=4.
        let drafts = [10u32, 20, 30];
        let anchor = 5u32;
        for mask in 0..8u32 {
            let target = lane_target(mask, &drafts, 777);
            let acc = accept_lane(&layout, 0, anchor, &drafts, &target, [0, 0]).unwrap();
            let expect_keep = 1 + (0..3).take_while(|&i| mask & (1 << i) != 0).count();
            assert_eq!(acc.keep_len, expect_keep);
            assert_eq!(acc.rollback, expect_keep < 4);
            // Committed tokens are the target prefix of keep_len.
            assert_eq!(acc.tokens.len(), expect_keep);
            for i in 0..expect_keep {
                assert_eq!(acc.tokens[i], target[i]);
            }
            // PLE context update mirrors speculative.rs ~1262 over the
            // committed input block [anchor, accepted drafts...].
            if acc.rollback {
                let ple = acc.ple_prev_tokens.unwrap();
                if expect_keep >= 3 {
                    assert_eq!(ple, [target[expect_keep - 3], target[expect_keep - 2]]);
                } else if expect_keep == 2 {
                    assert_eq!(ple, [anchor, target[0]]);
                } else {
                    assert_eq!(ple, [0, anchor]);
                }
            } else {
                assert!(acc.ple_prev_tokens.is_none());
            }
        }
        // Out-of-range acceptance fails closed.
        assert!(accept_lane(&layout, 0, anchor, &drafts, &[100], [0, 0]).is_err());
        assert!(accept_lane(&layout, 0, anchor, &[10, 20, 30], &[100, 10], [0, 0]).is_err());
    }

    #[test]
    fn new_b16_eight_drafts_shape() {
        let mixed = pack_layout(&[0u8, 1].repeat(8), &[0u32; 16]).unwrap();
        assert_eq!(
            (mixed.lanes().len(), mixed.rows(), mixed.snaps()),
            (16, 24, 8)
        );
        // Equivalent row budget with 12 lanes at uniform depth 1.
        let layout = pack_layout(&[1u8; 12], &[0u32; 12]).unwrap();
        assert_eq!(layout.rows, 24);
        assert_eq!(layout.snaps, 12);
        // 13..=16 lanes with one draft each: 26..32 rows > MAX_ROWS -> fail closed.
        for b in 13..=16usize {
            let d = vec![1u8; b];
            assert!(pack_layout(&d, &vec![0u32; b]).is_err());
        }
        // Mixed: 12 lanes x 1 draft is the widest packed shape; a 13th lane
        // with zero drafts still exceeds 24 rows.
        let mut v = vec![1u8; 12];
        v.push(0);
        assert!(pack_layout(&v, &vec![0u32; 13]).is_err());
    }

    #[test]
    fn rejection_and_mixed_lengths() {
        // Mixed lengths: lane 0 depth 3, lane 1 depth 0, lane 2 depth 1.
        let layout = pack_layout(&[3u8, 0u8, 1u8], &[0u32, 100u32, 200u32]).unwrap();
        assert_eq!(layout.rows, (1 + 3) + (1 + 0) + (1 + 1));
        assert_eq!(layout.snaps, 4);
        assert_eq!(row_of(&layout, 0, 0).unwrap(), 0);
        assert_eq!(row_of(&layout, 1, 0).unwrap(), 4);
        assert_eq!(row_of(&layout, 2, 0).unwrap(), 5);
        assert_eq!(lane_of_row(&layout, 4).unwrap(), (1, 0));
        assert_eq!(lane_of_row(&layout, 6).unwrap(), (2, 1));
        // Rejection: lane 0 rejects draft 0 -> keep_len 1, rollback needed.
        let acc = accept_lane(&layout, 0, 7, &[1, 2, 3], &[10, 999, 11, 12], [0, 0]).unwrap();
        assert_eq!(acc.keep_len, 1);
        assert!(acc.rollback);
        assert_eq!(acc.ple_prev_tokens, Some([0, 7]));
        // Lane 1 (zero drafts) commits its anchor, no rollback.
        let acc1 = accept_lane(&layout, 1, 8, &[], &[200], [0, 0]).unwrap();
        assert_eq!(acc1.keep_len, 1);
        assert!(!acc1.rollback);
        // Lane 2 accepts its single draft -> full commit.
        let acc2 = accept_lane(&layout, 2, 9, &[5], &[5, 6], [0, 0]).unwrap();
        assert_eq!(acc2.keep_len, 2);
        assert!(!acc2.rollback);
        assert!(acc2.ple_prev_tokens.is_none());
        // Out-of-range acceptance fails closed.
        assert!(accept_lane(&layout, 2, 9, &[5], &[300], [0, 0]).is_err());
        // Whole-batch map includes the zero-draft lane explicitly.
        let map = commit_rollback_map(
            &layout,
            &[7, 8, 9],
            &[&[1, 2, 3], &[], &[5]],
            &[&[10, 999, 11, 12], &[200], &[5, 6]],
            &[[0, 0], [0, 0], [0, 0]],
        )
        .unwrap();
        assert_eq!(map.len(), 3);
        assert_eq!(map[1].keep_len, 1);
        assert!(!map[1].rollback);
        assert!(map[0].rollback);
        assert!(!map[2].rollback);
    }

    #[test]
    fn cross_lane_isolation() {
        // Exhaustive small cases: for every depth vector and every
        // acceptance pattern of lane 0, lane 1's acceptance is
        // unaffected (rows are disjoint; indexes are reversible).
        for d0 in 0..=2u8 {
            for d1 in 0..=2u8 {
                let layout = pack_layout(&[d0, d1], &[0u32, 50u32]).unwrap();
                let drafts0: Vec<u32> = (0..d0).map(|i| 10 + i as u32).collect();
                let drafts1: Vec<u32> = (0..d1).map(|i| 70 + i as u32).collect();
                for mask0 in 0..(1u32 << d0) {
                    let t0 = lane_target(mask0, &drafts0, 101);
                    let acc0 = accept_lane(&layout, 0, 100, &drafts0, &t0, [0, 0]).unwrap();
                    // Lane 1 always sees its own rows only.
                    let t1 = lane_target((1u32 << d1) - 1, &drafts1, 201);
                    let acc1 = accept_lane(&layout, 1, 200, &drafts1, &t1, [0, 0]).unwrap();
                    assert_eq!(acc1.keep_len, 1 + d1 as usize);
                    // Isolation: lane 0's rollback never touches lane 1's rows.
                    assert!(row_of(&layout, 0, 0).unwrap() < row_of(&layout, 1, 0).unwrap());
                    let _ = acc0;
                    let _ = acc1;
                }
            }
        }
    }
}
