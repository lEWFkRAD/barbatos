//! Packed nonuniform speculative verification (opt-in via BARBATOS_QWEN4_PACKED_VERIFY=1).
#![forbid(unsafe_code)]
#[cfg(test)]
pub mod calibration;
pub mod layout;
pub mod staging;
#[cfg(test)]
pub mod verify_budget;
#[cfg(test)]
use calibration::Table;
#[cfg(test)]
use layout::{PackedLayout, MAX_B};
#[cfg(test)]
use std::time::Duration;
#[cfg(test)]
use verify_budget::{Lane, Plan};

#[cfg(test)]
const _: () = assert!(layout::MAX_ROWS == verify_budget::ROWS);
#[cfg(test)]
const _: () = assert!(layout::MAX_DRAFTS == verify_budget::DEPTH);
#[cfg(test)]
const _: () = assert!(layout::MAX_SNAPS == verify_budget::SNAPSHOTS);

#[cfg(test)]
#[derive(Debug, PartialEq, Eq)]
pub enum Failure {
    UnsupportedBatch,
    Context,
    Plan(verify_budget::Error),
    Layout(&'static str),
}

/// Use only priced packed routes and ordinary decoding. A missing baseline holds.
/// The caller supplies per-lane positions and exclusive context ends; clamp draft
/// eligibility *before* solving so one short context cannot poison other lanes.
#[cfg(test)]
pub fn prepare(
    table: &Table,
    context: u8,
    now: Duration,
    lanes: &[Lane],
    pos: &[u32],
    ends: &[u32],
) -> Result<(Plan, PackedLayout), Failure> {
    let b = lanes.len();
    if !(2..=MAX_B).contains(&b) {
        return Err(Failure::UnsupportedBatch);
    }
    if pos.len() != b || ends.len() != b {
        return Err(Failure::Context);
    }
    let mut bounded = lanes.to_vec();
    for (i, lane) in bounded.iter_mut().enumerate() {
        if usize::from(lane.limit) > verify_budget::DEPTH {
            return Err(Failure::Plan(verify_budget::Error::LaneLimit));
        }
        let room = ends[i]
            .checked_sub(pos[i])
            .and_then(|n| n.checked_sub(1))
            .ok_or(Failure::Context)?;
        lane.limit = room.min(u32::from(lane.limit)) as u8;
    }
    let costs = table.planner_costs(b, context, now);
    let choice = verify_budget::plan(&bounded, &costs).map_err(Failure::Plan)?;
    let map = layout::pack_layout(&choice.drafts, pos).map_err(Failure::Layout)?;
    if map.rows() != choice.logical_rows || map.rows() > choice.billed.physical_rows {
        return Err(Failure::Layout("invalid price shape"));
    }
    Ok((choice, map))
}

/// Opt-in switch for packed nonuniform speculative verification on CUDA Linux builds.
/// Lazily latched once per process so hot-path gating is a single atomic load.
pub fn packed_verify_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        cfg!(target_os = "linux")
            && std::env::var("BARBATOS_QWEN4_PACKED_VERIFY").as_deref() == Ok("1")
    })
}

/// Pure lane-depth selector for one packed verification step (each selected lane
/// gets exactly one draft row; unselected lanes are anchor-only).
///
/// Priority 1: eligible lanes with a prompt-lookup hit, in ascending lane order.
/// Priority 2: remaining eligible lanes by descending EMA (NaN treated as 0.0,
/// ties broken by ascending lane index). The row budget is `MAX_ROWS - b_len`,
/// so `b_len + sum(depths) <= MAX_ROWS` and `sum(depths) <= MAX_SNAPS`.
pub fn select_packed_draft_lanes(
    b_len: usize,
    eligible: &[bool],
    lookup_hit: &[bool],
    ema: &[f32],
) -> Vec<u8> {
    let mut depths = vec![0u8; b_len];
    if b_len == 0 || b_len > layout::MAX_B || b_len >= layout::MAX_ROWS {
        return depths;
    }
    let budget = layout::MAX_ROWS.saturating_sub(b_len);
    let mut used = 0usize;
    // Priority 1: prompt-lookup hits among eligible lanes, ascending lane index.
    for i in 0..b_len {
        if used >= budget {
            break;
        }
        if eligible.get(i).copied().unwrap_or(false)
            && lookup_hit.get(i).copied().unwrap_or(false)
        {
            depths[i] = 1;
            used += 1;
        }
    }
    if used >= budget {
        return depths;
    }
    let norm_ema = |i: usize| -> f32 {
        match ema.get(i).copied().unwrap_or(0.0) {
            v if v.is_nan() => 0.0,
            v => v,
        }
    };
    // Priority 2: remaining eligible lanes by descending EMA, tie-break lowest index.
    let mut candidates: Vec<usize> = (0..b_len)
        .filter(|&i| depths[i] == 0 && eligible.get(i).copied().unwrap_or(false))
        .collect();
    candidates.sort_by(|&a, &b| match norm_ema(b).partial_cmp(&norm_ema(a)) {
        Some(std::cmp::Ordering::Equal) | None => a.cmp(&b),
        Some(ord) => ord,
    });
    for i in candidates {
        if used >= budget {
            break;
        }
        depths[i] = 1;
        used += 1;
    }
    depths
}

#[cfg(test)]
mod tests {
    use super::*;
    use calibration::{Key, Route, Sample};
    use verify_budget::Shape;
    const NOW: Duration = Duration::from_secs(2);
    fn key(route: Route, rows: usize, g: usize) -> Key {
        Key {
            route,
            shape: Shape {
                lanes: 16,
                physical_rows: rows,
                neural_lanes: g,
                neural_depth: usize::from(g > 0),
            },
        }
    }
    // Synthetic wall durations only. No timings below come from an engine.
    fn feed(t: &mut Table, k: Key, ms: u64) {
        for i in 1..=6 {
            t.observe(
                k,
                Sample {
                    at: Duration::from_millis(100 * i),
                    elapsed: Duration::from_millis(ms),
                    context: 1,
                    warm: true,
                    profiled: false,
                    captured: false,
                },
            )
            .unwrap();
        }
    }
    fn lanes() -> Vec<Lane> {
        (0..16)
            .map(|i| Lane {
                conditional: [if i % 2 == 0 { 0.125 } else { 0.875 }, 0., 0.],
                limit: 1,
                lookup: false,
            })
            .collect()
    }
    #[test]
    fn calibrated_b16_to_packed_rollback_all_acceptance_masks() {
        let mut t = Table::new(1);
        feed(&mut t, Key::plain(16), 10);
        feed(&mut t, key(Route::Packed, 24, 8), 12);
        // Even an implausibly cheap 32-row price cannot stand in for a packed one.
        feed(&mut t, key(Route::Uniform, 32, 16), 1);
        let pos: Vec<_> = (0..16u32).map(|i| i * 101).collect();
        let (plan, map) = prepare(&t, 1, NOW, &lanes(), &pos, &[4096; 16]).unwrap();
        assert_eq!(plan.drafts, [0, 1].repeat(8));
        assert_eq!((plan.step_ns, map.rows(), map.snaps()), (12_000_000, 24, 8));
        let prev: Vec<_> = (0..16).map(|i| [i + 200, i + 300]).collect();
        let mut inputs = Vec::new();
        for i in 0..16u32 {
            inputs.push(500 + i);
            if i % 2 == 1 {
                inputs.push(700 + i);
            }
        }
        for mask in 0..256u32 {
            let mut preds = vec![0; 24];
            for i in 0..16 {
                let r = layout::row_of(&map, i, 0).unwrap();
                let hit = i % 2 == 1 && (mask >> (i / 2)) & 1 == 1;
                preds[r] = if hit { inputs[r + 1] } else { 1000 + i as u32 };
                if i % 2 == 1 {
                    preds[r + 1] = 1200 + i as u32;
                }
            }
            let a = map.commit_flat(&inputs, &preds, &prev).unwrap();
            assert_eq!(a.len(), 16);
            for (i, result) in a.iter().enumerate() {
                let start = i + i / 2;
                let hit = i % 2 == 1 && (mask >> (i / 2)) & 1 == 1;
                let rollback = i % 2 == 1 && !hit;
                let count = 1 + usize::from(hit);
                assert_eq!(result.tokens, preds[start..start + count]);
                assert_eq!(result.committed_rows, start..start + count);
                assert_eq!(result.next_pos, pos[i] + count as u32);
                assert_eq!(result.gdn_conv_snapshot, rollback.then_some(i / 2));
                assert_eq!(result.ple_snapshot, rollback.then_some(i * 3));
                assert_eq!(
                    result.ple_prev_tokens,
                    rollback.then_some([prev[i][1], inputs[start]])
                );
                assert_eq!(
                    result.ple_after,
                    if hit {
                        [inputs[start], inputs[start + 1]]
                    } else {
                        [prev[i][1], inputs[start]]
                    }
                );
            }
        }
    }
    #[test]
    fn no_inferred_costs_and_context_clamp() {
        let mut t = Table::new(1);
        let lanes = lanes();
        let pos = [1; 16];
        let mut ends = [4; 16];
        let choose = |t: &Table, c, ends: &[u32]| prepare(t, c, NOW, &lanes, &pos, ends);
        assert_eq!(
            choose(&t, 1, &ends).unwrap_err(),
            Failure::Plan(verify_budget::Error::MissingControl)
        );
        feed(&mut t, Key::plain(16), 10);
        feed(&mut t, key(Route::Uniform, 32, 16), 1);
        assert_eq!(choose(&t, 1, &ends).unwrap().0.drafts, [0; 16]);
        feed(&mut t, key(Route::Packed, 24, 8), 12);
        assert!(choose(&t, 2, &ends).is_err());
        ends[1] = 2;
        let (choice, map) = choose(&t, 1, &ends).unwrap();
        assert_eq!(choice.drafts[1], 0);
        assert_eq!(map.rows(), 24);
        ends[1] = 1;
        assert_eq!(choose(&t, 1, &ends).unwrap_err(), Failure::Context);
        for b in [0, 1, 17, 24, 25, 32] {
            assert_eq!(
                prepare(&t, 1, NOW, &vec![lanes[0]; b], &vec![0; b], &vec![4; b]).unwrap_err(),
                Failure::UnsupportedBatch
            );
        }
    }
    #[test]
    fn all_eight_of_sixteen_layouts_are_disjoint() {
        let mut checked = 0;
        for bits in 0..=u16::MAX {
            if bits.count_ones() != 8 {
                continue;
            }
            let depths: Vec<_> = (0..16).map(|i| ((bits >> i) & 1) as u8).collect();
            let layout = layout::pack_layout(&depths, &[11; 16]).unwrap();
            assert_eq!((layout.rows(), layout.snaps()), (24, 8));
            // All proposals rejected. Every active lane must restore its own snapshot.
            let result = layout
                .commit_flat(&[10; 24], &[20; 24], &[[2, 3]; 16])
                .unwrap();
            let (mut next, mut snap) = (0, 0);
            for (lane, &depth) in depths.iter().enumerate() {
                let r = &result[lane];
                assert_eq!(r.committed_rows, next..next + 1);
                assert_eq!(r.gdn_conv_snapshot, (depth == 1).then_some(snap));
                assert_eq!(r.ple_snapshot, (depth == 1).then_some(lane * 3));
                assert_eq!(r.next_pos, 12);
                assert_eq!(r.ple_after, [3, 10]);
                for off in 0..=depth as usize {
                    assert_eq!(layout::row_of(&layout, lane, off).unwrap(), next);
                    assert_eq!(layout::lane_of_row(&layout, next).unwrap(), (lane, off));
                    next += 1;
                }
                snap += depth as usize;
            }
            assert_eq!((next, snap), (24, 8));
            checked += 1;
        }
        assert_eq!(checked, 12870);
        println!("B16 one-draft placements checked: {checked}");
    }

    #[test]
    fn multi_depth_rollback_uses_packed_gdn_and_strided_ple() {
        let map = layout::pack_layout(&[0, 2, 0, 3], &[0, 17, 64, 80]).unwrap();
        let a = map
            .commit_flat(
                &[1, 2, 3, 4, 5, 6, 7, 8, 9],
                &[12, 3, 13, 14, 15, 7, 8, 16, 17],
                &[[0, 0]; 4],
            )
            .unwrap();
        assert_eq!(a[1].committed_rows, 1..3);
        assert_eq!(a[1].tokens, [3, 13]);
        assert_eq!(a[1].ple_after, [2, 3]);
        assert_eq!(
            (a[1].gdn_conv_snapshot, a[1].ple_snapshot),
            (Some(1), Some(4))
        );
        assert_eq!(a[3].committed_rows, 5..8);
        assert_eq!(a[3].tokens, [7, 8, 16]);
        assert_eq!(a[3].ple_after, [7, 8]);
        assert_eq!(
            (a[3].gdn_conv_snapshot, a[3].ple_snapshot),
            (Some(4), Some(11))
        );
    }
    #[test]
    fn padding_cannot_commit_or_become_a_request() {
        let mut t = Table::new(1);
        feed(&mut t, Key::plain(16), 40);
        feed(&mut t, key(Route::Packed, 24, 1), 41);
        let (choice, map) = prepare(&t, 1, NOW, &lanes(), &[10; 16], &[99; 16]).unwrap();
        assert_eq!((choice.billed.physical_rows, map.rows()), (24, 17));
        assert!(map.commit_flat(&[3; 24], &[4; 24], &[[0; 2]; 16]).is_err());
        assert!(map.commit_flat(&[3; 17], &[4; 16], &[[0; 2]; 16]).is_err());
        assert!(map.commit_flat(&[3; 17], &[4; 17], &[[0; 2]; 15]).is_err());
        assert_eq!(
            map.commit_flat(&[3; 17], &[4; 17], &[[0; 2]; 16])
                .unwrap()
                .len(),
            16
        );
    }

    #[test]
    fn packed_verify_enabled_matches_process_env() {
        let expect = cfg!(target_os = "linux")
            && std::env::var("BARBATOS_QWEN4_PACKED_VERIFY").as_deref() == Ok("1");
        assert_eq!(packed_verify_enabled(), expect);
        // OnceLock latches the same value on repeat calls.
        assert_eq!(packed_verify_enabled(), expect);
    }

    #[test]
    fn select_packed_lookup_priority_beats_higher_ema() {
        // B=16, budget=8. 2 lookup lanes with low EMA + high-EMA GPU-eligible
        // lanes: both lookups must be selected and only the top 6 EMA lanes fill
        // the remaining budget.
        let b_len = 16;
        let eligible = vec![true; b_len];
        let mut lookup_hit = vec![false; b_len];
        let mut ema = vec![0.0f32; b_len];
        lookup_hit[0] = true;
        ema[0] = 0.10;
        lookup_hit[1] = true;
        ema[1] = 0.05;
        for lane in 2..=9 {
            ema[lane] = 0.90 - 0.03 * (lane - 2) as f32;
        }
        for lane in 10..=15 {
            ema[lane] = 0.20 - 0.01 * (lane - 10) as f32;
        }
        let depths = select_packed_draft_lanes(b_len, &eligible, &lookup_hit, &ema);
        assert_eq!(depths[0], 1);
        assert_eq!(depths[1], 1);
        for lane in 2..=7 {
            assert_eq!(depths[lane], 1, "lane {lane} should be selected");
        }
        for lane in 8..16 {
            assert_eq!(depths[lane], 0, "lane {lane} should not be selected");
        }
        assert_eq!(depths.iter().map(|&d| d as usize).sum::<usize>(), 8);
        assert_eq!(b_len + depths.iter().map(|&d| d as usize).sum::<usize>(), 24);
    }

    #[test]
    fn select_packed_b16_picks_exact_top_eight_ema() {
        let b_len = 16;
        let eligible = vec![true; b_len];
        let lookup_hit = vec![false; b_len];
        // Distinct EMA; lane 15 highest, lane 0 lowest: top 8 = lanes 8..16.
        let ema: Vec<f32> = (0..b_len).map(|i| i as f32 / 10.0).collect();
        let depths = select_packed_draft_lanes(b_len, &eligible, &lookup_hit, &ema);
        for lane in 0..8 {
            assert_eq!(depths[lane], 0);
        }
        for lane in 8..16 {
            assert_eq!(depths[lane], 1);
        }
        assert_eq!(depths.iter().map(|&d| d as usize).sum::<usize>(), 8);
        assert_eq!(24, b_len + depths.iter().map(|&d| d as usize).sum::<usize>());
    }

    #[test]
    fn select_packed_deterministic_tie_break_lowest_index() {
        let b_len = 16;
        let eligible = vec![true; b_len];
        let lookup_hit = vec![false; b_len];
        let ema = vec![0.5f32; b_len];
        let depths = select_packed_draft_lanes(b_len, &eligible, &lookup_hit, &ema);
        for lane in 0..8 {
            assert_eq!(depths[lane], 1);
        }
        for lane in 8..16 {
            assert_eq!(depths[lane], 0);
        }
        assert_eq!(
            depths,
            select_packed_draft_lanes(b_len, &eligible, &lookup_hit, &ema)
        );
    }

    #[test]
    fn select_packed_ineligible_lane_is_isolated() {
        let b_len = 16;
        let mut eligible = vec![true; b_len];
        eligible[3] = false; // short-context lane
        let mut lookup_hit = vec![false; b_len];
        lookup_hit[3] = true; // even a lookup hit cannot enable an ineligible lane
        let ema = vec![0.8f32; b_len];
        let depths = select_packed_draft_lanes(b_len, &eligible, &lookup_hit, &ema);
        assert_eq!(depths[3], 0, "ineligible lane must never get a draft");
        // Budget 8 is still fully spent on the other 15 eligible lanes.
        assert_eq!(depths.iter().map(|&d| d as usize).sum::<usize>(), 8);
        let selected: Vec<usize> = depths
            .iter()
            .enumerate()
            .filter(|(_, &d)| d == 1)
            .map(|(i, _)| i)
            .collect();
        assert_eq!(selected, vec![0, 1, 2, 4, 5, 6, 7, 8]);
        assert_eq!(24, b_len + selected.len());

        // All-ineligible returns all zeros.
        let none = vec![false; b_len];
        assert_eq!(
            select_packed_draft_lanes(b_len, &none, &lookup_hit, &ema),
            vec![0u8; b_len]
        );
    }

    #[test]
    fn select_packed_nan_ema_is_safe_and_ranked_last() {
        let b_len = 16;
        let eligible = vec![true; b_len];
        let lookup_hit = vec![false; b_len];
        let mut ema = vec![0.5f32; b_len];
        ema[0] = f32::NAN;
        ema[1] = f32::NAN;
        for lane in 2..10 {
            ema[lane] = 0.9;
        }
        // NaN treated as 0.0 < 0.5, so top 8 are lanes 2..=9.
        let depths = select_packed_draft_lanes(b_len, &eligible, &lookup_hit, &ema);
        assert_eq!(depths[0], 0);
        assert_eq!(depths[1], 0);
        for lane in 2..10 {
            assert_eq!(depths[lane], 1);
        }
        for lane in 10..16 {
            assert_eq!(depths[lane], 0);
        }
        // All-NaN still deterministic: ascending lane index.
        let all_nan = vec![f32::NAN; b_len];
        let d2 = select_packed_draft_lanes(b_len, &eligible, &lookup_hit, &all_nan);
        assert_eq!(d2, [vec![1u8; 8], vec![0u8; 8]].concat());
    }

    #[test]
    fn select_packed_budgets_b13_through_b16() {
        for (b_len, expected) in [(13usize, 11usize), (14, 10), (15, 9), (16, 8)] {
            let eligible = vec![true; b_len];
            let lookup_hit = vec![false; b_len];
            // Descending EMA by lane index so exactly the first `expected` lanes win.
            let ema: Vec<f32> = (0..b_len).map(|i| (b_len - i) as f32).collect();
            let depths = select_packed_draft_lanes(b_len, &eligible, &lookup_hit, &ema);
            let snaps: usize = depths.iter().map(|&d| d as usize).sum();
            assert_eq!(snaps, expected, "B={b_len}");
            assert_eq!(b_len + snaps, 24, "B={b_len}");
            for lane in 0..expected {
                assert_eq!(depths[lane], 1);
            }
            for lane in expected..b_len {
                assert_eq!(depths[lane], 0);
            }
        }
        // Out-of-range batch sizes return all zeros.
        for b_len in [0usize, 17, 24, 32] {
            let d = select_packed_draft_lanes(
                b_len,
                &vec![true; b_len],
                &vec![true; b_len],
                &vec![1.0; b_len],
            );
            assert_eq!(d, vec![0u8; b_len]);
        }
    }
}
