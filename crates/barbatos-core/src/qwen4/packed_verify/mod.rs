//! Safe, CPU-only reference for adaptive verification. Not linked into serving.
#![forbid(unsafe_code)]
pub mod calibration;
pub mod layout;
pub mod staging;
pub mod verify_budget;
use calibration::Table;
use layout::{PackedLayout, MAX_B};
use std::time::Duration;
use verify_budget::{Lane, Plan};

const _: () = assert!(layout::MAX_ROWS == verify_budget::ROWS);
const _: () = assert!(layout::MAX_DRAFTS == verify_budget::DEPTH);
const _: () = assert!(layout::MAX_SNAPS == verify_budget::SNAPSHOTS);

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
}
