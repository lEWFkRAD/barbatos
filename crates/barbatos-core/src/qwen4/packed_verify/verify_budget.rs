//! CPU reference only. A packed row assignment is NOT a rectangular BatchSpec launch.
//! One anchor per lane; prefix lengths exclude anchors. Only score buckets explicitly
//! calibrated for the same model, context class, and packed implementation. Padding
//! must be inert and cannot write history, sample, commit, or take a snapshot.
//! A rectangular 16 x 2 launch cannot be costed as a packed 16 + 8 plan.
use std::collections::BTreeMap;

pub const ROWS: usize = 24;
pub const SNAPSHOTS: usize = 18;
pub const DEPTH: usize = 3;
const MAX_NEURAL: usize = 16;
const DRAFT_LOGITS: usize = 24;

#[derive(Debug, Clone, Copy)]
pub struct Lane {
    /// Caller already applied remaining context, history, and user limits.
    /// Bounds both verified drafts and the common neural proposal depth.
    pub limit: u8,
    /// Conditional target acceptance, NOT draft confidence.
    pub conditional: [f64; DEPTH],
    /// True only if the complete allowed prefix is available from prompt lookup.
    pub lookup: bool,
}

/// Explicitly supported physical execution. The ordinary no-draft control is
/// (B, B, 0, 0); any larger target bucket must be packed, not rectangular.
/// All active neural lanes run at their common maximum proposal depth.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Shape {
    pub lanes: usize,
    pub physical_rows: usize,
    pub neural_lanes: usize,
    pub neural_depth: usize,
}

impl Shape {
    pub fn plain(lanes: usize) -> Self {
        Self {
            lanes,
            physical_rows: lanes,
            neural_lanes: 0,
            neural_depth: 0,
        }
    }
    pub(crate) fn valid(self, b: usize) -> bool {
        let g = self.neural_lanes;
        let d = self.neural_depth;
        (1..=ROWS).contains(&b)
            && self.lanes == b
            && (b..=ROWS).contains(&self.physical_rows)
            && g <= b.min(MAX_NEURAL)
            && d <= DEPTH
            && (g == 0) == (d == 0)
            && g * d <= DRAFT_LOGITS
            && g + d.saturating_sub(1) <= self.physical_rows - b
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Cost {
    pub shape: Shape,
    /// Measured whole-step duration in nanoseconds. Not an inferred GPU duration.
    pub step_ns: u64,
}

#[derive(Debug, PartialEq)]
pub struct Plan {
    pub drafts: Vec<u8>,
    pub logical_rows: usize,
    pub billed: Shape,
    pub step_ns: u64,
    pub expected_committed: f64,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    LaneCount,
    LaneLimit,
    Probability,
    Shape,
    ZeroCost,
    Duplicate,
    MissingControl,
}

#[derive(Clone, Copy)]
struct Prefix {
    extra: f64,
    counts: [u8; ROWS],
}

/// Each DP state keeps the highest yield for an identical number of snapshots,
/// neural lanes, neural depth, and minimum active neural limit. The minimum
/// determines if we can extend the common proposal depth on a later lane.
/// Prefixes with zero survival are ineligible, not padding to reach a price.
/// Do not reuse this reduction if costs depend on
/// more features, e.g. the relative positions of individual cached prefixes.
/// Unmeasured shapes cannot win. A missing ordinary control is an error.
pub fn plan(lanes: &[Lane], costs: &[Cost]) -> Result<Plan, Error> {
    let b = lanes.len();
    if !(1..=ROWS).contains(&b) {
        return Err(Error::LaneCount);
    }
    let mut prices = BTreeMap::new();
    for c in costs {
        if !c.shape.valid(b) {
            return Err(Error::Shape);
        }
        if c.step_ns == 0 {
            return Err(Error::ZeroCost);
        }
        if prices.insert(c.shape, c.step_ns).is_some() {
            return Err(Error::Duplicate);
        }
    }
    let control = Shape::plain(b);
    let base_ns = *prices.get(&control).ok_or(Error::MissingControl)?;
    let mut best = Plan {
        drafts: vec![0; b],
        logical_rows: b,
        billed: control,
        step_ns: base_ns,
        expected_committed: b as f64,
    };
    let budget = SNAPSHOTS.min(ROWS - b);
    let mut dp = BTreeMap::from([(
        (0usize, 0usize, 0usize, DEPTH),
        Prefix {
            extra: 0.0,
            counts: [0; ROWS],
        },
    )]);
    for (i, lane) in lanes.iter().enumerate() {
        if usize::from(lane.limit) > DEPTH {
            return Err(Error::LaneLimit);
        }
        if !lane.conditional.iter().all(|p| (0.0..=1.0).contains(p)) {
            return Err(Error::Probability);
        }
        let mut next = BTreeMap::new();
        for ((used, g, d, minimum), prefix) in dp {
            let mut survive = 1.0;
            let mut p = prefix;
            for k in 0..=usize::from(lane.limit).min(budget - used) {
                if k > 0 {
                    survive *= lane.conditional[k - 1];
                    if survive == 0.0 {
                        break;
                    }
                    p.extra += survive;
                }
                p.counts[i] = k as u8;
                let (ng, nd, cap) = if k > 0 && !lane.lookup {
                    (g + 1, d.max(k), minimum.min(usize::from(lane.limit)))
                } else {
                    (g, d, minimum)
                };
                if nd > cap || ng > MAX_NEURAL || ng * nd > DRAFT_LOGITS {
                    continue;
                }
                let slot = next.entry((used + k, ng, nd, cap)).or_insert(p);
                // Stable ties within a state prefer earlier lanes.
                if p.extra > slot.extra || (p.extra == slot.extra && p.counts > slot.counts) {
                    *slot = p;
                }
            }
        }
        dp = next;
    }
    for ((used, g, d, _), p) in dp {
        if used == 0 {
            continue;
        }
        let expected = b as f64 + p.extra;
        for (&shape, &ns) in &prices {
            if shape.neural_lanes != g || shape.neural_depth != d || shape.physical_rows < b + used
            {
                continue;
            }
            // Compare tokens / time. A tie keeps the control or first smaller plan.
            if expected * best.step_ns as f64 > best.expected_committed * ns as f64 {
                best = Plan {
                    drafts: p.counts[..b].to_vec(),
                    logical_rows: b + used,
                    billed: shape,
                    step_ns: ns,
                    expected_committed: expected,
                };
            }
        }
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;
    // Synthetic prices and probabilities exercise the policy, not model performance.
    fn lane(p: f64) -> Lane {
        Lane {
            limit: 1,
            conditional: [p, 0., 0.],
            lookup: false,
        }
    }
    fn price(b: usize, rows: usize, g: usize, d: usize, ns: u64) -> Cost {
        Cost {
            shape: Shape {
                lanes: b,
                physical_rows: rows,
                neural_lanes: g,
                neural_depth: d,
            },
            step_ns: ns,
        }
    }
    fn base(b: usize) -> Cost {
        price(b, b, 0, 0, 100)
    }

    #[test]
    fn sixteen_anchors_eight_best_prefixes() {
        let lanes: Vec<_> = (0..16)
            .map(|i| lane(if i % 2 == 0 { 0.125 } else { 0.875 }))
            .collect();
        let costs = [base(16), price(16, 24, 8, 1, 115)];
        let p = plan(&lanes, &costs).unwrap();
        assert_eq!(p.drafts, [0, 1].repeat(8));
        assert_eq!(
            (p.logical_rows, p.billed.physical_rows, p.expected_committed),
            (24, 24, 23.)
        );
        assert_eq!(plan(&lanes, &[costs[1], costs[0]]).unwrap(), p);
    }
    #[test]
    fn bounded_widths_and_snapshots() {
        for b in [0, 25, 32] {
            assert_eq!(plan(&vec![lane(1.); b], &[]), Err(Error::LaneCount));
        }
        let p = plan(&[lane(1.); 17], &[base(17), price(17, 24, 7, 1, 110)]).unwrap();
        assert_eq!(p.drafts, [vec![1; 7], vec![0; 10]].concat());
        assert_eq!(
            plan(&[lane(1.); 24], &[base(24)]).unwrap().drafts,
            vec![0; 24]
        );
        let l = Lane {
            conditional: [1.; 3],
            limit: 3,
            lookup: false,
        };
        let p = plan(&[l; 6], &[base(6), price(6, 24, 6, 3, 150)]).unwrap();
        assert_eq!(p.drafts, [3; 6]);
        assert_eq!(p.logical_rows - 6, SNAPSHOTS);
        let p = plan(&[l; 7], &[base(7), price(7, 24, 7, 3, 150)]).unwrap();
        assert_eq!(p.logical_rows, 24);
    }
    #[test]
    fn pay_for_padding_without_inventing_a_rectangular_shortcut() {
        let mut lanes = [lane(0.); 16];
        lanes[4] = lane(1.);
        let packed = price(16, 24, 1, 1, 105);
        let p = plan(&lanes, &[base(16), packed]).unwrap();
        assert_eq!(
            (p.logical_rows, p.billed.physical_rows, p.step_ns),
            (17, 24, 105)
        );
        let costly = Cost {
            step_ns: 110,
            ..packed
        };
        assert_eq!(
            plan(&lanes, &[base(16), costly]).unwrap().billed,
            Shape::plain(16)
        );
        assert_eq!(
            plan(&lanes, &[base(16), price(16, 32, 16, 1, 80)]),
            Err(Error::Shape)
        );
    }
    #[test]
    fn no_guesses_or_non_beneficial_drafts() {
        assert_eq!(plan(&[lane(1.); 4], &[]), Err(Error::MissingControl));
        for costs in [
            vec![base(4)],
            vec![base(4), price(4, 8, 4, 1, 200)],
            vec![base(4), price(4, 8, 4, 1, 300)],
        ] {
            assert_eq!(plan(&[lane(1.); 4], &costs).unwrap().drafts, [0; 4]);
        }
        let disabled = Lane {
            limit: 0,
            ..lane(1.)
        };
        assert_eq!(
            plan(&[disabled, lane(0.)], &[base(2), price(2, 3, 1, 1, 101)])
                .unwrap()
                .drafts,
            [0; 2]
        );
    }
    #[test]
    fn invalid_input_fails_closed() {
        for p in [f64::NAN, f64::INFINITY, -0.1, 1.01] {
            assert_eq!(plan(&[lane(p)], &[base(1)]), Err(Error::Probability));
        }
        assert_eq!(
            plan(
                &[Lane {
                    limit: 4,
                    ..lane(0.)
                }],
                &[base(1)]
            ),
            Err(Error::LaneLimit)
        );
        assert_eq!(
            plan(&[lane(1.)], &[price(1, 1, 0, 0, 0)]),
            Err(Error::ZeroCost)
        );
        assert_eq!(
            plan(&[lane(1.)], &[base(1), base(1)]),
            Err(Error::Duplicate)
        );
        for invalid in [
            price(16, 15, 0, 0, 1),
            price(17, 17, 0, 0, 1),
            price(16, 24, 1, 0, 1),
            price(16, 24, 0, 1, 1),
            price(16, 24, usize::MAX, 1, 1),
            price(16, 24, 1, usize::MAX, 1),
            price(16, usize::MAX, 1, 1, 1),
            price(16, 24, 8, 2, 1),
        ] {
            assert_eq!(
                plan(&[lane(1.); 16], &[base(16), invalid]),
                Err(Error::Shape)
            );
        }
        assert_eq!(
            plan(&[lane(1.); 10], &[base(10), price(10, 24, 9, 3, 1)]),
            Err(Error::Shape)
        );
    }
    #[test]
    fn lookup_and_conditional_prefix() {
        let lp = Lane {
            limit: 3,
            conditional: [0.5, 0.5, 0.5],
            lookup: true,
        };
        let p = plan(&[lp, lane(0.75)], &[base(2), price(2, 6, 1, 1, 110)]).unwrap();
        assert_eq!((p.drafts, p.expected_committed), (vec![3, 1], 3.625));
        assert_eq!(
            plan(&[lp], &[base(1), price(1, 4, 0, 0, 105)])
                .unwrap()
                .drafts,
            [3]
        );
    }

    #[test]
    fn common_drafter_depth_respects_the_tightest_active_limit() {
        // A better shallow lane must not displace an extendible prefix.
        let shallow = lane(1.0);
        let flexible = Lane {
            limit: 2,
            conditional: [0.75, 0.125, 0.0],
            lookup: false,
        };
        let deep = Lane {
            limit: 2,
            conditional: [0.875, 1.0, 0.0],
            lookup: false,
        };
        let costs = [base(3), price(3, 6, 2, 2, 105)];
        assert_eq!(
            plan(&[shallow, flexible, deep], &costs).unwrap().drafts,
            [0, 1, 2]
        );
        assert_eq!(
            plan(&[deep, flexible, shallow], &costs).unwrap().drafts,
            [2, 1, 0]
        );
        let impossible = [base(2), price(2, 5, 2, 2, 105)];
        assert_eq!(plan(&[shallow, deep], &impossible).unwrap().drafts, [0, 0]);
    }

    // Enumerate complete assignments independently, without DP or shared scoring.
    fn brute(lanes: &[Lane], prices: &[Cost]) -> f64 {
        let mut best = 0.0f64;
        let b = lanes.len();
        'assignment: for bits in 0..4usize.pow(b as u32) {
            let (mut n, mut g, mut d, mut expected) = (b, 0, 0, b as f64);
            for (i, l) in lanes.iter().enumerate() {
                let k = bits >> (2 * i) & 3;
                if k > usize::from(l.limit) {
                    continue 'assignment;
                }
                n += k;
                if !l.lookup && k > 0 {
                    g += 1;
                    d = d.max(k);
                }
                for j in 0..k {
                    let marginal = l.conditional[..=j].iter().product::<f64>();
                    if marginal == 0.0 {
                        continue 'assignment;
                    }
                    expected += marginal;
                }
            }
            // Check the final physical proposal depth against every active
            // neural lane, independently of how the DP builds a prefix.
            for (i, l) in lanes.iter().enumerate() {
                if !l.lookup && (bits >> (2 * i) & 3) != 0 && d > usize::from(l.limit) {
                    continue 'assignment;
                }
            }
            if n > 24 || n - b > 18 || g * d > 24 || g > 16 {
                continue;
            }
            for c in prices {
                let s = c.shape;
                if s.physical_rows >= n
                    && s.neural_lanes == g
                    && s.neural_depth == d
                    && (n > b || s.physical_rows == b)
                {
                    best = best.max(expected / c.step_ns as f64);
                }
            }
        }
        best
    }
    #[test]
    fn agrees_with_exhaustive_small_oracle() {
        for b in 1..=6 {
            for seed in 0usize..12 {
                let lanes: Vec<_> = (0..b)
                    .map(|i| Lane {
                        lookup: (i + seed) % 3 == 0,
                        limit: if seed < 4 { 3 } else { ((seed + i) % 4) as u8 },
                        conditional: [0.25 + 0.125 * ((i + seed) % 6) as f64, 0.75, 0.5],
                    })
                    .collect();
                let mut costs = vec![base(b)];
                for g in 0..=b {
                    for d in usize::from(g > 0)..=if g == 0 { 0 } else { 3 } {
                        for r in [b + 2, b + 4, b + 8, 24] {
                            if g + d.saturating_sub(1) <= r - b {
                                costs.push(price(
                                    b,
                                    r,
                                    g,
                                    d,
                                    101 + ((r * 3 + seed * g + d * 2) % 50) as u64,
                                ));
                            }
                        }
                    }
                }
                let p = plan(&lanes, &costs).unwrap();
                let actual = p.expected_committed / p.step_ns as f64;
                assert!(
                    (actual - brute(&lanes, &costs)).abs() < 1e-12,
                    "b={b} seed={seed}"
                );
                assert_eq!(
                    p.logical_rows,
                    b + p.drafts.iter().map(|&k| k as usize).sum::<usize>()
                );
                assert!(p.logical_rows <= p.billed.physical_rows);
                assert!(p.drafts.iter().zip(&lanes).all(|(&k, l)| k <= l.limit));
            }
        }
    }
}
