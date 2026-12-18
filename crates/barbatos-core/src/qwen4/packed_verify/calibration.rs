//! CPU-only reference. One table per immutable build, sampler, context class and hardware.
//! Charge executed rows, not scratch capacity. An ordinary B16 step executes 16 rows;
//! packed B16+8 may execute 24; uniform B16x2 executes 32 and cannot price packed work.
use super::layout::MAX_B;
use super::verify_budget::{Cost, Shape, DEPTH, SNAPSHOTS};
use std::collections::{BTreeMap, VecDeque};
use std::time::Duration;

const MIN_SAMPLES: usize = 5;
const WINDOW: usize = 64;
const MAX_KEYS: usize = 512;
const TTL: Duration = Duration::from_secs(60);

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum Route {
    Plain,
    Packed,
    Uniform,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub struct Key {
    pub route: Route,
    pub shape: Shape,
}
impl Key {
    pub fn plain(b: usize) -> Self {
        Self {
            route: Route::Plain,
            shape: Shape::plain(b),
        }
    }
    fn supported(self) -> bool {
        let s = self.shape;
        let b = s.lanes;
        if !(1..=MAX_B).contains(&b) {
            return false;
        }
        match self.route {
            Route::Plain => s == Shape::plain(b),
            Route::Packed => s.physical_rows > b && s.valid(b),
            Route::Uniform => {
                if b < 2 || !s.physical_rows.is_multiple_of(b) || s.neural_lanes > b {
                    return false;
                }
                let Some(d) = (s.physical_rows / b).checked_sub(1) else {
                    return false;
                };
                let row_limit = if b > 12 { 32 } else { 24 };
                let neural_depth = if s.neural_lanes == 0 { 0 } else { d };
                (1..=DEPTH).contains(&d)
                    && b * d <= SNAPSHOTS
                    && s.physical_rows <= row_limit
                    && s.neural_depth == neural_depth
            }
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Sample {
    /// Monotonic end time relative to a single process epoch, not a wall clock.
    pub at: Duration,
    pub elapsed: Duration,
    pub context: u8,
    pub warm: bool,
    pub profiled: bool,
    pub captured: bool,
}
#[derive(Debug, PartialEq, Eq)]
pub enum Reject {
    Shape,
    Timing,
    Contaminated,
    Context,
    OutOfOrder,
    Full,
}
#[derive(Debug, Clone, Copy)]
pub struct Estimate {
    pub low_ns: u64,
    pub high_ns: u64,
    pub retained: usize,
}
#[derive(Debug)]
pub struct Table {
    context: u8,
    cells: BTreeMap<Key, VecDeque<(Duration, u64)>>,
}
impl Table {
    pub fn new(context: u8) -> Self {
        Self {
            context,
            cells: BTreeMap::new(),
        }
    }
    pub fn observe(&mut self, key: Key, s: Sample) -> Result<(), Reject> {
        if !key.supported() {
            return Err(Reject::Shape);
        }
        if s.context != self.context {
            return Err(Reject::Context);
        }
        if s.profiled || s.captured || !s.warm {
            return Err(Reject::Contaminated);
        }
        if s.elapsed.is_zero() || s.elapsed > TTL || s.elapsed > s.at {
            return Err(Reject::Timing);
        }
        let ns = u64::try_from(s.elapsed.as_nanos()).map_err(|_| Reject::Timing)?;
        if self.cells.len() >= MAX_KEYS && !self.cells.contains_key(&key) {
            return Err(Reject::Full);
        }
        let cell = self.cells.entry(key).or_default();
        if cell.back().is_some_and(|&(at, _)| at >= s.at) {
            return Err(Reject::OutOfOrder);
        }
        if cell.len() == WINDOW {
            cell.pop_front();
        }
        cell.push_back((s.at, ns));
        Ok(())
    }
    /// Use a recent stable cluster only. Hold on a split distribution or a
    /// sustained change in recent cost, even if older observations dominate.
    pub fn estimate(&self, key: Key, context: u8, now: Duration) -> Option<Estimate> {
        if context != self.context {
            return None;
        }
        let cell = self.cells.get(&key)?;
        if cell.back()?.0 > now {
            return None;
        }
        let mut times: Vec<u64> = cell
            .iter()
            .filter(|&&(at, _)| now - at <= TTL)
            .map(|&(_, ns)| ns)
            .collect();
        let n = times.len();
        if n < MIN_SAMPLES {
            return None;
        }
        let recent = [times[n - 2], times[n - 1]];
        times.sort_unstable();
        let median = times[n / 2];
        // All times are at most 60s in nanoseconds. Integer scaling stays in range.
        let near = |x: u64| 4 * x >= 3 * median && 4 * x <= 5 * median;
        times.retain(|&x| near(x));
        if times.len() < MIN_SAMPLES || 4 * times.len() < 3 * n || !recent.into_iter().any(near) {
            return None;
        }
        Some(Estimate {
            low_ns: times[0],
            high_ns: *times.last()?,
            retained: times.len(),
        })
    }
    /// Compare the optimistic plain control against pessimistic candidate costs.
    /// Uniform values are retained for separate analysis but never offered to the DP.
    pub fn planner_costs(&self, b: usize, context: u8, now: Duration) -> Vec<Cost> {
        self.cells
            .keys()
            .filter(|k| k.shape.lanes == b && k.route != Route::Uniform)
            .filter_map(|&k| {
                let estimate = self.estimate(k, context, now)?;
                Some(Cost {
                    shape: k.shape,
                    step_ns: if k.route == Route::Plain {
                        estimate.low_ns
                    } else {
                        estimate.high_ns
                    },
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn s(t: u64, us: u64) -> Sample {
        Sample {
            at: Duration::from_millis(t),
            elapsed: Duration::from_micros(us),
            context: 2,
            warm: true,
            profiled: false,
            captured: false,
        }
    }
    #[test]
    fn measured_geometry_not_allocated_capacity() {
        let mut t = Table::new(2);
        let key = |route, r, g| Key {
            route,
            shape: Shape {
                lanes: 16,
                physical_rows: r,
                neural_lanes: g,
                neural_depth: 1,
            },
        };
        let plain = Key::plain(16);
        let packed = key(Route::Packed, 24, 8);
        let uniform = key(Route::Uniform, 32, 16);
        for (i, k) in [plain, packed, key(Route::Packed, 24, 6), uniform]
            .into_iter()
            .enumerate()
        {
            for j in 1..=5 {
                t.observe(k, s(j * 50, 8000 + 1000 * i as u64)).unwrap();
            }
            assert_eq!(
                t.estimate(k, 2, Duration::from_secs(1)).unwrap().high_ns,
                8_000_000 + 1_000_000 * i as u64
            );
        }
        assert_eq!(t.planner_costs(16, 2, Duration::from_secs(1)).len(), 3);
        for k in [
            key(Route::Uniform, 24, 8),
            key(Route::Packed, 32, 16),
            key(Route::Packed, 24, 9),
            key(Route::Plain, 24, 8),
            Key::plain(17),
            Key::plain(0),
        ] {
            assert_eq!(t.observe(k, s(500, 7000)), Err(Reject::Shape));
        }
    }
    #[test]
    fn same_geometry_different_execution_routes_never_collide() {
        let mut t = Table::new(2);
        let shape = Shape {
            lanes: 12,
            physical_rows: 24,
            neural_lanes: 6,
            neural_depth: 1,
        };
        let u = Key {
            route: Route::Uniform,
            shape,
        };
        let p = Key {
            route: Route::Packed,
            shape,
        };
        for i in 1..=6 {
            t.observe(u, s(i * 50, 7000)).unwrap();
            t.observe(p, s(i * 50 + 20, 9000)).unwrap();
        }
        let now = Duration::from_secs(1);
        assert_eq!(t.estimate(u, 2, now).unwrap().high_ns, 7_000_000);
        assert_eq!(t.estimate(p, 2, now).unwrap().high_ns, 9_000_000);
        let offers = t.planner_costs(12, 2, now);
        assert_eq!(offers.len(), 1);
        assert_eq!(offers[0].step_ns, 9_000_000);
    }
    #[test]
    fn rejects_contamination_held_out_and_regressing_clocks() {
        let mut t = Table::new(2);
        let k = Key::plain(16);
        let a = s(20, 10000);
        for bad in [
            Sample { warm: false, ..a },
            Sample {
                profiled: true,
                ..a
            },
            Sample {
                captured: true,
                ..a
            },
        ] {
            assert_eq!(t.observe(k, bad), Err(Reject::Contaminated));
        }
        for elapsed in [Duration::ZERO, Duration::MAX, Duration::from_secs(1)] {
            assert_eq!(t.observe(k, Sample { elapsed, ..a }), Err(Reject::Timing));
        }
        assert_eq!(
            t.observe(k, Sample { context: 3, ..a }),
            Err(Reject::Context)
        );
        assert!(t.cells.is_empty());
        for i in 1..=4 {
            t.observe(k, s(i * 20, 10000)).unwrap();
        }
        assert!(t.estimate(k, 2, Duration::from_secs(1)).is_none());
        assert_eq!(t.observe(k, a), Err(Reject::OutOfOrder));
        t.observe(k, s(100, 10000)).unwrap();
        assert!(t.estimate(k, 3, Duration::from_secs(1)).is_none());
        assert!(t.estimate(k, 2, Duration::from_millis(90)).is_none());
        assert!(t
            .estimate(Key::plain(15), 2, Duration::from_secs(1))
            .is_none());
    }
    #[test]
    fn age_is_not_accumulated_work_and_old_cells_recover() {
        let mut t = Table::new(2);
        let k = Key::plain(12);
        for i in 1..=500 {
            t.observe(k, s(i * 200, 150000)).unwrap();
        }
        assert_eq!(
            t.estimate(k, 2, Duration::from_secs(100)).unwrap().retained,
            WINDOW
        );
        assert!(t.estimate(k, 2, Duration::from_secs(161)).is_none());
        for i in 1..=5 {
            t.observe(k, s(161000 + i * 60, 50000)).unwrap();
        }
        assert_eq!(
            t.estimate(k, 2, Duration::from_secs(162)).unwrap().high_ns,
            50_000_000
        );
    }
    #[test]
    fn no_silent_averaging_across_drift() {
        let mut t = Table::new(2);
        let k = Key::plain(6);
        for i in 1..=8 {
            t.observe(k, s(i * 20, 5000)).unwrap();
        }
        t.observe(k, s(1000, 500000)).unwrap();
        assert_eq!(
            t.estimate(k, 2, Duration::from_secs(1)).unwrap().high_ns,
            5_000_000
        );
        t.observe(k, s(2000, 500000)).unwrap();
        assert!(t.estimate(k, 2, Duration::from_secs(2)).is_none());
    }
}
