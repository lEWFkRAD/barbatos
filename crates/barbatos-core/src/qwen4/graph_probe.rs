//! Optional diagnostics for private experiments. No IDs, content or device pointers.
//! One owner per executor/drafter. No locks or CUDA calls. Times are host durations,
//! not GPU times. The wrapper ends capture and instantiates the graph in one call.
use std::collections::BTreeMap;
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Bank {
    SlotTopK,
    SlotSample,
    SlotVerify,
    Decode,
    Verify,
    Draft,
    CommitTaps,
    Piggyback,
}

/// Width is target B except Draft, where it is the actual neural sub-batch G.
/// Depth is K including anchor for verification, proposals only for Draft,
/// top-k for SlotTopK, and 1 for plain decoding. Variant is a fixed boolean.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize)]
pub(crate) struct Shape {
    bank: Bank,
    width: usize,
    depth: usize,
    variant: bool,
}

impl Shape {
    pub(crate) fn new(bank: Bank, width: usize, depth: usize, variant: bool) -> Self {
        Self {
            bank,
            width,
            depth,
            variant,
        }
    }
}

#[derive(Default, Clone, Copy, Debug, serde::Serialize)]
struct Counts {
    hits: u64,
    misses: u64,
    captures: u64,
    capacity_evictions: u64,
    sync_ns: u64,
    record_ns: u64,
    end_and_instantiate_ns: u64,
    admission_ns: u64,
}

#[derive(Default)]
pub(crate) struct Probe(Option<Box<BTreeMap<Shape, Counts>>>);

#[derive(Clone, Copy)]
pub(crate) struct Sample {
    start: Option<Instant>,
    timing: Counts,
}

impl Sample {
    #[inline]
    fn lap(&mut self) -> u64 {
        let Some(previous) = self.start else {
            return 0;
        };
        let now = Instant::now();
        self.start = Some(now);
        now.saturating_duration_since(previous)
            .as_nanos()
            .min(u64::MAX as u128) as u64
    }
    #[inline]
    pub(crate) fn synced(&mut self) {
        self.timing.sync_ns = self.lap();
    }
    #[inline]
    pub(crate) fn recorded(&mut self) {
        self.timing.record_ns = self.lap();
    }
    #[inline]
    pub(crate) fn instantiated(&mut self) {
        self.timing.end_and_instantiate_ns = self.lap();
    }
}

impl Probe {
    pub(crate) fn from_env() -> Self {
        Self::new(std::env::var("BARBATOS_QWEN4_GRAPH_PROBE").as_deref() == Ok("1"))
    }
    fn new(enabled: bool) -> Self {
        Self(enabled.then(Box::default))
    }
    #[inline]
    pub(crate) fn hit(&mut self, shape: Shape) {
        if let Some(map) = &mut self.0 {
            let count = map.entry(shape).or_default();
            count.hits = count.hits.saturating_add(1);
        }
    }
    /// Also count eager fallbacks and failed attempts as misses, not fills.
    #[inline]
    pub(crate) fn miss(&mut self, shape: Shape) {
        if let Some(map) = &mut self.0 {
            let count = map.entry(shape).or_default();
            count.misses = count.misses.saturating_add(1);
        }
    }
    #[inline]
    pub(crate) fn start(&self) -> Sample {
        Sample {
            start: self.0.is_some().then(Instant::now),
            timing: Counts::default(),
        }
    }
    /// Count successful inserts only. Admission includes capacity eviction,
    /// launch submission and map insertion. Pressure clears are not evictions here.
    #[inline]
    pub(crate) fn filled(&mut self, shape: Shape, mut sample: Sample, removed: usize) {
        if let Some(map) = &mut self.0 {
            let admission = sample.lap();
            let c = map.entry(shape).or_default();
            c.captures = c.captures.saturating_add(1);
            c.capacity_evictions = c.capacity_evictions.saturating_add(removed as u64);
            c.sync_ns = c.sync_ns.saturating_add(sample.timing.sync_ns);
            c.record_ns = c.record_ns.saturating_add(sample.timing.record_ns);
            c.end_and_instantiate_ns = c
                .end_and_instantiate_ns
                .saturating_add(sample.timing.end_and_instantiate_ns);
            c.admission_ns = c.admission_ns.saturating_add(admission);
        }
    }
    pub(crate) fn snapshot(&self) -> Option<Vec<Row>> {
        Some(
            self.0
                .as_ref()?
                .iter()
                .map(|(&shape, &counts)| Row { shape, counts })
                .collect(),
        )
    }
}

#[derive(serde::Serialize)]
pub(crate) struct Row {
    #[serde(flatten)]
    shape: Shape,
    #[serde(flatten)]
    counts: Counts,
}

#[cfg(test)]
mod tests {
    use super::*;
    const SHAPE: Shape = Shape {
        bank: Bank::Draft,
        width: 8,
        depth: 1,
        variant: true,
    };

    #[test]
    fn disabled_probe_does_not_allocate_or_start_a_clock() {
        let mut p = Probe::new(false);
        p.hit(SHAPE);
        p.miss(SHAPE);
        let mut m = p.start();
        assert!(m.start.is_none());
        m.synced();
        m.recorded();
        m.instantiated();
        p.filled(SHAPE, m, 1);
        assert!(p.snapshot().is_none());
    }

    #[test]
    fn graph_probe_separates_cache_shapes_and_dropped_misses() {
        let mut p = Probe::new(true);
        p.miss(SHAPE);
        p.miss(SHAPE);
        let mut sample = p.start();
        sample.synced();
        sample.recorded();
        sample.instantiated();
        p.filled(SHAPE, sample, 1);
        p.hit(SHAPE);
        for s in [
            Shape::new(Bank::Verify, 16, 2, true),
            Shape {
                variant: false,
                ..SHAPE
            },
            Shape { depth: 2, ..SHAPE },
            Shape { width: 1, ..SHAPE },
        ] {
            p.miss(s);
        }
        let m = p.0.as_ref().unwrap();
        assert_eq!(m.len(), 5);
        let c = m[&SHAPE];
        assert_eq!(
            (c.hits, c.misses, c.captures, c.capacity_evictions),
            (1, 2, 1, 1)
        );
        let data = serde_json::to_value(p.snapshot().unwrap()).unwrap();
        let rows = data.as_array().unwrap();
        assert_eq!(rows.len(), 5);
        assert_eq!(rows[0]["bank"], "verify");
        assert!(rows
            .iter()
            .all(|v| v
                .as_object()
                .unwrap()
                .iter()
                .all(|(k, x)| match k.as_str() {
                    "bank" => x.is_string(),
                    "variant" => x.is_boolean(),
                    "width"
                    | "depth"
                    | "hits"
                    | "misses"
                    | "captures"
                    | "capacity_evictions"
                    | "sync_ns"
                    | "record_ns"
                    | "end_and_instantiate_ns"
                    | "admission_ns" => x.is_u64(),
                    _ => false,
                })));
    }

    #[test]
    fn graph_probe_totals_are_monotonic_and_saturate() {
        let mut p = Probe::new(true);
        p.miss(SHAPE);
        let m = p.0.as_mut().unwrap().get_mut(&SHAPE).unwrap();
        m.hits = u64::MAX;
        m.record_ns = u64::MAX - 2;
        p.hit(SHAPE);
        p.filled(
            SHAPE,
            Sample {
                start: None,
                timing: Counts {
                    sync_ns: 2,
                    record_ns: 10,
                    end_and_instantiate_ns: 5,
                    ..Counts::default()
                },
            },
            0,
        );
        let c = p.0.as_ref().unwrap()[&SHAPE];
        assert_eq!(
            (c.hits, c.sync_ns, c.record_ns, c.end_and_instantiate_ns),
            (u64::MAX, 2, u64::MAX, 5)
        );
    }
}
