//! Per-phase CUDA event profiling buckets for `BARBATOS_QWEN4_PROFILE=1`.

use std::sync::Mutex;

use anyhow::Result;
use barbatos_cuda_sys::{CudaEvent, CudaStream};

use crate::qwen4_dflash2::QDF2_BLOCK;

use super::super::slot::Qwen4SlotTarget;

#[derive(Clone, Copy)]
#[repr(usize)]
pub(super) enum ProfBucket {
    V4 = 0,
    Ple = 1,
    Hc = 2,
    GdnProj = 3,
    GdnRec = 4,
    QsaProj = 5,
    QsaAttn = 6,
    MoeR = 7,
    MoeS = 8,
    Lm = 9,
}

pub(super) const PROF_BUCKET_COUNT: usize = 10;

/// Phase class for a single Qwen4 forward call. Decode, prefill, and mixed
/// steps are accumulated in separate rolling buckets so summaries never blend them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ProfPhase {
    Decode,
    Prefill,
    Mixed,
}

impl ProfPhase {
    fn from_target(target: &Qwen4SlotTarget<'_, '_>, rows: usize, use_dpos: bool) -> Self {
        match target {
            Qwen4SlotTarget::Single(_) => {
                if rows <= 1 || (use_dpos && rows <= QDF2_BLOCK) {
                    Self::Decode
                } else {
                    Self::Prefill
                }
            }
            Qwen4SlotTarget::SingleTree { .. }
            | Qwen4SlotTarget::Batch(_)
            | Qwen4SlotTarget::BatchSpec { .. }
            | Qwen4SlotTarget::PackedSpec { .. } => Self::Decode,
            Qwen4SlotTarget::Mixed { .. } | Qwen4SlotTarget::MixedSpec { .. } => Self::Mixed,
        }
    }

    #[inline]
    pub(super) fn index(self) -> usize {
        match self {
            Self::Decode => 0,
            Self::Prefill => 1,
            Self::Mixed => 2,
        }
    }

    #[inline]
    pub(super) fn label(self) -> &'static str {
        match self {
            Self::Decode => "decode",
            Self::Prefill => "prefill",
            Self::Mixed => "mixed",
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct ProfPhaseBucket {
    pub(super) steps: u64,
    rows_sum: u64,
    pub(super) rows_min: u64,
    pub(super) rows_max: u64,
    pub(super) totals: [f64; PROF_BUCKET_COUNT],
}

impl ProfPhaseBucket {
    pub(super) const fn new() -> Self {
        Self {
            steps: 0,
            rows_sum: 0,
            rows_min: 0,
            rows_max: 0,
            totals: [0.0; PROF_BUCKET_COUNT],
        }
    }

    pub(super) fn record(&mut self, rows: usize, totals: &[f64; PROF_BUCKET_COUNT]) -> bool {
        let r = rows as u64;
        if self.steps == 0 {
            self.rows_min = r;
            self.rows_max = r;
        } else {
            self.rows_min = self.rows_min.min(r);
            self.rows_max = self.rows_max.max(r);
        }
        self.steps += 1;
        self.rows_sum += r;
        for (dst, src) in self.totals.iter_mut().zip(totals.iter()) {
            *dst += *src;
        }
        self.steps.is_multiple_of(32)
    }
}

static PROF_PHASE_BUCKETS: Mutex<[ProfPhaseBucket; 3]> = Mutex::new([ProfPhaseBucket::new(); 3]);

/// Zero-sync GPU stage profiler built from chained `CudaEvent` recordings on `stream`.
/// Records timestamps asynchronously with zero per-lap host syncs and performs a single
/// `stream.sync()` at `report()`, accumulating Decode / Prefill / Mixed rolling buckets.
pub(super) struct ForwardProf {
    enabled: bool,
    phase: ProfPhase,
    events: Vec<CudaEvent>,
    buckets: Vec<ProfBucket>,
}

impl ForwardProf {
    pub(super) fn new(
        target: &Qwen4SlotTarget<'_, '_>,
        rows: usize,
        use_dpos: bool,
        ple_preloaded: bool,
        stream: &CudaStream,
    ) -> Result<Self> {
        let mut enabled = super::super::runtime_config::global().profile
            && (!ple_preloaded
                || matches!(
                    target,
                    Qwen4SlotTarget::Batch(_) | Qwen4SlotTarget::BatchSpec { .. }
                ));
        let phase = ProfPhase::from_target(target, rows, use_dpos);
        let mut events = Vec::new();
        let buckets = if enabled {
            Vec::with_capacity(384)
        } else {
            Vec::new()
        };
        if enabled {
            events.reserve(384);
            match CudaEvent::new() {
                Ok(ev) if ev.record(stream).is_ok() => events.push(ev),
                _ => enabled = false,
            }
        }
        Ok(Self {
            enabled,
            phase,
            events,
            buckets,
        })
    }

    #[inline]
    pub(super) fn lap(&mut self, bucket: ProfBucket, stream: &CudaStream) -> Result<()> {
        if self.enabled {
            match CudaEvent::new() {
                Ok(ev) => {
                    if ev.record(stream).is_ok() {
                        self.buckets.push(bucket);
                        self.events.push(ev);
                    }
                }
                Err(_) => self.enabled = false,
            }
        }
        Ok(())
    }

    pub(super) fn report(self, rows: usize, n_visits: usize, stream: &CudaStream) {
        if !self.enabled || self.events.len() < 2 {
            return;
        }
        if stream.sync().is_err() {
            return;
        }
        let mut totals = [0.0f64; PROF_BUCKET_COUNT];
        for i in 1..self.events.len() {
            if let Ok(ms) = self.events[i - 1].elapsed_ms(&self.events[i]) {
                let idx = self.buckets[i - 1] as usize;
                totals[idx] += ms as f64;
            }
        }
        let tot: f64 = totals.iter().sum();
        eprintln!(
            "[qwen4-prof] phase={} rows={rows} visits={n_visits} tot={tot:.2}ms | hc={:.2} gdn_p={:.2} gdn_r={:.2} qsa_p={:.2} qsa_a={:.2} moe_r={:.2} moe_s={:.2} v4={:.2} ple={:.2} lm={:.2}",
            self.phase.label(),
            totals[ProfBucket::Hc as usize],
            totals[ProfBucket::GdnProj as usize],
            totals[ProfBucket::GdnRec as usize],
            totals[ProfBucket::QsaProj as usize],
            totals[ProfBucket::QsaAttn as usize],
            totals[ProfBucket::MoeR as usize],
            totals[ProfBucket::MoeS as usize],
            totals[ProfBucket::V4 as usize],
            totals[ProfBucket::Ple as usize],
            totals[ProfBucket::Lm as usize],
        );
        let mut phase_buckets = match PROF_PHASE_BUCKETS.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let b = &mut phase_buckets[self.phase.index()];
        if b.record(rows, &totals) {
            let steps = b.steps;
            let avg = |v: f64| v / steps as f64;
            let avg_tot: f64 = avg(b.totals.iter().sum());
            let avg_rows = b.rows_sum as f64 / steps as f64;
            eprintln!(
                "[qwen4-prof-avg] phase={} rows={}..{} avg_rows={avg_rows:.1} steps={steps} visits={n_visits} tot={avg_tot:.2}ms | hc={:.2} gdn_p={:.2} gdn_r={:.2} qsa_p={:.2} qsa_a={:.2} moe_r={:.2} moe_s={:.2} v4={:.2} ple={:.2} lm={:.2}",
                self.phase.label(),
                b.rows_min,
                b.rows_max,
                avg(b.totals[ProfBucket::Hc as usize]),
                avg(b.totals[ProfBucket::GdnProj as usize]),
                avg(b.totals[ProfBucket::GdnRec as usize]),
                avg(b.totals[ProfBucket::QsaProj as usize]),
                avg(b.totals[ProfBucket::QsaAttn as usize]),
                avg(b.totals[ProfBucket::MoeR as usize]),
                avg(b.totals[ProfBucket::MoeS as usize]),
                avg(b.totals[ProfBucket::V4 as usize]),
                avg(b.totals[ProfBucket::Ple as usize]),
                avg(b.totals[ProfBucket::Lm as usize]),
            );
            *b = ProfPhaseBucket::new();
        }
    }
}
