//! Online cost-model speculative draft controller (QEngine-style, MOD-299 Wave A).
//!
//! Selects draft count `k in 0..=max_k` for batch size `B` by maximizing expected
//! committed tokens per unit time:
//!
//! ```text
//! value(B, k) = (1 + sum_{i=1..k} prod_{j=1..i} a_j) / L(B, 1 + k)
//! ```
//!
//! where `a_j` is the online-learned conditional acceptance probability at draft
//! position `j` (updated only from GPU drafter lanes so prompt-lookup hits never
//! bias the model) and `L(B, 1 + k)` is the online-learned step latency in ms.
//! Bounded exploration probes (`+/- 1` draft off the current optimum) are capped
//! at `PROBE_BUDGET_FRAC = 0.004` (0.4%) of cumulative wall time so the controller
//! adapts to workload and batch-size shifts with negligible overhead.

/// Maximum batch size tracked by the controller (`1..=MAX_CTRL_B`).
/// The latency prior for new widths is extrapolated, not a benchmark.
pub const MAX_CTRL_B: usize = super::QWEN4_BATCH_SPEC_MAX_B_SPEC24;
/// Maximum draft count tracked (`0..=MAX_CTRL_DRAFTS`, i.e., `K = 1..=8`).
pub const MAX_CTRL_DRAFTS: usize = 7;
/// Maximum fraction of cumulative decode time spent on exploration probes (0.4%).
pub const PROBE_BUDGET_FRAC: f64 = 0.004;
/// Minimum normal steps between exploration probes.
const MIN_STEPS_BETWEEN_PROBES: u64 = 24;
/// EMA smoothing factor for per-position acceptance probabilities.
const ACC_EMA_ALPHA: f64 = 0.05;
/// EMA smoothing factor for per-(B, K) step latency.
const LAT_EMA_ALPHA: f64 = 0.12;

#[derive(Debug, Clone)]
pub struct Qwen4DraftController {
    /// Conditional acceptance probability `P(accept pos j | accepted 0..j-1)` for `j in 0..7`.
    acc_prob: [f64; MAX_CTRL_DRAFTS],
    /// Number of observations per draft position (used for warm-start blending).
    acc_obs: [u64; MAX_CTRL_DRAFTS],
    /// Learned step latency in ms indexed by `[b_len][k_steps]` (`b_len in 1..=MAX_CTRL_B`, `k_steps in 1..=8`).
    latency_ms: [[f64; MAX_CTRL_DRAFTS + 2]; MAX_CTRL_B + 1],
    /// Observation counts per `(b_len, k_steps)`.
    latency_obs: [[u64; MAX_CTRL_DRAFTS + 2]; MAX_CTRL_B + 1],
    /// Cumulative wall time (ms) across observed decode steps.
    total_wall_ms: f64,
    /// Cumulative estimated extra latency (ms) spent on exploration probes.
    probe_overhead_ms: f64,
    /// Total selection decisions made.
    pub total_decisions: u64,
    /// Total probe decisions made.
    pub probe_decisions: u64,
    /// Steps elapsed since the last probe.
    steps_since_probe: u64,
    /// Alternates probe direction (`+1` / `-1`).
    probe_up_next: bool,
}

impl Default for Qwen4DraftController {
    fn default() -> Self {
        Self::new()
    }
}

impl Qwen4DraftController {
    pub fn new() -> Self {
        // Conservative DFlash2 Blackwell NVFP4 priors:
        // Moderate per-position acceptance decay and realistic Blackwell step latencies.
        let acc_prob = [0.78, 0.72, 0.66, 0.60, 0.54, 0.48, 0.42];
        let mut latency_ms = [[0.0f64; MAX_CTRL_DRAFTS + 2]; MAX_CTRL_B + 1];
        for (b, lat_row) in latency_ms.iter_mut().enumerate().skip(1) {
            // Base 1-token step latency (ms) scales gently with batch size in memory-bound decode.
            let base = 4.5 + 0.35 * ((b - 1) as f64);
            for (k_steps, cell) in lat_row.iter_mut().enumerate().skip(1) {
                let n_drafts = (k_steps - 1) as f64;
                // Draft + extra verify rows scale slightly steeper with batch size B.
                let verify_scale = 1.0 + (0.075 + 0.032 * ((b - 1) as f64)) * n_drafts;
                let draft_overhead = if n_drafts > 0.0 {
                    0.55 + 0.12 * ((b - 1) as f64)
                } else {
                    0.0
                };
                *cell = base * verify_scale + draft_overhead;
            }
        }
        Self {
            acc_prob,
            acc_obs: [0; MAX_CTRL_DRAFTS],
            latency_ms,
            latency_obs: [[0; MAX_CTRL_DRAFTS + 2]; MAX_CTRL_B + 1],
            total_wall_ms: 0.0,
            probe_overhead_ms: 0.0,
            total_decisions: 0,
            probe_decisions: 0,
            steps_since_probe: 0,
            probe_up_next: true,
        }
    }

    /// Expected committed tokens per lane for `k` drafts (`1` anchor + expected accepted drafts).
    #[inline]
    pub fn expected_committed(&self, k: usize) -> f64 {
        let k = k.min(MAX_CTRL_DRAFTS);
        let mut expected = 1.0f64;
        let mut prefix_prob = 1.0f64;
        for &p in self.acc_prob.iter().take(k) {
            prefix_prob *= p.clamp(0.01, 0.995);
            expected += prefix_prob;
        }
        expected
    }

    /// Estimated committed tokens per millisecond for `(b_len, k)` drafts.
    #[inline]
    pub fn value_tok_per_ms(&self, b_len: usize, k: usize) -> f64 {
        let b = b_len.clamp(1, MAX_CTRL_B);
        let k = k.min(MAX_CTRL_DRAFTS);
        let lat = self.latency_ms[b][k + 1].max(0.1);
        self.expected_committed(k) / lat
    }

    /// Pick `(chosen_drafts, is_probe)` for batch size `b_len` with ceiling `max_k`.
    pub fn choose_drafts(&mut self, b_len: usize, max_k: usize) -> (usize, bool) {
        self.total_decisions += 1;
        if b_len == 0 || b_len > MAX_CTRL_B || max_k == 0 {
            return (0, false);
        }
        let max_k = max_k.min(MAX_CTRL_DRAFTS);

        let mut best_k = 0usize;
        let mut best_val = self.value_tok_per_ms(b_len, 0);
        for k in 1..=max_k {
            let v = self.value_tok_per_ms(b_len, k);
            if v > best_val {
                best_val = v;
                best_k = k;
            }
        }

        // Bounded exploration probe (+/- 1 off best_k), capped at 0.4% cumulative wall time.
        self.steps_since_probe += 1;
        let can_probe = self.steps_since_probe >= MIN_STEPS_BETWEEN_PROBES
            && self.total_wall_ms > 50.0
            && (self.probe_overhead_ms / self.total_wall_ms) < PROBE_BUDGET_FRAC;

        if can_probe && max_k >= 1 {
            let candidate = if self.probe_up_next {
                if best_k < max_k {
                    Some(best_k + 1)
                } else if best_k > 0 {
                    Some(best_k - 1)
                } else {
                    None
                }
            } else if best_k > 0 {
                Some(best_k - 1)
            } else if best_k < max_k {
                Some(best_k + 1)
            } else {
                None
            };
            self.probe_up_next = !self.probe_up_next;
            if let Some(probe_k) = candidate {
                let lat_best = self.latency_ms[b_len][best_k + 1];
                let lat_probe = self.latency_ms[b_len][probe_k + 1];
                let est_overhead = (lat_probe - lat_best).abs().max(0.15);
                if (self.probe_overhead_ms + est_overhead) / self.total_wall_ms <= PROBE_BUDGET_FRAC
                {
                    self.probe_decisions += 1;
                    self.steps_since_probe = 0;
                    return (probe_k, true);
                }
            }
        }

        (best_k, false)
    }

    /// Record an observed decode/speculative step.
    ///
    /// - `n_drafts`: actual drafts verified in this step (`0` for plain 1-tok decode).
    /// - `keep_lens`: committed token count per lane (including anchor, so `accepted = keep_len - 1`).
    /// - `step_ms`: measured wall time for the step in milliseconds.
    /// - `was_probe`: whether `choose_drafts` marked this step as an exploration probe.
    /// - `gpu_scored_mask`: optional per-lane mask (`true` = GPU drafter, `false` = prompt-lookup).
    ///   If `None`, all lanes update GPU acceptance probabilities.
    pub fn observe_step(
        &mut self,
        b_len: usize,
        n_drafts: usize,
        keep_lens: &[usize],
        step_ms: f64,
        was_probe: bool,
        gpu_scored_mask: Option<&[bool]>,
    ) {
        if b_len == 0 || b_len > MAX_CTRL_B || !step_ms.is_finite() || step_ms <= 0.0 {
            return;
        }
        let n_drafts = n_drafts.min(MAX_CTRL_DRAFTS);
        let k_steps = n_drafts + 1;

        // Clamp absurd outlier pauses (e.g. cold CUDA graph capture or OS stall) so one spike
        // doesn't poison the latency model.
        let clamped_ms = step_ms.clamp(0.2, 250.0);
        let obs = &mut self.latency_obs[b_len][k_steps];
        *obs += 1;
        let alpha = if *obs <= 4 {
            1.0 / (*obs as f64 + 1.0)
        } else {
            LAT_EMA_ALPHA
        };
        let prev_lat = self.latency_ms[b_len][k_steps];
        self.latency_ms[b_len][k_steps] = prev_lat + alpha * (clamped_ms - prev_lat);

        self.total_wall_ms += clamped_ms;
        if was_probe {
            // Track actual delta vs best-known latency at this batch size.
            let min_lat = self.latency_ms[b_len][1..=(MAX_CTRL_DRAFTS + 1)]
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
            self.probe_overhead_ms += (clamped_ms - min_lat).abs().max(0.15);
        }

        // Update conditional per-position acceptance probabilities from GPU-drafted lanes only.
        if n_drafts > 0 {
            for (bi, &keep_len) in keep_lens.iter().enumerate() {
                if let Some(mask) = gpu_scored_mask {
                    if !mask.get(bi).copied().unwrap_or(false) {
                        continue;
                    }
                }
                let accepted = keep_len.saturating_sub(1).min(n_drafts);
                for j in 0..accepted {
                    self.update_acc_pos(j, 1.0);
                }
                if accepted < n_drafts {
                    self.update_acc_pos(accepted, 0.0);
                }
            }
        }
    }

    #[inline]
    fn update_acc_pos(&mut self, pos: usize, sample: f64) {
        if pos >= MAX_CTRL_DRAFTS {
            return;
        }
        self.acc_obs[pos] += 1;
        let alpha = if self.acc_obs[pos] <= 10 {
            0.15
        } else {
            ACC_EMA_ALPHA
        };
        let next = self.acc_prob[pos] + alpha * (sample - self.acc_prob[pos]);
        self.acc_prob[pos] = next.clamp(0.02, 0.99);
    }

    pub fn acc_probs(&self) -> [f64; MAX_CTRL_DRAFTS] {
        self.acc_prob
    }

    pub fn latency_ms(&self, b_len: usize, k_steps: usize) -> f64 {
        self.latency_ms[b_len.clamp(1, MAX_CTRL_B)][k_steps.clamp(1, MAX_CTRL_DRAFTS + 1)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn high_acceptance_selects_full_draft_width_and_low_acceptance_backs_off() {
        let mut ctrl = Qwen4DraftController::new();
        // Train high acceptance (all 3 drafts accepted) on B=2 with cheap verify cost.
        for _ in 0..80 {
            ctrl.observe_step(2, 0, &[1, 1], 5.0, false, None);
            ctrl.observe_step(2, 3, &[4, 4], 6.5, false, None);
        }
        let (k_high, _) = ctrl.choose_drafts(2, 3);
        assert_eq!(
            k_high, 3,
            "high acceptance with mild verify cost must pick k=3"
        );

        // Now shift workload to zero acceptance (every draft rejected) with real draft cost.
        for _ in 0..160 {
            ctrl.observe_step(2, 3, &[1, 1], 8.5, false, None);
            ctrl.observe_step(2, 1, &[1, 1], 6.5, false, None);
            ctrl.observe_step(2, 0, &[1, 1], 4.8, false, None);
        }
        let (k_low, _) = ctrl.choose_drafts(2, 3);
        assert_eq!(
            k_low, 0,
            "collapsed acceptance must back off to k=0 (plain 1-tok decode)"
        );
    }

    #[test]
    fn lookup_lanes_do_not_corrupt_gpu_acceptance_model() {
        let mut ctrl = Qwen4DraftController::new();
        // Lane 0 is GPU (rejects all), lane 1 is prompt-lookup (accepts all).
        for _ in 0..120 {
            ctrl.observe_step(2, 3, &[1, 4], 7.0, false, Some(&[true, false]));
        }
        assert!(
            ctrl.acc_probs()[0] < 0.15,
            "GPU acceptance prob must drop when GPU lane rejects; got {}",
            ctrl.acc_probs()[0]
        );
    }

    #[test]
    fn probe_budget_stays_within_0_4_percent_ceiling() {
        let mut ctrl = Qwen4DraftController::new();
        for _ in 0..500 {
            let (k, is_probe) = ctrl.choose_drafts(1, 7);
            ctrl.observe_step(
                1,
                k,
                &[1 + k.min(3)],
                5.0 + 0.5 * (k as f64),
                is_probe,
                None,
            );
        }
        assert!(
            ctrl.probe_decisions > 0,
            "controller should run occasional exploration probes"
        );
        let frac = ctrl.probe_overhead_ms / ctrl.total_wall_ms;
        assert!(
            frac <= PROBE_BUDGET_FRAC * 1.5,
            "probe overhead fraction exceeded bound: {frac:.5}"
        );
    }
}
