//! Level 2: Loop-Pass Contraction / Divergence Probe & Structured Pass-Boundary Handoff.
//!
//! Exploits the fact that BOTH Inkling (`[6,18)x3`) and Looped Qwen4 (`[16,24)x2`) are recurrent
//! depth-looped models: if `delta_loop = ||h^(p) - h^(p-1)|| / (||h^(p-1)|| + eps)` fails to contract,
//! the driver emits a typed JSON handoff packet to Motor B rather than burning extra loop passes blindly.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HandoffPacket {
    pub goal: String,
    pub partial_state: String,
    pub verified_facts: Vec<String>,
    pub open_subquestion: String,
    pub budget_tokens: usize,
    pub target_passes: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HandoffResponse {
    pub verified_lemma: String,
    pub confidence: f32,
    pub tokens_used: usize,
    pub loop_passes_used: usize,
}

#[derive(Debug, Clone)]
pub struct LoopDivergenceProbe {
    pub div_threshold: f32,
    pub consecutive_required: usize,
    consecutive_hits: usize,
}

impl Default for LoopDivergenceProbe {
    fn default() -> Self {
        Self {
            div_threshold: 0.32,
            consecutive_required: 3,
            consecutive_hits: 0,
        }
    }
}

impl LoopDivergenceProbe {
    /// Relative L2 pass-to-pass change `delta_loop = ||h_p - h_{p-1}||_2 / (||h_{p-1}||_2 + eps)`.
    /// Returns `f32::NAN` on mismatched/empty slice lengths or non-finite inputs rather than
    /// silently truncating via `.min()`.
    pub fn relative_divergence(h_prev: &[f32], h_curr: &[f32]) -> f32 {
        if h_prev.len() != h_curr.len() || h_prev.is_empty() {
            return f32::NAN;
        }
        let mut diff_sq = 0.0f64;
        let mut prev_sq = 0.0f64;
        for (&p, &c) in h_prev.iter().zip(h_curr.iter()) {
            if !p.is_finite() || !c.is_finite() {
                return f32::NAN;
            }
            let d = (c - p) as f64;
            let pf = p as f64;
            diff_sq += d * d;
            prev_sq += pf * pf;
        }
        let delta = (diff_sq.sqrt() / (prev_sq.sqrt() + 1e-6)) as f32;
        if delta.is_finite() {
            delta
        } else {
            f32::NAN
        }
    }

    /// Returns `(delta_loop, should_handoff)` after observing a pass boundary.
    /// Non-finite divergence (e.g. NaN hidden state or mismatched lengths) fails safe by
    /// incrementing `consecutive_hits` rather than resetting it to 0.
    pub fn observe(&mut self, h_prev: &[f32], h_curr: &[f32]) -> (f32, bool) {
        let delta = Self::relative_divergence(h_prev, h_curr);
        if !delta.is_finite() || delta > self.div_threshold {
            self.consecutive_hits += 1;
        } else {
            self.consecutive_hits = 0;
        }
        let trigger = self.consecutive_hits >= self.consecutive_required.max(1);
        if trigger {
            self.consecutive_hits = 0;
        }
        (delta, trigger)
    }

    /// Format a compact, deterministic system+user prompt for Motor B from a `HandoffPacket`.
    pub fn render_callee_prompt(pkt: &HandoffPacket) -> String {
        let mut s = String::new();
        s.push_str("Solve the focused subquestion concisely and return only the verified result/lemma.\n");
        s.push_str("Goal: ");
        s.push_str(&pkt.goal);
        s.push('\n');
        if !pkt.verified_facts.is_empty() {
            s.push_str("Verified facts:\n");
            for f in &pkt.verified_facts {
                s.push_str("- ");
                s.push_str(f);
                s.push('\n');
            }
        }
        if !pkt.partial_state.is_empty() {
            s.push_str("Partial state: ");
            s.push_str(&pkt.partial_state);
            s.push('\n');
        }
        s.push_str("Subquestion: ");
        s.push_str(&pkt.open_subquestion);
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loop_probe_triggers_only_on_sustained_non_contraction() {
        let mut probe = LoopDivergenceProbe {
            div_threshold: 0.25,
            consecutive_required: 2,
            consecutive_hits: 0,
        };
        let a = vec![1.0f32; 16];
        let b_close = vec![1.05f32; 16];
        let b_far = vec![1.5f32; 16];
        assert!(!probe.observe(&a, &b_close).1);
        assert!(!probe.observe(&a, &b_far).1); // 1st hit
        assert!(probe.observe(&a, &b_far).1);  // 2nd consecutive hit -> handoff!
        assert!(!probe.observe(&a, &b_far).1); // reset after trigger
    }

    #[test]
    fn mismatched_lengths_and_nan_fail_safe_without_resetting_hits() {
        let a = vec![1.0f32; 8];
        let b_short = vec![1.0f32; 4];
        assert!(LoopDivergenceProbe::relative_divergence(&a, &b_short).is_nan());
        assert!(LoopDivergenceProbe::relative_divergence(&[], &[]).is_nan());

        let mut probe = LoopDivergenceProbe {
            div_threshold: 0.25,
            consecutive_required: 2,
            consecutive_hits: 0,
        };
        let b_far = vec![1.5f32; 8];
        let b_nan = vec![f32::NAN; 8];
        let (_, t1) = probe.observe(&a, &b_far);
        assert!(!t1);
        // A NaN hidden state must NOT reset consecutive_hits; it counts as a divergence hit.
        let (d2, t2) = probe.observe(&a, &b_nan);
        assert!(d2.is_nan());
        assert!(t2, "NaN observation must fail safe and complete trigger");
    }
}
