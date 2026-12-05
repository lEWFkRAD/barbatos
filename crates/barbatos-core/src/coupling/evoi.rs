//! Level 1A: Expected Value of Information (EVOI) Optimal Stopping with Schmitt-trigger hysteresis.
//!
//! Decides at each driver decode step whether to stay on Motor A (zero Motor B cost, ~85-92% of
//! tokens), invoke `<8 µs` Byte-Trie KL-Barycenter, or pause for `motor_consult` / `motor_delegate`.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvoiAction {
    None,
    ByteBarycenter,
    MotorConsult,
    MotorDelegate,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvoiConfig {
    /// Epistemic uncertainty weights (`w_entropy + w_margin + w_loop_div == 1.0`).
    pub w_entropy: f32,
    pub w_margin: f32,
    pub w_loop_div: f32,
    /// Normalized task value V_task and latency penalty lambda_lat (per ms).
    pub v_task: f32,
    pub lambda_lat: f32,
    /// Schmitt-trigger hysteresis thresholds (theta_lo < theta_hi).
    pub theta_hi: f32,
    pub theta_lo: f32,
    /// Minimum driver tokens between heavyweight (`consult`/`delegate`) calls.
    pub cooldown_tokens: usize,
    /// Estimated marginal latencies (ms).
    pub tau_byte_ms: f32,
    pub tau_consult_ms: f32,
    pub tau_delegate_ms: f32,
}

impl Default for EvoiConfig {
    fn default() -> Self {
        Self {
            w_entropy: 0.45,
            w_margin: 0.35,
            w_loop_div: 0.20,
            v_task: 1.0,
            lambda_lat: 0.0004,
            theta_hi: 0.42,
            theta_lo: 0.26,
            cooldown_tokens: 16,
            tau_byte_ms: 4.0,
            tau_consult_ms: 180.0,
            tau_delegate_ms: 900.0,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct EvoiState {
    pub active_barycenter: bool,
    pub cooldown_remaining: usize,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct EvoiDecision {
    pub action: EvoiAction,
    pub uncertainty: f32,
    pub expected_net_value: f32,
    pub entropy_norm: f32,
    pub margin_inv: f32,
    pub loop_div_norm: f32,
}

impl EvoiState {
    /// Evaluate EVOI optimal stopping at decode step `t` in `<50 ns` (zero heap allocations).
    #[inline]
    pub fn step(
        &mut self,
        cfg: &EvoiConfig,
        entropy: f32,
        top_k: usize,
        top2_margin: f32,
        loop_js_div: f32,
    ) -> EvoiDecision {
        let log_k = (top_k.max(2) as f32).ln();
        let entropy_norm = (entropy / log_k).clamp(0.0, 1.0);
        let margin_inv = (1.0 - top2_margin).clamp(0.0, 1.0);
        let loop_div_norm = (loop_js_div / std::f32::consts::LN_2).clamp(0.0, 1.0);

        let base_w = (cfg.w_entropy + cfg.w_margin).max(1e-6);
        let u_base = ((cfg.w_entropy * entropy_norm + cfg.w_margin * margin_inv) / base_w)
            .clamp(0.0, 1.0);
        // Continuous, monotone boost from loop divergence (zero discontinuity at loop_js_div == 0.0)
        let u = (u_base + cfg.w_loop_div * (1.0 - u_base) * loop_div_norm).clamp(0.0, 1.0);

        if self.cooldown_remaining > 0 {
            self.cooldown_remaining -= 1;
        }

        // Schmitt-trigger hysteresis prevents rapid flapping near the boundary
        if !self.active_barycenter && u >= cfg.theta_hi {
            self.active_barycenter = true;
        } else if self.active_barycenter && u <= cfg.theta_lo {
            self.active_barycenter = false;
        }

        // Expected accuracy gain Delta P(correct | a, u) modeled as convex lift in u.
        // Calibrated so ByteBarycenter (mid-u), MotorConsult (high-u), and MotorDelegate (extreme-u)
        // are all strictly reachable under default latency penalties.
        let ev_byte = (0.18 * u * u) * cfg.v_task - cfg.lambda_lat * cfg.tau_byte_ms;
        let ev_consult = (0.45 * u * u * u) * cfg.v_task - cfg.lambda_lat * cfg.tau_consult_ms;
        let ev_delegate = (0.90 * u * u * u * u) * cfg.v_task - cfg.lambda_lat * cfg.tau_delegate_ms;

        let mut best_action = EvoiAction::None;
        let mut best_ev = 0.0f32;

        if self.active_barycenter && ev_byte > best_ev {
            best_action = EvoiAction::ByteBarycenter;
            best_ev = ev_byte;
        }
        if self.cooldown_remaining == 0 && u >= cfg.theta_hi {
            if ev_consult > best_ev && u >= 0.72 {
                best_action = EvoiAction::MotorConsult;
                best_ev = ev_consult;
            }
            if ev_delegate > best_ev && u >= 0.86 {
                best_action = EvoiAction::MotorDelegate;
                best_ev = ev_delegate;
            }
        }

        if matches!(best_action, EvoiAction::MotorConsult | EvoiAction::MotorDelegate) {
            self.cooldown_remaining = cfg.cooldown_tokens;
        }

        EvoiDecision {
            action: best_action,
            uncertainty: u,
            expected_net_value: best_ev,
            entropy_norm,
            margin_inv,
            loop_div_norm,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn confident_tokens_cost_zero_motor_b() {
        let cfg = EvoiConfig::default();
        let mut st = EvoiState::default();
        let d = st.step(&cfg, 0.05, 64, 0.96, 0.01);
        assert_eq!(d.action, EvoiAction::None);
        assert!(d.uncertainty < cfg.theta_lo);
    }

    #[test]
    fn hysteresis_and_cooldown_prevent_thrashing() {
        let cfg = EvoiConfig::default();
        let mut st = EvoiState::default();
        // Enter active zone above theta_hi
        let d1 = st.step(&cfg, 2.8, 64, 0.15, 0.35);
        assert_ne!(d1.action, EvoiAction::None);
        assert!(st.active_barycenter);
        // Stay active in deadband (theta_lo < u < theta_hi)
        let d2 = st.step(&cfg, 0.9, 64, 0.55, 0.15);
        assert!(d2.uncertainty > cfg.theta_lo && d2.uncertainty < cfg.theta_hi, "u={}", d2.uncertainty);
        assert_eq!(d2.action, EvoiAction::ByteBarycenter);
        // Drop below theta_lo -> cleanly exits
        let d3 = st.step(&cfg, 0.2, 64, 0.90, 0.02);
        assert_eq!(d3.action, EvoiAction::None);
        assert!(!st.active_barycenter);
    }

    #[test]
    fn high_uncertainty_triggers_consult_then_respects_cooldown() {
        let cfg = EvoiConfig::default();
        let mut st = EvoiState::default();
        let d1 = st.step(&cfg, 3.6, 64, 0.04, 0.55);
        assert!(matches!(d1.action, EvoiAction::MotorConsult | EvoiAction::MotorDelegate));
        assert_eq!(st.cooldown_remaining, cfg.cooldown_tokens);
        // Next step cannot re-trigger consult/delegate while cooling down
        let d2 = st.step(&cfg, 3.6, 64, 0.04, 0.55);
        assert_eq!(d2.action, EvoiAction::ByteBarycenter);
    }

    #[test]
    fn loop_js_div_is_continuous_at_zero_and_all_actions_are_reachable() {
        let cfg = EvoiConfig::default();
        let mut s0 = EvoiState::default();
        let mut s1 = EvoiState::default();
        let d0 = s0.step(&cfg, 2.0, 64, 0.30, 0.0);
        let d1 = s1.step(&cfg, 2.0, 64, 0.30, 1e-7);
        assert!(
            (d0.uncertainty - d1.uncertainty).abs() < 1e-5,
            "discontinuity at loop_js_div=0: u0={} vs u1={}",
            d0.uncertainty,
            d1.uncertainty
        );

        // Verify all 3 escalation actions are strictly reachable under default config
        let mut sb = EvoiState::default();
        assert_eq!(sb.step(&cfg, 2.0, 64, 0.45, 0.0).action, EvoiAction::ByteBarycenter);
        let mut sc = EvoiState::default();
        assert_eq!(sc.step(&cfg, 3.2, 64, 0.15, 0.0).action, EvoiAction::MotorConsult);
        let mut sd = EvoiState::default();
        assert_eq!(sd.step(&cfg, 4.1, 64, 0.01, 0.65).action, EvoiAction::MotorDelegate);
    }
}
