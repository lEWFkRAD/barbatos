//! Level 1A: Expected Value of Information (EVOI) Optimal Stopping with Schmitt-trigger hysteresis.
//!
//! Decides at each driver decode step whether to stay on Motor A (zero Motor B cost, ~85-92% of
//! tokens), invoke `<8 µs` Byte-Trie KL-Barycenter, or pause for `motor_consult` / `motor_delegate`.

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

fn default_lift_byte() -> f32 {
    0.18
}
fn default_lift_consult() -> f32 {
    0.45
}
fn default_lift_delegate() -> f32 {
    0.90
}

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
    /// Epistemic uncertainty weights (`w_entropy + w_margin + w_loop_div > 0`, normalized in `step`).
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
    /// Calibrated accuracy-lift priors modeling `Delta P(correct | a, u)` as convex polynomials
    /// in uncertainty `u` (`lift_byte * u^2`, `lift_consult * u^3`, `lift_delegate * u^4`).
    /// Under default `v_task`/`lambda_lat`, pure EVOI argmax naturally separates
    /// `ByteBarycenter` (mid-`u`), `MotorConsult` (high-`u`), and `MotorDelegate` (extreme-`u`).
    #[serde(default = "default_lift_byte")]
    pub lift_byte: f32,
    #[serde(default = "default_lift_consult")]
    pub lift_consult: f32,
    #[serde(default = "default_lift_delegate")]
    pub lift_delegate: f32,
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
            lift_byte: default_lift_byte(),
            lift_consult: default_lift_consult(),
            lift_delegate: default_lift_delegate(),
        }
    }
}

impl EvoiConfig {
    /// Validate configuration invariants: `0 <= theta_lo < theta_hi <= 1`, finite non-negative
    /// weights with positive sum, positive finite `v_task`, and finite non-negative latency/lift priors.
    pub fn validate(&self) -> Result<()> {
        if !self.theta_lo.is_finite()
            || !self.theta_hi.is_finite()
            || self.theta_lo < 0.0
            || self.theta_hi > 1.0
            || self.theta_lo >= self.theta_hi
        {
            bail!(
                "invalid Schmitt-trigger thresholds: theta_lo={}, theta_hi={} (require 0 <= theta_lo < theta_hi <= 1)",
                self.theta_lo,
                self.theta_hi
            );
        }
        for (name, w) in [
            ("w_entropy", self.w_entropy),
            ("w_margin", self.w_margin),
            ("w_loop_div", self.w_loop_div),
        ] {
            if !w.is_finite() || w < 0.0 {
                bail!("invalid uncertainty weight {name}={w} (must be finite and >= 0)");
            }
        }
        let weight_sum = self.w_entropy + self.w_margin + self.w_loop_div;
        if !weight_sum.is_finite() || weight_sum <= 0.0 {
            bail!("uncertainty weights must have a finite positive sum, got {weight_sum}");
        }
        if !self.v_task.is_finite() || self.v_task <= 0.0 {
            bail!("invalid v_task={} (must be finite and > 0)", self.v_task);
        }
        for (name, val) in [
            ("lambda_lat", self.lambda_lat),
            ("tau_byte_ms", self.tau_byte_ms),
            ("tau_consult_ms", self.tau_consult_ms),
            ("tau_delegate_ms", self.tau_delegate_ms),
            ("lift_byte", self.lift_byte),
            ("lift_consult", self.lift_consult),
            ("lift_delegate", self.lift_delegate),
        ] {
            if !val.is_finite() || val < 0.0 {
                bail!("invalid EVOI parameter {name}={val} (must be finite and >= 0)");
            }
        }
        Ok(())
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
        let any_non_finite =
            !entropy.is_finite() || !top2_margin.is_finite() || !loop_js_div.is_finite();
        let log_k = (top_k.max(2) as f32).ln();
        let entropy_norm = if entropy.is_finite() {
            (entropy / log_k).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let margin_inv = if top2_margin.is_finite() {
            (1.0 - top2_margin).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let loop_div_norm = if loop_js_div.is_finite() {
            (loop_js_div / std::f32::consts::LN_2).clamp(0.0, 1.0)
        } else {
            1.0
        };

        // Fail-safe to u = 1.0 on any non-finite signal so NaN/Inf never silently disables coupling.
        // Otherwise use the normalized linear weighted sum per DUAL-MOTOR-SPEC.md.
        let u = if any_non_finite {
            1.0
        } else {
            let weight_sum = cfg.w_entropy + cfg.w_margin + cfg.w_loop_div;
            if !weight_sum.is_finite() {
                1.0
            } else if weight_sum <= 0.0 {
                ((entropy_norm + margin_inv + loop_div_norm) / 3.0).clamp(0.0, 1.0)
            } else {
                ((cfg.w_entropy * entropy_norm
                    + cfg.w_margin * margin_inv
                    + cfg.w_loop_div * loop_div_norm)
                    / weight_sum)
                    .clamp(0.0, 1.0)
            }
        };

        // Check cooldown BEFORE decrementing so `cooldown_tokens = N` blocks exactly `N` steps.
        let can_heavyweight = self.cooldown_remaining == 0;
        if self.cooldown_remaining > 0 {
            self.cooldown_remaining -= 1;
        }

        // Schmitt-trigger hysteresis prevents rapid flapping near the boundary
        if !self.active_barycenter && u >= cfg.theta_hi {
            self.active_barycenter = true;
        } else if self.active_barycenter && u <= cfg.theta_lo {
            self.active_barycenter = false;
        }

        // Expected accuracy gain Delta P(correct | a, u) governed by calibrated lift priors in `EvoiConfig`.
        let u2 = u * u;
        let u3 = u2 * u;
        let u4 = u2 * u2;
        let ev_byte = (cfg.lift_byte * u2) * cfg.v_task - cfg.lambda_lat * cfg.tau_byte_ms;
        let ev_consult = (cfg.lift_consult * u3) * cfg.v_task - cfg.lambda_lat * cfg.tau_consult_ms;
        let ev_delegate =
            (cfg.lift_delegate * u4) * cfg.v_task - cfg.lambda_lat * cfg.tau_delegate_ms;

        let mut best_action = EvoiAction::None;
        let mut best_ev = 0.0f32;

        if self.active_barycenter && ev_byte > best_ev {
            best_action = EvoiAction::ByteBarycenter;
            best_ev = ev_byte;
        }
        if can_heavyweight && u >= cfg.theta_hi {
            if ev_consult > best_ev {
                best_action = EvoiAction::MotorConsult;
                best_ev = ev_consult;
            }
            if ev_delegate > best_ev {
                best_action = EvoiAction::MotorDelegate;
                best_ev = ev_delegate;
            }
        }

        if matches!(
            best_action,
            EvoiAction::MotorConsult | EvoiAction::MotorDelegate
        ) {
            self.cooldown_remaining = cfg.cooldown_tokens;
            // Heavyweight intervention resolves the step; clear barycenter latch so subsequent
            // deadband tokens (theta_lo < u < theta_hi) are not trapped in ByteBarycenter.
            self.active_barycenter = false;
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
        // Enter active zone above theta_hi (u ~= 0.70 -> ByteBarycenter)
        let d1 = st.step(&cfg, 2.8, 64, 0.15, 0.35);
        assert_eq!(d1.action, EvoiAction::ByteBarycenter);
        assert!(st.active_barycenter);
        // Stay active in deadband (theta_lo < u < theta_hi)
        let d2 = st.step(&cfg, 0.9, 64, 0.55, 0.15);
        assert!(
            d2.uncertainty > cfg.theta_lo && d2.uncertainty < cfg.theta_hi,
            "u={}",
            d2.uncertainty
        );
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
        assert!(matches!(
            d1.action,
            EvoiAction::MotorConsult | EvoiAction::MotorDelegate
        ));
        assert_eq!(st.cooldown_remaining, cfg.cooldown_tokens);
        assert!(!st.active_barycenter);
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
        assert_eq!(
            sb.step(&cfg, 2.4, 64, 0.35, 0.0).action,
            EvoiAction::ByteBarycenter
        );
        let mut sc = EvoiState::default();
        assert_eq!(
            sc.step(&cfg, 3.8, 64, 0.05, 0.0).action,
            EvoiAction::MotorConsult
        );
        let mut sd = EvoiState::default();
        assert_eq!(
            sd.step(&cfg, 4.1, 64, 0.01, 0.65).action,
            EvoiAction::MotorDelegate
        );
    }

    #[test]
    fn nan_and_non_finite_inputs_fail_safe_to_max_uncertainty() {
        let cfg = EvoiConfig::default();
        for (ent, mar, div) in [
            (f32::NAN, 0.99, 0.0),
            (0.01, f32::NAN, 0.0),
            (0.01, 0.99, f32::NAN),
            (f32::INFINITY, 0.99, 0.0),
            (0.01, f32::NEG_INFINITY, 0.0),
        ] {
            let mut st = EvoiState::default();
            let d = st.step(&cfg, ent, 64, mar, div);
            assert_eq!(
                d.uncertainty, 1.0,
                "expected fail-safe u=1.0 for ({ent}, {mar}, {div})"
            );
            assert_eq!(
                d.action,
                EvoiAction::MotorDelegate,
                "non-finite inputs must never silently degrade to None"
            );
        }
    }

    #[test]
    fn cooldown_enforces_exact_n_steps_and_resets_barycenter_for_deadband() {
        let cfg = EvoiConfig {
            cooldown_tokens: 3,
            ..EvoiConfig::default()
        };
        let mut st = EvoiState::default();

        // Trigger heavyweight action on step 0 -> resets active_barycenter and sets cooldown = 3
        let d0 = st.step(&cfg, 3.6, 64, 0.04, 0.55);
        assert_eq!(d0.action, EvoiAction::MotorConsult);
        assert_eq!(st.cooldown_remaining, 3);
        assert!(!st.active_barycenter);

        // Cooldown step 1: deadband token (theta_lo < u < theta_hi) must NOT be trapped in ByteBarycenter
        let d1 = st.step(&cfg, 0.9, 64, 0.55, 0.15);
        assert!(d1.uncertainty > cfg.theta_lo && d1.uncertainty < cfg.theta_hi);
        assert_eq!(d1.action, EvoiAction::None);
        assert_eq!(st.cooldown_remaining, 2);

        // Cooldown steps 2 and 3: even high uncertainty must still be blocked from heavyweight
        let d2 = st.step(&cfg, 3.6, 64, 0.04, 0.55);
        assert_eq!(d2.action, EvoiAction::ByteBarycenter);
        assert_eq!(st.cooldown_remaining, 1);

        let d3 = st.step(&cfg, 3.6, 64, 0.04, 0.55);
        assert_eq!(d3.action, EvoiAction::ByteBarycenter);
        assert_eq!(st.cooldown_remaining, 0);

        // Step 4 (after exactly 3 cooldown steps): heavyweight is allowed again
        let d4 = st.step(&cfg, 3.6, 64, 0.04, 0.55);
        assert_eq!(d4.action, EvoiAction::MotorConsult);
        assert_eq!(st.cooldown_remaining, 3);
    }

    #[test]
    fn evoi_config_validate_checks_invariants() {
        assert!(EvoiConfig::default().validate().is_ok());

        let bad_thresh = EvoiConfig {
            theta_lo: 0.5,
            theta_hi: 0.5,
            ..EvoiConfig::default()
        };
        assert!(bad_thresh.validate().is_err());

        let bad_weight_neg = EvoiConfig {
            w_entropy: -0.1,
            ..EvoiConfig::default()
        };
        assert!(bad_weight_neg.validate().is_err());

        let bad_weight_zero = EvoiConfig {
            w_entropy: 0.0,
            w_margin: 0.0,
            w_loop_div: 0.0,
            ..EvoiConfig::default()
        };
        assert!(bad_weight_zero.validate().is_err());

        let bad_vtask = EvoiConfig {
            v_task: 0.0,
            ..EvoiConfig::default()
        };
        assert!(bad_vtask.validate().is_err());

        let nan_vtask = EvoiConfig {
            v_task: f32::NAN,
            ..EvoiConfig::default()
        };
        assert!(nan_vtask.validate().is_err());
    }
}
