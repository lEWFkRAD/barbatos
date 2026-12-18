//! Exact Leviathan et al. speculative rejection sampling (`temp > 0`) for Qwen4 DFlash2 & Prompt-Lookup.
//!
//! For `temperature <= 0.0` (greedy), `speculative.rs` preserves the exact bit-identical greedy fast path.
//! For `temperature > 0.0`, when `BARBATOS_QWEN4_SPEC_REJECTION` is enabled (default `1`), each
//! drafted position carries a valid discrete probability distribution `q_i` summing to 1 over at most
//! 16 candidate tokens (`DraftTokenDist`, 128 B/position):
//! - DFlash2: temperature/top-k/top-p/min-p softmax over DFlash2's top-16 bilinear-scored candidates.
//! - Prompt-Lookup: exact 1-hot distribution `q_i(d_i) = 1.0`.
//!
//! On target verification against full-vocab penalized distribution `p_i`:
//! - Accept `d_i` with probability `min(1, p_i(d_i) / q_i(d_i))`.
//! - On first rejection at position `i`, draw the replacement token from the exact normalized
//!   residual `r_i(x) = max(0, p_i(x) - q_i(x)) / Z_i`.
//! - If all valid drafts accept, draw the bonus token directly from `p_{valid_drafts}`.
//!
//! Because `q_i` is a valid probability distribution over the vocabulary and `d_i ~ q_i`,
//! `Pr[output_i = x] = min(p_i(x), q_i(x)) + max(0, p_i(x) - q_i(x)) = p_i(x)` holds identically
//! for every token `x` in the full 248,320 vocabulary.

use super::sampling::Qwen4SamplingParams;

/// Maximum support size of a DFlash2 draft distribution (`QDF2_TOPK = 16`).
pub const DRAFT_DIST_TOPK: usize = 16;

/// Runtime toggle for exact speculative rejection sampling (`BARBATOS_QWEN4_SPEC_REJECTION`, default `1`).
/// Set to `0` (or `false`/`off`) to restore the legacy exact-match fallback for `temp > 0`.
pub(crate) fn spec_rejection_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("BARBATOS_QWEN4_SPEC_REJECTION")
            .map(|v| {
                let s = v.trim();
                s != "0" && !s.eq_ignore_ascii_case("false") && !s.eq_ignore_ascii_case("off")
            })
            .unwrap_or(true)
    })
}

/// Compact 16-entry discrete draft distribution `q_i` (128 bytes) summing to 1.0.
#[derive(Debug, Clone, Copy)]
pub struct DraftTokenDist {
    /// Vocabulary token IDs (`-1` marks unused slots).
    pub ids: [i32; DRAFT_DIST_TOPK],
    /// Non-negative probabilities summing to 1.0 over active slots (`ids[j] >= 0`).
    pub probs: [f32; DRAFT_DIST_TOPK],
}

impl Default for DraftTokenDist {
    fn default() -> Self {
        Self {
            ids: [-1; DRAFT_DIST_TOPK],
            probs: [0.0; DRAFT_DIST_TOPK],
        }
    }
}

impl DraftTokenDist {
    /// Exact 1-hot distribution `q(tok) = 1.0` (used for deterministic prompt-lookup drafts and greedy lanes).
    #[inline]
    pub fn one_hot(tok: u32) -> Self {
        let mut d = Self::default();
        d.ids[0] = tok as i32;
        d.probs[0] = 1.0;
        d
    }

    /// Look up `q(tok)` in O(16).
    #[inline]
    pub fn prob_of(&self, tok: u32) -> f64 {
        let tid = tok as i32;
        let mut acc = 0.0f64;
        for j in 0..DRAFT_DIST_TOPK {
            if self.ids[j] == tid && self.probs[j] > 0.0 {
                acc += self.probs[j] as f64;
            }
        }
        acc
    }

    /// Construct a valid normalized top-16 draft distribution `q` from raw candidate logits
    /// (with optional softcap + target sampling parameters) and sample `d ~ q`.
    /// Mirrors `qdf2_select_sampled_kernel` in `cuda/src/qwen4_dflash2.cu`.
    pub fn sample_from_top16_logits(
        cand_ids: &[i32; DRAFT_DIST_TOPK],
        cand_logits: &[f32; DRAFT_DIST_TOPK],
        cap: f32,
        sampling: Qwen4SamplingParams,
        seed: u64,
    ) -> (u32, Self) {
        #[inline]
        fn softcap(v: f32, cap: f32) -> f32 {
            if cap > 0.0 {
                cap * (v / cap).tanh()
            } else {
                v
            }
        }
        #[inline]
        fn better(a: f32, ia: i32, b: f32, ib: i32) -> bool {
            a > b || (a == b && ia < ib)
        }

        let mut items: Vec<(i32, f32)> = Vec::with_capacity(DRAFT_DIST_TOPK);
        for w in 0..DRAFT_DIST_TOPK {
            let id = cand_ids[w];
            if id >= 0 && id != 0x7fff_ffff {
                items.push((id, softcap(cand_logits[w], cap)));
            }
        }
        if items.is_empty() {
            return (0, Self::one_hot(0));
        }
        items.sort_by(|&(ia, va), &(ib, vb)| {
            if better(va, ia, vb, ib) {
                std::cmp::Ordering::Less
            } else if ia == ib && va == vb {
                std::cmp::Ordering::Equal
            } else {
                std::cmp::Ordering::Greater
            }
        });

        if sampling.temperature <= 0.0 {
            let best = items[0].0.max(0) as u32;
            return (best, Self::one_hot(best));
        }

        let inv_temp = 1.0f32 / sampling.temperature;
        let min_p = sampling.min_p.clamp(0.0, 1.0);
        let top_p = sampling.top_p.clamp(0.0, 1.0);
        let top_k = sampling.top_k.max(0) as usize;
        let max_l = items[0].1;
        let min_p_thresh = if min_p >= 1.0 {
            max_l
        } else if min_p > 0.0 {
            max_l + min_p.ln() / inv_temp
        } else {
            f32::NEG_INFINITY
        };
        let k_cap = if top_k > 0 {
            top_k.min(items.len())
        } else {
            items.len()
        };

        let mut w_arr = [0.0f64; DRAFT_DIST_TOPK];
        let mut w_sum = 0.0f64;
        let mut k_filt = 0usize;
        for j in 0..k_cap {
            if j > 0 && items[j].1 < min_p_thresh {
                break;
            }
            let wj = if items[j].1 > -1e30 {
                (((items[j].1 - max_l) as f64) * (inv_temp as f64)).exp()
            } else {
                0.0
            };
            w_arr[j] = wj;
            w_sum += wj;
            k_filt = j + 1;
        }
        if w_sum <= 0.0 {
            let best = items[0].0.max(0) as u32;
            return (best, Self::one_hot(best));
        }

        let mut n_keep = k_filt;
        if top_p > 0.0 && top_p < 1.0 {
            let inv_s = 1.0 / w_sum;
            let mut cum = 0.0f64;
            n_keep = 1;
            for (j, &w) in w_arr.iter().enumerate().take(k_filt) {
                cum += w * inv_s;
                n_keep = j + 1;
                if cum >= top_p as f64 {
                    break;
                }
            }
        }
        let keep_sum: f64 = w_arr[..n_keep].iter().sum();
        let inv_keep = if keep_sum > 0.0 { 1.0 / keep_sum } else { 0.0 };

        let mut dist = Self::default();
        for j in 0..n_keep {
            dist.ids[j] = items[j].0;
            dist.probs[j] = (w_arr[j] * inv_keep) as f32;
        }

        let u = u01_from_u64(seed);
        let mut acc = 0.0f64;
        let mut chosen_j = n_keep - 1;
        for (j, &p) in dist.probs.iter().enumerate().take(n_keep) {
            acc += p as f64;
            if u < acc {
                chosen_j = j;
                break;
            }
        }
        (items[chosen_j].0.max(0) as u32, dist)
    }
}

/// Deterministic 53-bit uniform draw in `[0, 1)` from a 64-bit SplitMix64 seed.
#[inline]
pub(crate) fn u01_from_u64(seed: u64) -> f64 {
    let mut z = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    ((z >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0)
}

/// Compute the exact target sampling distribution `p(x)` from full-vocab penalized logits,
/// matching `barbatos_sample_topkp_f32` and `barbatos_spec_reject_verify_f32` for both
/// `eff_k > 0` (`top_k <= 64` or `top_p < 1.0`) and `eff_k == 0` (pure `temp + min_p`).
pub(crate) fn target_distribution_from_logits(
    logits: &[f32],
    sampling: Qwen4SamplingParams,
) -> Vec<(u32, f64)> {
    assert!(!logits.is_empty(), "empty logits");
    let mut best_v = f32::NEG_INFINITY;
    let mut best_i = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v || (v == best_v && i < best_i) {
            best_v = v;
            best_i = i;
        }
    }
    if sampling.temperature <= 0.0 {
        return vec![(best_i as u32, 1.0)];
    }

    let inv_temp = 1.0f32 / sampling.temperature;
    let min_p = sampling.min_p.clamp(0.0, 1.0);
    let top_p = sampling.top_p.clamp(0.0, 1.0);
    let top_k = sampling.top_k.max(0);
    let eff_k: usize = if top_k > 0 {
        (top_k as usize).min(64)
    } else if top_p > 0.0 && top_p < 1.0 {
        64
    } else {
        0
    };
    let min_p_thresh = if min_p >= 1.0 {
        best_v
    } else if min_p > 0.0 {
        best_v + min_p.ln() / inv_temp
    } else {
        f32::NEG_INFINITY
    };

    if eff_k == 0 {
        let mut entries: Vec<(u32, f64)> = Vec::new();
        let mut z = 0.0f64;
        for (i, &lv) in logits.iter().enumerate() {
            if lv >= min_p_thresh && lv > -1e30 {
                let w = (((lv - best_v) as f64) * (inv_temp as f64)).exp();
                entries.push((i as u32, w));
                z += w;
            }
        }
        if z <= 0.0 {
            return vec![(best_i as u32, 1.0)];
        }
        let inv_z = 1.0 / z;
        for (_, w) in &mut entries {
            *w *= inv_z;
        }
        return entries;
    }

    let mut cands: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .filter(|&(_, &lv)| lv >= min_p_thresh)
        .map(|(i, &lv)| (i as u32, lv))
        .collect();
    cands.sort_by(|&(ia, va), &(ib, vb)| {
        vb.total_cmp(&va).then_with(|| ia.cmp(&ib))
    });
    cands.truncate(eff_k);
    if cands.is_empty() {
        return vec![(best_i as u32, 1.0)];
    }

    let mut probs: Vec<(u32, f64)> = Vec::with_capacity(cands.len());
    let mut p_sum = 0.0f64;
    for &(id, lv) in &cands {
        let w = if lv > -1e30 {
            (((lv - best_v) as f64) * (inv_temp as f64)).exp()
        } else {
            0.0
        };
        probs.push((id, w));
        p_sum += w;
    }
    if p_sum <= 0.0 {
        return vec![(best_i as u32, 1.0)];
    }
    let mut n_keep = probs.len();
    if top_p > 0.0 && top_p < 1.0 {
        let inv_s = 1.0 / p_sum;
        let mut cum = 0.0f64;
        n_keep = 1;
        for (j, &(_, w)) in probs.iter().enumerate() {
            cum += w * inv_s;
            n_keep = j + 1;
            if cum >= top_p as f64 {
                break;
            }
        }
    }
    probs.truncate(n_keep);
    let keep_sum: f64 = probs.iter().map(|&(_, w)| w).sum();
    let inv_keep = 1.0 / keep_sum;
    for (_, w) in &mut probs {
        *w *= inv_keep;
    }
    probs
}

/// Sample directly from a normalized discrete distribution `p`.
pub(crate) fn sample_discrete(dist: &[(u32, f64)], seed: u64) -> u32 {
    let u = u01_from_u64(seed);
    let mut acc = 0.0f64;
    for &(id, p) in dist {
        acc += p;
        if u < acc {
            return id;
        }
    }
    dist.last().map(|&(id, _)| id).unwrap_or(0)
}

/// Exact single-position Leviathan et al. rejection sampling step on CPU (reference for CUDA parity & tests).
/// Returns `(accepted, emitted_token)`.
#[cfg(test)]
pub(crate) fn spec_reject_position_cpu(
    target_dist: &[(u32, f64)],
    draft_tok: u32,
    draft_dist: &DraftTokenDist,
    seed: u64,
) -> (bool, u32) {
    let p_d = target_dist
        .iter()
        .find(|&&(id, _)| id == draft_tok)
        .map(|&(_, p)| p)
        .unwrap_or(0.0);
    let q_d = draft_dist.prob_of(draft_tok);
    let accept_prob = if q_d > 0.0 {
        (p_d / q_d).min(1.0)
    } else {
        0.0
    };
    let u_acc = u01_from_u64(seed ^ 0x517c_c1b7_2722_0a95);
    if u_acc < accept_prob {
        return (true, draft_tok);
    }

    // Rejected: draw from exact normalized residual r(x) = max(0, p(x) - q(x)) / Z.
    let mut res: Vec<(u32, f64)> = Vec::with_capacity(target_dist.len());
    let mut z = 0.0f64;
    for &(id, p) in target_dist {
        let q = draft_dist.prob_of(id);
        let rw = (p - q).max(0.0);
        if rw > 0.0 {
            res.push((id, rw));
            z += rw;
        }
    }
    if z <= 0.0 {
        return (false, sample_discrete(target_dist, seed ^ 0x2545_f491_4f6c_dd1d));
    }
    let u_rep = u01_from_u64(seed ^ 0x94d0_49bb_1331_11eb);
    let target = u_rep * z;
    let mut acc = 0.0f64;
    for &(id, rw) in &res {
        acc += rw;
        if acc >= target {
            return (false, id);
        }
    }
    (false, res.last().map(|&(id, _)| id).unwrap_or(draft_tok))
}

/// Exact multi-draft block verification on CPU (supports `valid_drafts <= draft_ids.len()`).
/// Returns `(emitted_tokens, n_committed)` where `emitted_tokens.len() == n_committed`.
#[cfg(test)]
pub(crate) fn spec_reject_block_cpu(
    verify_logits: &[&[f32]],
    draft_ids: &[u32],
    draft_dists: &[DraftTokenDist],
    valid_drafts: usize,
    sampling: Qwen4SamplingParams,
    base_seed: u64,
) -> (Vec<u32>, usize) {
    let v_cap = valid_drafts.min(draft_ids.len()).min(draft_dists.len());
    assert!(verify_logits.len() > v_cap);
    let mut emitted = Vec::with_capacity(v_cap + 1);
    let mut n_committed = 1usize;

    for i in 0..v_cap {
        let p_i = target_distribution_from_logits(verify_logits[i], sampling);
        let row_seed = base_seed ^ (((i + 1) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        if sampling.temperature <= 0.0 {
            let tgt = p_i[0].0;
            if draft_ids[i] == tgt {
                emitted.push(draft_ids[i]);
                n_committed += 1;
            } else {
                emitted.push(tgt);
                return (emitted, n_committed);
            }
        } else {
            let (acc, tok) = spec_reject_position_cpu(&p_i, draft_ids[i], &draft_dists[i], row_seed);
            emitted.push(tok);
            if acc {
                n_committed += 1;
            } else {
                return (emitted, n_committed);
            }
        }
    }
    // All `v_cap` valid drafts accepted -> sample bonus token from row `v_cap`.
    let p_bonus = target_distribution_from_logits(verify_logits[v_cap], sampling);
    let bonus_seed = base_seed
        ^ (((v_cap + 1) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
        ^ 0x2545_f491_4f6c_dd1d;
    let bonus_tok = if sampling.temperature <= 0.0 {
        p_bonus[0].0
    } else {
        sample_discrete(&p_bonus, bonus_seed)
    };
    emitted.push(bonus_tok);
    (emitted, n_committed)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn apply_penalties_cpu(logits: &mut [f32], counts: &[(u32, u16)], sampling: Qwen4SamplingParams) {
        let has_rp = sampling.repetition_penalty > 0.0 && (sampling.repetition_penalty - 1.0).abs() > 1e-6;
        for &(tok, cnt) in counts {
            if (tok as usize) < logits.len() && cnt > 0 {
                let mut v = logits[tok as usize];
                if has_rp {
                    v = if v > 0.0 {
                        v / sampling.repetition_penalty
                    } else {
                        v * sampling.repetition_penalty
                    };
                }
                v -= sampling.presence_penalty;
                v -= sampling.frequency_penalty * (cnt as f32);
                logits[tok as usize] = v;
            }
        }
    }

    /// Build a realistic 64-token logit profile spanning both top-16 draft candidates AND
    /// tokens outside DFlash2's top-16 (verifying exact residual recovery over full vocab!).
    fn realistic_target_and_draft_logits() -> (Vec<f32>, [i32; 16], [f32; 16]) {
        // 32-token vocab with realistic Zipf-like logits at temp=0.7.
        // Tokens 0..20 enter target top_k=20, while draft top-16 only covers 16 tokens
        // (and intentionally swaps/perturbs logits so q(x) > p(x) on some tokens and
        // q(x) == 0 < p(x) on tokens 16..19!).
        let target_logits: Vec<f32> = vec![
            4.80, 4.45, 4.15, 3.95, 3.75, 3.55, 3.35, 3.20,
            3.05, 2.95, 2.85, 2.75, 2.65, 2.55, 2.45, 2.35,
            3.30, 3.25, 3.15, 3.10, 0.50, 0.20, -0.10, -0.50,
            -1.0, -1.5, -2.0, -2.5, -3.0, -3.5, -4.0, -4.5,
        ];
        // Noisy DFlash2 top-16 candidates: misses tokens 16..19 completely, overestimates
        // tokens 1 and 5, underestimates token 0, and includes out-of-target token 20!
        let draft_ids: [i32; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 20];
        let draft_logits: [f32; 16] = [
            4.80, 5.10, 4.20, 3.90, 3.80, 4.15, 3.30, 3.10,
            2.90, 2.70, 2.60, 2.50, 2.20, 2.10, 2.00, 2.95,
        ];
        (target_logits, draft_ids, draft_logits)
    }

    #[test]
    fn monte_carlo_exactness_topkp_100k_trials_chi_square_and_tv() {
        let (target_logits, draft_cands, draft_logits) = realistic_target_and_draft_logits();
        let sampling = Qwen4SamplingParams::for_qwen4(0.7, Some(20), Some(0.95), Some(0.0));
        let p_exact = target_distribution_from_logits(&target_logits, sampling);

        // Verify full vocab includes tokens outside draft top-16 (tokens 16..19)!
        assert!(p_exact.iter().any(|&(id, p)| (16..20).contains(&id) && p > 0.005));

        const N_TRIALS: usize = 100_000;
        let mut counts = vec![0usize; target_logits.len()];
        let mut accepted_cnt = 0usize;

        for t in 0..N_TRIALS {
            let s_draft = (t as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x1234_5678_9abc_def0;
            let s_verify = (t as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ 0xfedc_ba98_7654_3210;
            let (d_tok, q_dist) = DraftTokenDist::sample_from_top16_logits(
                &draft_cands,
                &draft_logits,
                0.0,
                sampling,
                s_draft,
            );
            let (acc, out_tok) = spec_reject_position_cpu(&p_exact, d_tok, &q_dist, s_verify);
            if acc {
                accepted_cnt += 1;
            }
            counts[out_tok as usize] += 1;
        }

        // Compute Total Variation distance & Pearson chi-square statistic against exact p(x).
        let mut exact_map = vec![0.0f64; target_logits.len()];
        for &(id, p) in &p_exact {
            exact_map[id as usize] = p;
        }
        let mut tv = 0.0f64;
        let mut chi2 = 0.0f64;
        let mut df = 0usize;
        for (tok, &c) in counts.iter().enumerate() {
            let p_hat = (c as f64) / (N_TRIALS as f64);
            let p_true = exact_map[tok];
            if p_true == 0.0 {
                assert_eq!(
                    c, 0,
                    "token {tok} has exact target prob 0.0 but was emitted {c} times!"
                );
                continue;
            }
            tv += 0.5 * (p_hat - p_true).abs();
            let expected = (N_TRIALS as f64) * p_true;
            if expected >= 5.0 {
                chi2 += ((c as f64) - expected).powi(2) / expected;
                df += 1;
            }
        }
        let dof = df.saturating_sub(1);
        // For dof <= 20, chi2 99.9% critical value is <= 45.3 (normal approx: dof + 4*sqrt(2*dof)).
        let chi2_limit = (dof as f64) + 4.5 * (2.0 * (dof as f64)).sqrt();
        assert!(
            tv < 0.01,
            "Total Variation distance {tv:.5} exceeded 0.01 (chi2={chi2:.2}, dof={dof})"
        );
        assert!(
            chi2 < chi2_limit,
            "Pearson chi2={chi2:.2} exceeded critical bound {chi2_limit:.2} for dof={dof} (tv={tv:.5})"
        );

        // Verify empirical acceptance rate matches theoretical sum_x min(p(x), q(x))!
        let (_, q_ref) = DraftTokenDist::sample_from_top16_logits(
            &draft_cands,
            &draft_logits,
            0.0,
            sampling,
            0,
        );
        let theoretical_acc: f64 = p_exact
            .iter()
            .map(|&(id, p)| p.min(q_ref.prob_of(id)))
            .sum();
        let empirical_acc = (accepted_cnt as f64) / (N_TRIALS as f64);
        eprintln!(
            "[spec-reject topkp 100k] TV={tv:.5} chi2={chi2:.2}/{chi2_limit:.2} (dof={dof}) acc_emp={empirical_acc:.4} acc_theory={theoretical_acc:.4}"
        );
        assert!(
            (empirical_acc - theoretical_acc).abs() < 0.01,
            "empirical acceptance {empirical_acc:.4} diverged from theoretical sum min(p,q)={theoretical_acc:.4}"
        );
    }

    #[test]
    fn monte_carlo_exactness_pure_temp_minp_full_vocab_100k_trials() {
        let (target_logits, draft_cands, draft_logits) = realistic_target_and_draft_logits();
        // eff_k == 0: pure temperature + min_p (no top_k, no top_p -> full-vocab residual!).
        let sampling = Qwen4SamplingParams::for_qwen4(0.7, Some(0), Some(1.0), Some(0.02));
        let p_exact = target_distribution_from_logits(&target_logits, sampling);

        const N_TRIALS: usize = 100_000;
        let mut counts = vec![0usize; target_logits.len()];
        for t in 0..N_TRIALS {
            let s_draft = (t as u64).wrapping_mul(0x517c_c1b7_2722_0a95) ^ 0xaaaa_5555;
            let s_verify = (t as u64).wrapping_mul(0x94d0_49bb_1331_11eb) ^ 0x5555_aaaa;
            let (d_tok, q_dist) = DraftTokenDist::sample_from_top16_logits(
                &draft_cands,
                &draft_logits,
                0.0,
                sampling,
                s_draft,
            );
            let (_, out_tok) = spec_reject_position_cpu(&p_exact, d_tok, &q_dist, s_verify);
            counts[out_tok as usize] += 1;
        }

        let mut exact_map = vec![0.0f64; target_logits.len()];
        for &(id, p) in &p_exact {
            exact_map[id as usize] = p;
        }
        let mut tv = 0.0f64;
        let mut chi2 = 0.0f64;
        let mut df = 0usize;
        for (tok, &c) in counts.iter().enumerate() {
            let p_true = exact_map[tok];
            if p_true == 0.0 {
                assert_eq!(c, 0, "zero-prob token {tok} emitted {c} times");
                continue;
            }
            tv += 0.5 * ((c as f64) / (N_TRIALS as f64) - p_true).abs();
            let expected = (N_TRIALS as f64) * p_true;
            if expected >= 5.0 {
                chi2 += ((c as f64) - expected).powi(2) / expected;
                df += 1;
            }
        }
        let dof = df.saturating_sub(1);
        let chi2_limit = (dof as f64) + 4.5 * (2.0 * (dof as f64)).sqrt();
        assert!(tv < 0.01, "eff_k==0 TV={tv:.5} exceeded 0.01");
        assert!(chi2 < chi2_limit, "eff_k==0 chi2={chi2:.2} >= {chi2_limit:.2}");
    }

    #[test]
    fn monte_carlo_exactness_one_hot_prompt_lookup_50k_trials() {
        let (target_logits, _, _) = realistic_target_and_draft_logits();
        let sampling = Qwen4SamplingParams::for_qwen4(0.7, Some(20), Some(0.95), Some(0.0));
        let p_exact = target_distribution_from_logits(&target_logits, sampling);
        let q_onehot = DraftTokenDist::one_hot(2); // deterministic non-argmax lookup proposal

        const N_TRIALS: usize = 50_000;
        let mut counts = vec![0usize; target_logits.len()];
        for t in 0..N_TRIALS {
            let s_verify = (t as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xdead_beef;
            let (_, out_tok) = spec_reject_position_cpu(&p_exact, 2, &q_onehot, s_verify);
            counts[out_tok as usize] += 1;
        }
        let mut exact_map = vec![0.0f64; target_logits.len()];
        for &(id, p) in &p_exact {
            exact_map[id as usize] = p;
        }
        let mut tv = 0.0f64;
        for (tok, &c) in counts.iter().enumerate() {
            let p_true = exact_map[tok];
            if p_true == 0.0 {
                assert_eq!(c, 0);
            }
            tv += 0.5 * ((c as f64) / (N_TRIALS as f64) - p_true).abs();
        }
        assert!(tv < 0.012, "1-hot prompt lookup rejection TV={tv:.5} exceeded 0.012");
    }

    #[test]
    fn temp_0_7_presence_penalty_acceptance_lift_over_exact_match() {
        // Measure block-8 tokens/step lift at live default `temp=0.7, top_k=20, top_p=0.95, presence_penalty=0.5`.
        let sampling = Qwen4SamplingParams::for_qwen4(0.7, Some(20), Some(0.95), Some(0.0))
            .with_penalties(0.5, 0.0, 1.0);
        // Realistic Qwen4 distribution where top-1 is ~0.48 pre-penalty and penalized by 0.5.
        let base_logits: Vec<f32> = vec![
            5.40, 4.90, 4.45, 4.10, 3.70, 3.30, 2.90, 2.50,
            2.10, 1.80, 1.50, 1.20, 0.90, 0.60, 0.30, 0.00,
            -0.5, -1.0, -1.5, -2.0,
        ];
        // Suppose tokens 0 and 2 already appeared in the turn -> presence_penalty=0.5 shifts target!
        let history_counts: [(u32, u16); 2] = [(0, 1), (2, 1)];
        let mut target_pen = base_logits.clone();
        apply_penalties_cpu(&mut target_pen, &history_counts, sampling);
        let p_target = target_distribution_from_logits(&target_pen, sampling);

        // 1. OLD: Unpenalized greedy draft (token 0) vs independent penalized target draw.
        let old_greedy_tok = 0u32;
        let old_p_acc = p_target
            .iter()
            .find(|&&(id, _)| id == old_greedy_tok)
            .map(|&(_, p)| p)
            .unwrap_or(0.0);
        let old_expected_block8: f64 = 1.0 + (1..=7).map(|k| old_p_acc.powi(k)).sum::<f64>();

        // 2. NEW (Oracle drafter with penalties + q_top16 rejection sampling):
        let mut cand_ids = [0i32; 16];
        let mut cand_logits_pen = [0.0f32; 16];
        let mut cand_logits_unpen = [0.0f32; 16];
        for i in 0..16 {
            cand_ids[i] = i as i32;
            cand_logits_pen[i] = target_pen[i];
            cand_logits_unpen[i] = base_logits[i];
        }
        let (_, q_pen_oracle) = DraftTokenDist::sample_from_top16_logits(
            &cand_ids,
            &cand_logits_pen,
            0.0,
            sampling,
            42,
        );
        let (_, q_unpen) = DraftTokenDist::sample_from_top16_logits(
            &cand_ids,
            &cand_logits_unpen,
            0.0,
            sampling,
            42,
        );
        let oracle_p_acc: f64 = p_target
            .iter()
            .map(|&(id, p)| p.min(q_pen_oracle.prob_of(id)))
            .sum();
        let unpen_q_p_acc: f64 = p_target
            .iter()
            .map(|&(id, p)| p.min(q_unpen.prob_of(id)))
            .sum();
        let oracle_expected_block8: f64 = 1.0 + (1..=7).map(|k| oracle_p_acc.powi(k)).sum::<f64>();

        // 3. NEW (Noisy DFlash2 drafter with ~0.25 logit noise + penalties + q_top16 rejection):
        let noise = [
            -0.20f32, 0.15, -0.10, 0.22, -0.18, 0.12, -0.25, 0.10,
            0.05, -0.15, 0.20, -0.10, 0.08, -0.12, 0.14, -0.05,
        ];
        let mut cand_logits_noisy = [0.0f32; 16];
        for i in 0..16 {
            cand_logits_noisy[i] = target_pen[i] + noise[i];
        }
        let (_, q_noisy_pen) = DraftTokenDist::sample_from_top16_logits(
            &cand_ids,
            &cand_logits_noisy,
            0.0,
            sampling,
            42,
        );
        let noisy_p_acc: f64 = p_target
            .iter()
            .map(|&(id, p)| p.min(q_noisy_pen.prob_of(id)))
            .sum();
        let noisy_expected_block8: f64 = 1.0 + (1..=7).map(|k| noisy_p_acc.powi(k)).sum::<f64>();
        eprintln!(
            "[spec-reject lift temp=0.7 pp=0.5] old_exact_match: p_acc={old_p_acc:.4} ({old_expected_block8:.2} tok/step) | unpen_q16: p_acc={unpen_q_p_acc:.4} | noisy_pen_q16: p_acc={noisy_p_acc:.4} ({noisy_expected_block8:.2} tok/step) | oracle_pen_q16: p_acc={oracle_p_acc:.4} ({oracle_expected_block8:.2} tok/step)"
        );

        // Penalty-aware drafting strictly improves overlap over unpenalized drafting!
        assert!(
            oracle_p_acc > unpen_q_p_acc + 0.05,
            "penalty-aware q_top16 ({oracle_p_acc:.4}) should significantly beat unpenalized q_top16 ({unpen_q_p_acc:.4})"
        );
        // Rejection sampling lifts oracle from ~1.5-2.0 tok/step -> ~7.9 tok/step, and noisy DFlash2 > 2.5x!
        assert!(
            oracle_expected_block8 > 7.5,
            "oracle block-8 expected tokens/step {oracle_expected_block8:.2} should approach 8.0"
        );
        assert!(
            noisy_expected_block8 > old_expected_block8 * 2.5,
            "noisy DFlash2 rejection ({noisy_expected_block8:.2} tok/step, p_acc={noisy_p_acc:.3}) should beat old exact-match ({old_expected_block8:.2} tok/step, p_acc={old_p_acc:.3}) by >2.5x"
        );
    }

    #[test]
    fn greedy_parity_and_padded_valid_drafts_exact() {
        let row0 = [1.0f32, 9.0, 2.0, 3.0]; // argmax 1
        let row1 = [1.0f32, 2.0, 9.0, 3.0]; // argmax 2
        let row2 = [1.0f32, 2.0, 3.0, 9.0]; // argmax 3
        let row3 = [9.0f32, 2.0, 3.0, 1.0]; // argmax 0 (bonus!)
        let row4 = [0.0f32, 0.0, 0.0, 9.0]; // pad row (must be ignored when valid_drafts=3!)
        let rows: [&[f32]; 5] = [&row0, &row1, &row2, &row3, &row4];
        let drafts = [1u32, 2, 3, 3]; // 3 valid lookup drafts + 1 pad token
        let dists = [
            DraftTokenDist::one_hot(1),
            DraftTokenDist::one_hot(2),
            DraftTokenDist::one_hot(3),
            DraftTokenDist::one_hot(3),
        ];

        let (toks, n_comm) = spec_reject_block_cpu(
            &rows,
            &drafts,
            &dists,
            3,
            Qwen4SamplingParams::greedy(),
            123,
        );
        assert_eq!(n_comm, 4);
        assert_eq!(toks, vec![1, 2, 3, 0]);

        // Rejection at draft 1 -> emits [1, 2]? Wait: draft 1 is 0 != argmax 2 -> emits [1, 2], n_comm=2.
        let bad_drafts = [1u32, 0, 3, 3];
        let (toks2, n_comm2) = spec_reject_block_cpu(
            &rows,
            &bad_drafts,
            &dists,
            3,
            Qwen4SamplingParams::greedy(),
            123,
        );
        assert_eq!(n_comm2, 2);
        assert_eq!(toks2, vec![1, 2]);
    }
}
