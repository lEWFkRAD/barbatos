//! OpenAI-compatible per-token logprob construction from Top-K summaries.

use super::super::TopKLogitSummary;

/// Single alternative token entry inside OpenAI-compatible `logprobs.content[i].top_logprobs`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Qwen4TopLogprob {
    pub token: String,
    pub logprob: f64,
    pub bytes: Vec<u8>,
}

/// OpenAI-compatible per-token logprob entry (`choices[0].logprobs.content[i]`),
/// enriched with Barbatos full-vocab Shannon entropy and top-2 probability margin.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Qwen4TokenLogprob {
    pub token: String,
    pub logprob: f64,
    pub bytes: Vec<u8>,
    pub top_logprobs: Vec<Qwen4TopLogprob>,
    pub entropy: f32,
    pub margin: f32,
}

fn prob_to_logprob(prob: f32) -> f64 {
    let p = if prob.is_finite() {
        (prob as f64).clamp(1e-30, 1.0)
    } else {
        1e-30
    };
    p.ln()
}

pub(crate) fn build_qwen4_token_logprob<F>(
    token_bytes_fn: F,
    chosen_id: u32,
    summary: &TopKLogitSummary,
    top_logprobs_limit: usize,
) -> Qwen4TokenLogprob
where
    F: Fn(u32) -> Vec<u8>,
{
    let chosen_bytes = token_bytes_fn(chosen_id);
    let chosen_token = String::from_utf8_lossy(&chosen_bytes).into_owned();
    let mut chosen_prob: Option<f32> = None;
    let mut sum_topk: f64 = 0.0;
    let mut min_topk: f64 = 1.0;
    let mut top_logprobs = Vec::with_capacity(top_logprobs_limit.min(summary.token_ids.len()));

    for (idx, (&tid, &prob)) in summary
        .token_ids
        .iter()
        .zip(summary.probs.iter())
        .enumerate()
    {
        if tid == chosen_id && chosen_prob.is_none() {
            chosen_prob = Some(prob);
        }
        if prob.is_finite() && prob >= 0.0 {
            let pf = prob as f64;
            sum_topk += pf;
            if pf < min_topk {
                min_topk = pf;
            }
        }
        if idx < top_logprobs_limit {
            let b = token_bytes_fn(tid);
            let t = String::from_utf8_lossy(&b).into_owned();
            top_logprobs.push(Qwen4TopLogprob {
                token: t,
                logprob: prob_to_logprob(prob),
                bytes: b,
            });
        }
    }

    let chosen_logprob = match chosen_prob {
        Some(p) => prob_to_logprob(p),
        None => {
            let tail_mass = (1.0 - sum_topk).clamp(1e-30, min_topk.max(1e-30));
            tail_mass.ln()
        }
    };

    Qwen4TokenLogprob {
        token: chosen_token,
        logprob: chosen_logprob,
        bytes: chosen_bytes,
        top_logprobs,
        entropy: if summary.entropy.is_finite() {
            summary.entropy
        } else {
            0.0
        },
        margin: if summary.margin.is_finite() {
            summary.margin
        } else {
            0.0
        },
    }
}
