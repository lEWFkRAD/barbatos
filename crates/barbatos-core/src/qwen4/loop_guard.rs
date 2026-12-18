//! Unified token-repetition & reasoning-budget loop guards (`Qwen4LoopGuard` + `ReasoningLoopGuard`)
//! and incremental UTF-8 stream decoding.

pub const QWEN4_LOOP_SINGLE_TOK_CAP: usize = 24;
pub const QWEN4_LOOP_WINDOW: usize = 512;
pub const QWEN4_LOOP_MIN_SPAN: usize = 64;
pub const QWEN4_LOOP_MAX_PERIOD: usize = 128;

pub const REASONING_LOOP_MIN_SPAN: usize = 192;
pub const REASONING_LOOP_WINDOW: usize = 512;
pub const REASONING_LOOP_MAX_PERIOD: usize = 64;
pub const REASONING_SINGLE_TOK_CAP: usize = 256;
pub const REASONING_POST_WRAP_REOPEN_CAP: usize = 128;

/// Incrementally decode valid UTF-8 prefixes from `buf` into `out`, replacing invalid byte
/// sequences with U+FFFD and retaining only an incomplete trailing multibyte sequence.
pub fn decode_utf8_incremental(buf: &mut Vec<u8>, out: &mut String) -> bool {
    let before = out.len();
    while !buf.is_empty() {
        match std::str::from_utf8(buf) {
            Ok(s) => {
                out.push_str(s);
                buf.clear();
                break;
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if valid > 0 {
                    let s = std::str::from_utf8(&buf[..valid]).unwrap();
                    out.push_str(s);
                }
                if let Some(bad_len) = e.error_len() {
                    out.push('\u{FFFD}');
                    buf.drain(..valid + bad_len);
                } else {
                    if valid > 0 {
                        buf.drain(..valid);
                    }
                    break;
                }
            }
        }
    }
    out.len() > before
}

/// Return period `p` (`1..=max_period`) if the tail of `ids` is a consecutive cycle spanning
/// at least `min_span` tokens.
pub fn detect_token_cycle(ids: &[u32], min_span: usize, max_period: usize) -> usize {
    let n = ids.len();
    if min_span == 0 || n < min_span {
        return 0;
    }
    let upper = max_period.min(n / 4);
    for p in 1..=upper {
        let reps = 4.max(min_span.div_ceil(p));
        let span = p * reps;
        if n < span {
            continue;
        }
        let unit = &ids[n - p..];
        if (1..reps).all(|k| &ids[n - (k + 1) * p..n - k * p] == unit) {
            return p;
        }
    }
    0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RepetitionHit {
    SingleTokenRepeat(usize),
    TokenCycle(usize),
}

/// Parameterized token-repetition detector shared by Qwen4 (`Qwen4LoopGuard`) and Inkling-2
/// (`ReasoningLoopGuard`).
#[derive(Debug)]
pub struct RepetitionLoopGuard {
    window: usize,
    min_span: usize,
    max_period: usize,
    single_tok_cap: usize,
    run_id: Option<u32>,
    run_n: usize,
    tail: Vec<u32>,
}

impl RepetitionLoopGuard {
    pub fn new(window: usize, min_span: usize, max_period: usize, single_tok_cap: usize) -> Self {
        Self {
            window,
            min_span,
            max_period,
            single_tok_cap,
            run_id: None,
            run_n: 0,
            tail: Vec::with_capacity(window),
        }
    }

    pub fn reset(&mut self) {
        self.run_id = None;
        self.run_n = 0;
        self.tail.clear();
    }

    pub fn push_and_check(&mut self, tok: u32) -> Option<RepetitionHit> {
        if self.run_id == Some(tok) {
            self.run_n += 1;
        } else {
            self.run_id = Some(tok);
            self.run_n = 1;
        }
        self.tail.push(tok);
        if self.tail.len() > self.window {
            let drain = self.tail.len() - self.window;
            self.tail.drain(0..drain);
        }
        if self.run_n >= self.single_tok_cap {
            return Some(RepetitionHit::SingleTokenRepeat(self.run_n));
        }
        if self.tail.len() >= self.min_span {
            let p = detect_token_cycle(&self.tail, self.min_span, self.max_period);
            if p > 0 {
                return Some(RepetitionHit::TokenCycle(p));
            }
        }
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Qwen4GuardAction {
    None,
    ForceCloseThink { reason: &'static str, detail: usize },
    StopLoop { reason: &'static str, detail: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Qwen4StopAction {
    AllowStop,
    ForceCloseThink { reason: &'static str },
    ForceOpenAnswer { reason: &'static str },
}

#[derive(Debug)]
pub(crate) struct Qwen4LoopGuard {
    reasoning_tokens: usize,
    total_reasoning_tokens: usize,
    budget: Option<usize>,
    per_hop_budget: Option<usize>,
    cumulative_budget: Option<usize>,
    reopened: usize,
    wrapped_think: bool,
    last_in_think: bool,
    answered: bool,
    forced_answer_open: bool,
    stop_rescues: u8,
    detector: RepetitionLoopGuard,
}

impl Qwen4LoopGuard {
    #[allow(dead_code)]
    pub(crate) fn new(budget: Option<usize>, initial_in_think: bool) -> Self {
        Self::new_with_ceiling(budget, None, initial_in_think)
    }

    /// Construct a guard with an explicit per-hop `budget` AND an optional hard cumulative
    /// `max_think_ceiling` (derived from `max_tokens - answer_reserve`) so even `thinking_level=max`
    /// (`budget: None`) or multi-hop TIR turns always force `</think>` with room left for a visible
    /// answer instead of hitting `finish_reason=length` with zero content.
    pub(crate) fn new_with_ceiling(
        budget: Option<usize>,
        max_think_ceiling: Option<usize>,
        initial_in_think: bool,
    ) -> Self {
        let clean_ceil = max_think_ceiling.filter(|&c| c > 0);
        let clean = match (budget.filter(|&b| b > 0), clean_ceil) {
            (Some(b), Some(c)) => Some(b.min(c)),
            (Some(b), None) => Some(b),
            (None, Some(c)) => Some(c),
            (None, None) => None,
        };
        let cum_budget = match (budget.filter(|&b| b > 0), clean_ceil) {
            (Some(b), Some(c)) => Some(b.saturating_mul(4).min(c)),
            (Some(b), None) => Some(b.saturating_mul(4)),
            (None, Some(c)) => Some(c),
            (None, None) => None,
        };
        Self {
            reasoning_tokens: 0,
            total_reasoning_tokens: 0,
            budget: clean,
            per_hop_budget: clean,
            cumulative_budget: cum_budget,
            reopened: 0,
            wrapped_think: false,
            last_in_think: initial_in_think,
            answered: false,
            forced_answer_open: false,
            stop_rescues: 0,
            detector: RepetitionLoopGuard::new(
                QWEN4_LOOP_WINDOW,
                QWEN4_LOOP_MIN_SPAN,
                QWEN4_LOOP_MAX_PERIOD,
                QWEN4_LOOP_SINGLE_TOK_CAP,
            ),
        }
    }

    pub(crate) fn draft_room(&self, thinking: bool) -> usize {
        if !thinking {
            return usize::MAX;
        }
        if self.wrapped_think {
            return REASONING_POST_WRAP_REOPEN_CAP.saturating_sub(self.reopened);
        }
        self.budget
            .unwrap_or(usize::MAX)
            .saturating_sub(self.reasoning_tokens)
            .min(
                self.cumulative_budget
                    .unwrap_or(usize::MAX)
                    .saturating_sub(self.total_reasoning_tokens),
            )
    }
    pub(crate) fn note_content(&mut self, piece: &str) {
        if !piece.trim().is_empty() {
            self.answered = true;
        }
    }

    pub(crate) fn note_tool_call(&mut self) {
        self.answered = true;
    }

    /// True once cumulative reasoning across TIR hops has reached the turn-level thinking cap,
    /// telling TIR continuations to open an already-closed `<think>\n\n</think>\n\n` block instead
    /// of reopening `<think>\n` and tripping a 1-token `ForceCloseThink` spiral.
    pub(crate) fn is_cumulative_budget_exhausted(&self) -> bool {
        self.cumulative_budget
            .is_some_and(|cb| self.total_reasoning_tokens >= cb)
    }

    pub(crate) fn reset_window(&mut self) {
        self.detector.reset();
    }

    /// Reset per-hop reasoning counter and repetition window after an in-loop TIR hop returns
    /// fresh tool results so post-hop synthesis (e.g. after `fork_think` or `read_file`) does
    /// not get prematurely forced out of `<think>` by tokens spent on earlier hops, while still
    /// enforcing a cumulative turn ceiling (`4 * per_hop_budget`).
    pub(crate) fn reset_for_tir_hop(&mut self) {
        self.reset_window();
        self.reasoning_tokens = 0;
        self.reopened = 0;
        self.wrapped_think = false;
        self.budget = self.per_hop_budget;
    }

    /// Intercept premature EOS (`<|im_end|>`) when Qwen4 stops inside `<think>` or right after
    /// `</think>` with zero visible non-whitespace content and zero outer tool calls.
    pub(crate) fn on_stop_token(
        &mut self,
        in_think: bool,
        in_tool_call: bool,
        had_tir_hops: bool,
        can_recover: bool,
    ) -> Qwen4StopAction {
        if self.answered || !can_recover || in_tool_call || self.stop_rescues >= 2 {
            return Qwen4StopAction::AllowStop;
        }
        if in_think {
            self.stop_rescues += 1;
            self.wrapped_think = true;
            self.budget = None;
            self.last_in_think = false;
            self.reset_window();
            return Qwen4StopAction::ForceCloseThink {
                reason: "eos_in_think",
            };
        }
        if !self.forced_answer_open
            && (self.total_reasoning_tokens > 0 || had_tir_hops || self.wrapped_think)
        {
            self.stop_rescues += 1;
            self.forced_answer_open = true;
            self.reset_window();
            let reason = if self.wrapped_think {
                "empty_eos_after_wrap"
            } else {
                "empty_eos_after_think"
            };
            return Qwen4StopAction::ForceOpenAnswer { reason };
        }
        Qwen4StopAction::AllowStop
    }

    #[allow(dead_code)]
    pub(crate) fn on_token(
        &mut self,
        tok: u32,
        in_think: bool,
        allow_wrap: bool,
    ) -> Qwen4GuardAction {
        self.on_token_with_tool_state(tok, in_think, false, allow_wrap)
    }

    pub(crate) fn on_token_with_tool_state(
        &mut self,
        tok: u32,
        in_think: bool,
        in_tool_call: bool,
        allow_wrap: bool,
    ) -> Qwen4GuardAction {
        if in_think != self.last_in_think {
            self.last_in_think = in_think;
            self.reset_window();
        }
        if in_think {
            self.reasoning_tokens += 1;
            self.total_reasoning_tokens += 1;
            if self.wrapped_think {
                self.reopened += 1;
                if self.reopened >= REASONING_POST_WRAP_REOPEN_CAP && !in_tool_call && allow_wrap {
                    self.reset_window();
                    self.reopened = 0;
                    self.last_in_think = false;
                    return Qwen4GuardAction::ForceCloseThink {
                        reason: "reopened_thought_after_wrap",
                        detail: REASONING_POST_WRAP_REOPEN_CAP,
                    };
                }
            }
        }
        let rep_hit = self.detector.push_and_check(tok);
        let hop_budget_hit = in_think
            && !self.wrapped_think
            && self.budget.map_or(false, |b| self.reasoning_tokens >= b);
        let cum_budget_hit = in_think
            && !self.wrapped_think
            && self
                .cumulative_budget
                .map_or(false, |cb| self.total_reasoning_tokens >= cb);
        let budget_hit = hop_budget_hit || cum_budget_hit;

        // Never slice an active non-repeating `<tool_call>` in half solely due to a thinking budget tick;
        // let the tool call close cleanly unless genuine token repetition is detected.
        if rep_hit.is_none() && in_tool_call {
            return Qwen4GuardAction::None;
        }

        if rep_hit.is_some() || budget_hit {
            let (reason, detail) = match rep_hit {
                Some(RepetitionHit::SingleTokenRepeat(n)) => ("single_token_repeat", n),
                Some(RepetitionHit::TokenCycle(p)) => ("token_cycle", p),
                None if cum_budget_hit && !hop_budget_hit => {
                    ("cumulative_reasoning_budget", self.total_reasoning_tokens)
                }
                None => ("reasoning_budget", self.reasoning_tokens),
            };
            if in_think && !self.wrapped_think {
                if !allow_wrap {
                    return Qwen4GuardAction::None;
                }
                self.wrapped_think = true;
                self.budget = None;
                self.last_in_think = false;
                self.reset_window();
                return Qwen4GuardAction::ForceCloseThink { reason, detail };
            }
            self.reset_window();
            return Qwen4GuardAction::StopLoop { reason, detail };
        }
        Qwen4GuardAction::None
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ReasoningGuardAction {
    None,
    WrapToModelHeader {
        reason: &'static str,
        detail: usize,
    },
    ForceOpenAnswer {
        include_end_msg: bool,
        reason: &'static str,
    },
}

#[derive(Debug)]
pub(crate) struct ReasoningLoopGuard {
    pub(crate) reasoning_tokens: usize,
    post_wrap_reasoning_tokens: usize,
    answered: bool,
    wrapped: bool,
    forced_answer_open: bool,
    budget: Option<usize>,
    detector: RepetitionLoopGuard,
}

impl ReasoningLoopGuard {
    pub(crate) fn new(budget: Option<usize>) -> Self {
        Self {
            reasoning_tokens: 0,
            post_wrap_reasoning_tokens: 0,
            answered: false,
            wrapped: false,
            forced_answer_open: false,
            budget: budget.filter(|&b| b > 0),
            detector: RepetitionLoopGuard::new(
                REASONING_LOOP_WINDOW,
                REASONING_LOOP_MIN_SPAN,
                REASONING_LOOP_MAX_PERIOD,
                REASONING_SINGLE_TOK_CAP,
            ),
        }
    }

    pub(crate) fn note_content(&mut self, piece: &str) {
        if !piece.trim().is_empty() {
            self.answered = true;
        }
    }

    pub(crate) fn note_tool_call(&mut self) {
        self.answered = true;
    }

    pub(crate) fn note_left_thought(&mut self) {
        self.detector.reset();
    }

    pub(crate) fn on_reasoning_token(&mut self, tok: u32, can_wrap: bool) -> ReasoningGuardAction {
        self.reasoning_tokens += 1;
        let rep_hit = self.detector.push_and_check(tok);
        if !can_wrap {
            if self.wrapped && !self.forced_answer_open {
                self.post_wrap_reasoning_tokens += 1;
            }
            return ReasoningGuardAction::None;
        }

        if !self.wrapped && !self.forced_answer_open {
            if let Some(hit) = rep_hit {
                let (reason, detail) = match hit {
                    RepetitionHit::SingleTokenRepeat(n) => ("single_token_repeat", n),
                    RepetitionHit::TokenCycle(p) => ("token_cycle", p),
                };
                self.wrapped = true;
                self.budget = None;
                self.note_left_thought();
                return ReasoningGuardAction::WrapToModelHeader { reason, detail };
            }
            if let Some(b) = self.budget {
                if self.reasoning_tokens >= b {
                    self.wrapped = true;
                    self.budget = None;
                    self.note_left_thought();
                    return ReasoningGuardAction::WrapToModelHeader {
                        reason: "budget",
                        detail: self.reasoning_tokens,
                    };
                }
            }
        } else if self.wrapped && !self.forced_answer_open {
            // If the model reopened thinking after a forced wrap, cap it and open content directly.
            self.post_wrap_reasoning_tokens += 1;
            if self.post_wrap_reasoning_tokens >= REASONING_POST_WRAP_REOPEN_CAP {
                self.forced_answer_open = true;
                self.note_left_thought();
                return ReasoningGuardAction::ForceOpenAnswer {
                    include_end_msg: true,
                    reason: "reopened_thought_after_wrap",
                };
            }
        }
        ReasoningGuardAction::None
    }

    pub(crate) fn on_stop_token(
        &mut self,
        in_thought: bool,
        is_end_msg: bool,
    ) -> ReasoningGuardAction {
        if self.answered || self.forced_answer_open {
            return ReasoningGuardAction::None;
        }
        if in_thought {
            if is_end_msg && !self.wrapped {
                // Model closed its thought block with `<|end_message|>` before emitting an answer
                // or tool call: open `<|message_model|>` so it can emit either text or a tool call.
                self.wrapped = true;
                self.note_left_thought();
                return ReasoningGuardAction::WrapToModelHeader {
                    reason: "thought_end_msg",
                    detail: self.reasoning_tokens,
                };
            }
            self.forced_answer_open = true;
            self.note_left_thought();
            return ReasoningGuardAction::ForceOpenAnswer {
                include_end_msg: true,
                reason: "ended_in_thought",
            };
        }
        if self.wrapped && self.reasoning_tokens > 0 {
            self.forced_answer_open = true;
            self.note_left_thought();
            return ReasoningGuardAction::ForceOpenAnswer {
                include_end_msg: is_end_msg,
                reason: "empty_after_wrap",
            };
        }
        ReasoningGuardAction::None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incremental_utf8_decoder_recovers_after_invalid_byte_0xff_and_handles_split_multibyte() {
        let mut buf = Vec::new();
        let mut out = String::new();
        // Split 4-byte emoji (U+1F680 🚀 = F0 9F 9A 80) across two tokens
        buf.extend_from_slice(&[0xF0, 0x9F]);
        assert!(!decode_utf8_incremental(&mut buf, &mut out));
        assert!(out.is_empty());
        assert_eq!(buf.len(), 2);

        buf.extend_from_slice(&[0x9A, 0x80]);
        assert!(decode_utf8_incremental(&mut buf, &mut out));
        assert_eq!(out, "🚀");
        assert!(buf.is_empty());

        // Invalid raw byte 0xFF followed by ASCII "ok" must emit U+FFFD and NOT wedge the stream!
        out.clear();
        buf.extend_from_slice(&[b'a', 0xFF, b'o', b'k']);
        assert!(decode_utf8_incremental(&mut buf, &mut out));
        assert_eq!(out, "a\u{FFFD}ok");
        assert!(buf.is_empty());
    }

    #[test]
    fn detects_sentence_cycle_in_content_and_stops() {
        let mut g = Qwen4LoopGuard::new(None, false);
        let sentence: Vec<u32> = (1000..1038).collect();
        let mut hit = None;
        for rep in 0..5 {
            for &tok in &sentence {
                let act = g.on_token(tok, false, true);
                if act != Qwen4GuardAction::None {
                    hit = Some((rep, act));
                    break;
                }
            }
            if hit.is_some() {
                break;
            }
        }
        assert_eq!(
            hit,
            Some((
                3,
                Qwen4GuardAction::StopLoop {
                    reason: "token_cycle",
                    detail: 38,
                }
            ))
        );
    }

    #[test]
    fn reopened_think_is_bounded() {
        let mut g = Qwen4LoopGuard::new(Some(1), true);
        assert!(matches!(
            g.on_token(1, true, true),
            Qwen4GuardAction::ForceCloseThink { .. }
        ));
        for i in 0..REASONING_POST_WRAP_REOPEN_CAP {
            assert_eq!(
                g.on_token(10 + i as u32, true, false),
                Qwen4GuardAction::None
            );
        }
        assert!(matches!(
            g.on_token(999, true, true),
            Qwen4GuardAction::ForceCloseThink {
                reason: "reopened_thought_after_wrap",
                ..
            }
        ));
    }
    #[test]
    fn forces_think_close_on_budget_and_stops_on_post_wrap_loop() {
        let mut g = Qwen4LoopGuard::new(Some(10), true);
        let mut wrapped = false;
        for i in 0..10u32 {
            let act = g.on_token(200 + i, true, true);
            if matches!(
                act,
                Qwen4GuardAction::ForceCloseThink {
                    reason: "reasoning_budget",
                    ..
                }
            ) {
                wrapped = true;
            }
        }
        assert!(wrapped);
        let mut stopped = false;
        for _ in 0..30 {
            if matches!(
                g.on_token(777, false, true),
                Qwen4GuardAction::StopLoop {
                    reason: "single_token_repeat",
                    ..
                }
            ) {
                stopped = true;
                break;
            }
        }
        assert!(stopped);
    }

    #[test]
    fn loop_guard_resets_per_hop_reasoning_on_tir_hop_while_enforcing_cumulative_cap() {
        let mut g = Qwen4LoopGuard::new(Some(10), true);
        for i in 0..9u32 {
            assert_eq!(g.on_token(100 + i, true, true), Qwen4GuardAction::None);
        }
        g.reset_for_tir_hop();
        for i in 0..9u32 {
            assert_eq!(g.on_token(200 + i, true, true), Qwen4GuardAction::None);
        }
        let mut cum_hit = false;
        for hop in 0..4u32 {
            g.reset_for_tir_hop();
            for i in 0..9u32 {
                if matches!(
                    g.on_token(300 + hop * 20 + i, true, true),
                    Qwen4GuardAction::ForceCloseThink {
                        reason: "cumulative_reasoning_budget",
                        ..
                    }
                ) {
                    cum_hit = true;
                    break;
                }
            }
            if cum_hit {
                break;
            }
        }
        assert!(cum_hit, "cumulative reasoning ceiling must still trigger");
    }

    #[test]
    fn loop_guard_ceiling_caps_unbounded_max_thinking_before_max_tokens() {
        // Simulates thinking_level=max (budget=None) with a hard ceiling reserving answer room.
        let mut g = Qwen4LoopGuard::new_with_ceiling(None, Some(12), true);
        let mut closed_at = None;
        for i in 0..20u32 {
            if matches!(
                g.on_token(1000 + i, true, true),
                Qwen4GuardAction::ForceCloseThink { .. }
            ) {
                closed_at = Some(i + 1);
                break;
            }
        }
        assert_eq!(closed_at, Some(12));

        // Even with TIR hop resets, cumulative thinking never exceeds the hard ceiling!
        let mut g2 = Qwen4LoopGuard::new_with_ceiling(Some(10), Some(15), true);
        for i in 0..9u32 {
            assert_eq!(g2.on_token(2000 + i, true, true), Qwen4GuardAction::None);
        }
        g2.reset_for_tir_hop();
        let mut cum_closed_at = None;
        for i in 0..10u32 {
            if matches!(
                g2.on_token(3000 + i, true, true),
                Qwen4GuardAction::ForceCloseThink {
                    reason: "cumulative_reasoning_budget",
                    ..
                }
            ) {
                cum_closed_at = Some(9 + i + 1);
                break;
            }
        }
        assert_eq!(cum_closed_at, Some(15));
    }

    #[test]
    fn qwen4_on_stop_token_rescues_premature_eos_in_think_and_whitespace_only_reply() {
        let mut g = Qwen4LoopGuard::new_with_ceiling(Some(100), Some(400), true);
        // Generate some reasoning tokens
        for i in 0..5u32 {
            assert_eq!(g.on_token(10 + i, true, true), Qwen4GuardAction::None);
        }
        // 1. Premature EOS while still inside `<think>` -> ForceCloseThink
        assert_eq!(
            g.on_stop_token(true, false, false, true),
            Qwen4StopAction::ForceCloseThink {
                reason: "eos_in_think"
            }
        );
        // Whitespace-only content (`"\n\n"`) must NOT mark the turn answered.
        g.note_content("\n\n");
        // 2. Immediate EOS after forced wrap with only whitespace -> ForceOpenAnswer
        assert_eq!(
            g.on_stop_token(false, false, false, true),
            Qwen4StopAction::ForceOpenAnswer {
                reason: "empty_eos_after_wrap"
            }
        );
        // 3. Rescue budget exhausted -> AllowStop (never loops)
        assert_eq!(
            g.on_stop_token(false, false, false, true),
            Qwen4StopAction::AllowStop
        );

        // Once real content or an outer tool call arrives, stop is always allowed immediately.
        let mut g2 = Qwen4LoopGuard::new_with_ceiling(Some(100), Some(400), true);
        assert_eq!(g2.on_token(42, true, true), Qwen4GuardAction::None);
        g2.note_content("Done.");
        assert_eq!(
            g2.on_stop_token(false, false, false, true),
            Qwen4StopAction::AllowStop
        );

        let mut g3 = Qwen4LoopGuard::new_with_ceiling(Some(100), Some(400), true);
        assert_eq!(g3.on_token(42, true, true), Qwen4GuardAction::None);
        g3.note_tool_call();
        assert_eq!(
            g3.on_stop_token(false, false, true, true),
            Qwen4StopAction::AllowStop
        );
    }

    #[test]
    fn qwen4_defers_budget_close_inside_tool_call_but_catches_tool_repetition() {
        let mut g = Qwen4LoopGuard::new_with_ceiling(Some(5), Some(20), true);
        for i in 0..4u32 {
            assert_eq!(
                g.on_token_with_tool_state(100 + i, true, false, true),
                Qwen4GuardAction::None
            );
        }
        // Crossing the reasoning budget while writing a valid non-repeating `<tool_call>` defers wrap.
        assert_eq!(
            g.on_token_with_tool_state(105, true, true, true),
            Qwen4GuardAction::None
        );
        // Once the tool call finishes (`in_tool_call = false`), budget wrap fires cleanly.
        assert!(matches!(
            g.on_token_with_tool_state(106, true, false, true),
            Qwen4GuardAction::ForceCloseThink {
                reason: "reasoning_budget",
                ..
            }
        ));

        // Genuine repetition inside `<tool_call>` MUST still trigger the guard!
        let mut g2 = Qwen4LoopGuard::new_with_ceiling(Some(500), Some(2000), true);
        let mut hit = Qwen4GuardAction::None;
        for _ in 0..QWEN4_LOOP_SINGLE_TOK_CAP {
            hit = g2.on_token_with_tool_state(999, true, true, true);
            if hit != Qwen4GuardAction::None {
                break;
            }
        }
        assert!(matches!(
            hit,
            Qwen4GuardAction::ForceCloseThink {
                reason: "single_token_repeat",
                ..
            }
        ));
    }

    #[test]
    fn qwen4_cumulative_budget_exhausted_reports_true_at_turn_ceiling() {
        // Per-hop default cap 10, hard turn ceiling 25 -> TIR hops allowed up to 25 cumulative tokens.
        let mut g = Qwen4LoopGuard::new_with_ceiling(Some(10), Some(25), true);
        for hop in 0..2u32 {
            for i in 0..10u32 {
                let _ = g.on_token(100 + hop * 20 + i, true, true);
            }
            assert!(!g.is_cumulative_budget_exhausted());
            g.reset_for_tir_hop();
        }
        for i in 0..5u32 {
            let _ = g.on_token(500 + i, true, true);
        }
        assert!(
            g.is_cumulative_budget_exhausted(),
            "exhausted flag must flip at 25 so subsequent TIR continuations skip reopening <think>"
        );
    }

    #[test]
    fn detects_period_57_reasoning_cycle_and_wraps_then_catches_empty_stop() {
        let mut g = ReasoningLoopGuard::new(None);
        let unit: Vec<u32> = (1000..1057).collect();
        let mut wrapped_act = None;
        for _ in 0..5 {
            for &t in &unit {
                let act = g.on_reasoning_token(t, true);
                if !matches!(act, ReasoningGuardAction::None) {
                    wrapped_act = Some(act);
                    break;
                }
            }
            if wrapped_act.is_some() {
                break;
            }
        }
        assert_eq!(
            wrapped_act,
            Some(ReasoningGuardAction::WrapToModelHeader {
                reason: "token_cycle",
                detail: 57,
            })
        );
        assert_eq!(
            g.on_stop_token(false, false),
            ReasoningGuardAction::ForceOpenAnswer {
                include_end_msg: false,
                reason: "empty_after_wrap",
            }
        );
        assert_eq!(g.on_stop_token(false, false), ReasoningGuardAction::None);
    }

    #[test]
    fn closes_thought_end_message_into_model_header_and_respects_answered() {
        let mut g = ReasoningLoopGuard::new(None);
        assert_eq!(g.on_reasoning_token(42, true), ReasoningGuardAction::None);
        assert_eq!(
            g.on_stop_token(true, true),
            ReasoningGuardAction::WrapToModelHeader {
                reason: "thought_end_msg",
                detail: 1,
            }
        );
        g.note_content("Top-3 plan ready.");
        assert_eq!(g.on_stop_token(false, true), ReasoningGuardAction::None);
    }

    #[test]
    fn enforces_reasoning_budget_and_caps_reopened_thought() {
        let mut g = ReasoningLoopGuard::new(Some(10));
        for i in 0..9 {
            assert_eq!(g.on_reasoning_token(i, true), ReasoningGuardAction::None);
        }
        assert_eq!(
            g.on_reasoning_token(9, true),
            ReasoningGuardAction::WrapToModelHeader {
                reason: "budget",
                detail: 10,
            }
        );
        let mut escalated = None;
        for i in 0..REASONING_POST_WRAP_REOPEN_CAP {
            let act = g.on_reasoning_token(500 + i as u32, true);
            if !matches!(act, ReasoningGuardAction::None) {
                escalated = Some(act);
                break;
            }
        }
        assert_eq!(
            escalated,
            Some(ReasoningGuardAction::ForceOpenAnswer {
                include_end_msg: true,
                reason: "reopened_thought_after_wrap",
            })
        );
    }
}
