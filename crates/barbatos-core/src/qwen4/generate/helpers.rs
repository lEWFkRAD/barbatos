//! Turn lifecycle guards, async delta batching, TIR schema dedup, and piggyback tile helpers.

use super::super::runtime::Qwen4PeerRuntime;

pub(super) const QWEN4_MAX_TOOL_CALL_BUF_BYTES: usize = 65_536;

/// Whether to skip injecting redundant native TIR tool schemas (`fs_inspect`, `kb_recall`,
/// `ctx_grep`/`ctx_lines`/`ctx_info`) when `intercept_enabled` is active and the outer harness
/// already exposes the transparently intercepted equivalents (`read_file`/`search_files`,
/// `hindsight_recall`). Defaults to `true` (`BARBATOS_QWEN4_DEDUP_TIR_SCHEMAS=0` disables).
pub(crate) fn qwen4_dedup_tir_schemas_enabled() -> bool {
    super::super::runtime_config::dedup_tir_schemas_from_env()
}

/// Returns `true` when `tir_tool_name` is redundant in `<tools>` because `intercept_enabled`
/// already transparently intercepts equivalent outer harness tools in-GPU.
/// Note: `TirSessionFsm` still accepts direct calls to these native TIR tools if emitted.
pub(crate) fn is_redundant_tir_tool_schema(
    tir_tool_name: &str,
    intercept_enabled: bool,
    client_tool_names: &std::collections::HashSet<String>,
    dedup_enabled: bool,
) -> bool {
    if !dedup_enabled || !intercept_enabled {
        return false;
    }
    let has_outer_fs =
        client_tool_names.contains("read_file") && client_tool_names.contains("search_files");
    match tir_tool_name {
        "fs_inspect" | "ctx_grep" | "ctx_lines" | "ctx_info" => has_outer_fs,
        "kb_recall" => client_tool_names.contains("hindsight_recall"),
        _ => false,
    }
}

pub(super) struct TurnGuard<'a>(pub(super) &'a std::sync::atomic::AtomicUsize);
impl Drop for TurnGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }
}

/// Decrements `decoding_turns` on turn exit AND notifies `batch_cv` under a brief `batch_q`
/// lock so the batch driver never stalls up to `wait_cap` waiting for a finished lane.
pub(super) struct DecodeTurnGuard<'a>(pub(super) &'a Qwen4PeerRuntime);
impl Drop for DecodeTurnGuard<'_> {
    fn drop(&mut self) {
        self.0
            .decoding_turns
            .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
        let _g = self.0.batch_q.lock().unwrap_or_else(|e| e.into_inner());
        self.0.batch_cv.notify_all();
    }
}

pub(super) struct DecodePauseGuard<'a>(&'a Qwen4PeerRuntime);

impl<'a> DecodePauseGuard<'a> {
    pub(super) fn pause(rt: &'a Qwen4PeerRuntime) -> Self {
        rt.decoding_turns
            .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
        rt.prefilling_turns
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        {
            let _g = rt.batch_q.lock().unwrap_or_else(|e| e.into_inner());
            rt.batch_cv.notify_all();
        }
        Self(rt)
    }
}

impl Drop for DecodePauseGuard<'_> {
    fn drop(&mut self) {
        self.0
            .prefilling_turns
            .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
        self.0
            .decoding_turns
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        let _g = self.0.batch_q.lock().unwrap_or_else(|e| e.into_inner());
        self.0.batch_cv.notify_all();
    }
}

/// Reusable zero-allocation (after warmup) delta staging buffer allowing a decode worker to
/// enqueue step `N+1` onto the GPU batch driver BEFORE invoking potentially allocating/blocking
/// `on_delta` SSE callbacks (SGLang-style async overlap).
pub(super) struct DeltaBatchBuf {
    buf: String,
    spans: Vec<(usize, usize, bool)>,
}

impl DeltaBatchBuf {
    pub(super) fn with_capacity(bytes: usize) -> Self {
        Self {
            buf: String::with_capacity(bytes),
            spans: Vec::with_capacity(8),
        }
    }

    #[inline]
    pub(super) fn push(&mut self, text: &str, is_reasoning: bool) {
        if text.is_empty() {
            return;
        }
        let start = self.buf.len();
        self.buf.push_str(text);
        let end = self.buf.len();
        if let Some(last) = self.spans.last_mut() {
            if last.2 == is_reasoning && last.1 == start {
                last.1 = end;
                return;
            }
        }
        self.spans.push((start, end, is_reasoning));
    }

    #[inline]
    pub(super) fn flush<F: FnMut(&str, bool)>(&mut self, on_delta: &mut F) {
        if self.spans.is_empty() {
            return;
        }
        for &(start, end, is_reasoning) in &self.spans {
            on_delta(&self.buf[start..end], is_reasoning);
        }
        self.spans.clear();
        self.buf.clear();
    }
}

#[inline]
pub(super) fn flush_pending_tool_calls<G: FnMut(String, serde_json::Value)>(
    pending: &mut Vec<(String, serde_json::Value)>,
    on_tool_call: &mut G,
) {
    if pending.is_empty() {
        return;
    }
    for (name, args) in pending.drain(..) {
        on_tool_call(name, args);
    }
}

#[cfg(test)]
#[inline]
pub(super) fn parse_df2_prefill_tail(raw: Option<&str>) -> usize {
    super::super::runtime_config::parse_df2_prefill_tail(raw)
}

pub(crate) fn qwen4_df2_prefill_tail() -> usize {
    super::super::runtime_config::global().df2_prefill_tail
}

#[cfg(test)]
#[inline]
pub(super) fn parse_piggyback_disabled(raw: Option<&str>) -> bool {
    super::super::runtime_config::parse_piggyback_disabled(raw)
}

pub(crate) fn qwen4_piggyback_disabled() -> bool {
    super::super::runtime_config::global().disable_piggyback
}

#[cfg(test)]
#[inline]
pub(super) fn parse_piggyback_chunk(raw: Option<&str>, default: usize) -> usize {
    super::super::runtime_config::parse_piggyback_chunk(raw, default)
}

pub(crate) fn qwen4_piggyback_chunks() -> (usize, usize) {
    let cfg = super::super::runtime_config::global();
    (cfg.interactive_piggyback_chunk, cfg.bg_piggyback_chunk)
}

/// Compute a tile-aligned piggyback prefill chunk size so `take + eff_dec` fits inside the
/// target GEMM M-tile bucket (`128`, `256`, or `512`) and avoids a +50% CTA tail wave.
///
/// When `remaining` already fits within a single chunk (`<= target_chunk.min(max_piggy_rows)`),
/// returns `remaining` directly so we never split into a tiny extra pass.
#[inline]
pub(crate) fn aligned_piggyback_take(
    remaining: usize,
    target_chunk: usize,
    max_piggy_rows: usize,
    dec_now: usize,
) -> usize {
    if remaining == 0 {
        return 0;
    }
    let cap = target_chunk.min(max_piggy_rows).max(1);
    if remaining <= cap {
        return remaining;
    }
    let eff_dec = dec_now.min(crate::qwen4::QWEN4_MAX_BATCH_DECODE);
    let min_chunk = 64.min(cap);
    let aligned = target_chunk
        .saturating_sub(eff_dec)
        .min(max_piggy_rows)
        .max(min_chunk);
    remaining.min(aligned)
}

/// Clip a piggybackable chunk that would cross `df2_start` back to `df2_start - off` so
/// pre-tail tokens stay on the shared piggyback path instead of pushing up to ~1,023 tokens
/// onto exclusive `exec.lock()`.
#[inline]
pub(crate) fn clip_take_before_df2_tail(
    off: usize,
    take: usize,
    df2_start: usize,
    can_piggyback: bool,
    want_df2_tail: bool,
) -> usize {
    if can_piggyback && want_df2_tail && off < df2_start && off.saturating_add(take) > df2_start {
        df2_start - off
    } else {
        take
    }
}

/// Returns `true` only when an in-progress `<tool_call>` block could trigger in-loop TIR
/// interception (or flush a pending TIR batch) when `</tool_call>` closes.
/// Pure outer tools (`write_file`, `edit_file`, `web_fetch`, `mcp_plugin`, `loop_track`, etc.)
/// never trigger TIR interception and therefore keep full batched DFlash2 speculation active
/// instead of dropping `max_d` to 0 and poisoning sibling concurrent lanes.
pub(crate) fn tool_call_may_intercept_tir(
    tool_call_buf: &str,
    any_tir_enabled: bool,
    emitted_outer_tool_calls: bool,
    has_pending_tir_batch: bool,
) -> bool {
    if !any_tir_enabled || emitted_outer_tool_calls {
        return false;
    }
    if has_pending_tir_batch {
        return true;
    }
    let Some(fn_start) = tool_call_buf.find("<function=") else {
        return true;
    };
    let after = &tool_call_buf[fn_start + "<function=".len()..];
    let Some(fn_end) = after.find('>') else {
        return true;
    };
    let name = after[..fn_end].trim();
    if name.is_empty() {
        return true;
    }
    barbatos_tir::TIER0_TOOL_NAMES.contains(&name)
        || barbatos_tir::TIER1_KERNEL_NAMES.contains(&name)
        || barbatos_tir::INTERCEPT_CANDIDATE_TOOLS.contains(&name)
}
