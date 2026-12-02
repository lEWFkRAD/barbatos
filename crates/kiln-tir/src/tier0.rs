//! Tier-0 stateless/public TIR engine.
//!
//! Safe for BOTH local and remote callers (zero host filesystem access, zero secrets):
//! - Native Rust `ctx_grep` / `ctx_lines` / `ctx_info` over the current prompt context.
//! - Instant (<1ms) static public `tax_lookup` tables & US Federal Tax / GAAP rule cards.
//! - Isolated `python_calc` subprocess helper (`python3 -I -S`, `RLIMIT_FSIZE=0`, AST/import
//!   allowlist, timeout-bounded, output-capped, secret-redacted).

use std::process::Stdio;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use regex::{Regex, RegexBuilder};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::io::AsyncWriteExt;
use tokio::process::Command;

use crate::security::{redact_secrets, validate_python_code};

/// Default wall-clock timeout for a Tier-0 `python_calc` invocation.
pub const DEFAULT_PYTHON_CALC_TIMEOUT: Duration = Duration::from_millis(2500);

/// Default maximum characters returned from a Tier-0 tool call.
pub const DEFAULT_TIER0_MAX_OUTPUT_CHARS: usize = 2048;

/// Prompt context metadata returned by `ctx_info()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CtxInfo {
    pub chars: usize,
    pub lines: usize,
}

/// Result of executing a Tier-0 tool call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Tier0Result {
    pub ok: bool,
    pub output: String,
    pub latency_ms: f64,
}

/// Stateless/public Tier-0 execution engine bound to a single request's prompt context.
#[derive(Debug, Clone)]
pub struct Tier0Engine {
    prompt_context: String,
    prompt_lines: Vec<String>,
    python_timeout: Duration,
    max_output_chars: usize,
    python_bin: String,
}

impl Default for Tier0Engine {
    fn default() -> Self {
        Self::new("")
    }
}

impl Tier0Engine {
    pub fn new(prompt_context: impl Into<String>) -> Self {
        let prompt_context = prompt_context.into();
        let prompt_lines = prompt_context.lines().map(String::from).collect();
        Self {
            prompt_context,
            prompt_lines,
            python_timeout: DEFAULT_PYTHON_CALC_TIMEOUT,
            max_output_chars: DEFAULT_TIER0_MAX_OUTPUT_CHARS,
            python_bin: "python3".to_string(),
        }
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.python_timeout = timeout;
        self
    }

    pub fn with_max_output_chars(mut self, max_output_chars: usize) -> Self {
        self.max_output_chars = max_output_chars;
        self
    }

    pub fn with_python_bin(mut self, python_bin: impl Into<String>) -> Self {
        self.python_bin = python_bin.into();
        self
    }

    /// Return character and line counts of the current prompt context.
    pub fn ctx_info(&self) -> CtxInfo {
        CtxInfo {
            chars: self.prompt_context.chars().count(),
            lines: self.prompt_lines.len(),
        }
    }

    /// Read 1-based inclusive line range `[start, end]` from the prompt context (capped at 200 lines).
    pub fn ctx_lines(&self, start: usize, end: usize) -> String {
        if self.prompt_lines.is_empty() {
            return String::new();
        }
        let s = start.max(1);
        if s > self.prompt_lines.len() {
            return String::new();
        }
        let capped_end = end.max(s).min(s.saturating_add(199)).min(self.prompt_lines.len());
        let mut out = String::new();
        for idx in s..=capped_end {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(&format!("{idx}: {}", self.prompt_lines[idx - 1]));
        }
        out
    }

    /// Regex grep over the current prompt context, returning `(1_based_line_no, preview)` pairs.
    /// `max_hits` is clamped to `1..=100` and each matched line is capped at 240 chars.
    pub fn ctx_grep(
        &self,
        pattern: &str,
        max_hits: usize,
        ignore_case: bool,
    ) -> Result<Vec<(usize, String)>> {
        if self.prompt_lines.is_empty() || pattern.is_empty() {
            return Ok(Vec::new());
        }
        let rx: Regex = RegexBuilder::new(pattern)
            .case_insensitive(ignore_case)
            .size_limit(1 << 20)
            .build()
            .with_context(|| format!("invalid ctx_grep regex pattern: {pattern:?}"))?;

        let cap = max_hits.clamp(1, 100);
        let mut hits = Vec::new();
        for (idx, line) in self.prompt_lines.iter().enumerate() {
            if rx.is_match(line) {
                let preview: String = line.chars().take(240).collect();
                hits.push((idx + 1, preview));
                if hits.len() >= cap {
                    break;
                }
            }
        }
        Ok(hits)
    }

    /// Instant (<1ms) static public US Federal Tax & US GAAP table/rule lookup.
    pub fn tax_lookup(&self, topic: &str) -> Value {
        tax_lookup(topic)
    }

    /// Execute a pure-Python calculation inside an isolated, zero-FS, timeout-bounded `python3 -I -S` subprocess.
    pub async fn python_calc(&self, code: &str) -> Tier0Result {
        let t0 = Instant::now();
        if let Err(err) = validate_python_code(code, false) {
            return Tier0Result {
                ok: false,
                output: format!("ERROR: {err}"),
                latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
            };
        }

        let payload = match serde_json::to_vec(&json!({
            "code": code,
            "prompt_text": self.prompt_context,
        })) {
            Ok(bytes) => bytes,
            Err(e) => {
                return Tier0Result {
                    ok: false,
                    output: format!("ERROR: failed to encode python_calc input: {e}"),
                    latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
                };
            }
        };

        let mut cmd = Command::new(&self.python_bin);
        cmd.args(["-I", "-S", "-c", PYTHON_CALC_SANDBOX_SCRIPT])
            .env_clear()
            .current_dir(std::env::temp_dir())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                return Tier0Result {
                    ok: false,
                    output: format!("ERROR: failed to spawn {}: {e}", self.python_bin),
                    latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
                };
            }
        };

        if let Some(mut stdin) = child.stdin.take() {
            if let Err(e) = stdin.write_all(&payload).await {
                let _ = child.kill().await;
                return Tier0Result {
                    ok: false,
                    output: format!("ERROR: sandbox stdin write failed: {e}"),
                    latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
                };
            }
            drop(stdin);
        }

        let wait_fut = child.wait_with_output();
        let output = match tokio::time::timeout(self.python_timeout, wait_fut).await {
            Ok(Ok(out)) => out,
            Ok(Err(e)) => {
                return Tier0Result {
                    ok: false,
                    output: format!("ERROR: sandbox wait failed: {e}"),
                    latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
                };
            }
            Err(_) => {
                return Tier0Result {
                    ok: false,
                    output: format!(
                        "ERROR: timeout after {:.1}s",
                        self.python_timeout.as_secs_f64()
                    ),
                    latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
                };
            }
        };

        let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let stdout_str = String::from_utf8_lossy(&output.stdout).trim().to_string();
        let stderr_str = String::from_utf8_lossy(&output.stderr).trim().to_string();

        if let Ok(parsed) = serde_json::from_str::<Value>(&stdout_str) {
            if let Some(out) = parsed.get("out").and_then(Value::as_str) {
                let clipped = clip_and_redact(out, self.max_output_chars);
                let ok = !clipped.starts_with("ERROR:");
                return Tier0Result {
                    ok,
                    output: clipped,
                    latency_ms,
                };
            }
        }

        if !output.status.success() {
            let msg = if !stderr_str.is_empty() {
                format!("ERROR: {stderr_str}")
            } else {
                format!("ERROR: sandbox exited with status {}", output.status)
            };
            return Tier0Result {
                ok: false,
                output: clip_and_redact(&msg, self.max_output_chars),
                latency_ms,
            };
        }

        let clipped = clip_and_redact(&stdout_str, self.max_output_chars);
        Tier0Result {
            ok: !clipped.starts_with("ERROR:"),
            output: clipped,
            latency_ms,
        }
    }

    /// Unified dispatcher for any Tier-0 tool (`python_calc`, `calc`, `tax_lookup`, `ctx_grep`, `ctx_lines`, `ctx_info`).
    pub async fn execute(&self, tool_name: &str, args: &Value) -> Tier0Result {
        let t0 = Instant::now();
        match tool_name {
            "python_calc" | "calc" => {
                let code = extract_calc_arg(args);
                self.python_calc(&code).await
            }
            "tax_lookup" => {
                let topic = args
                    .get("topic")
                    .or_else(|| args.get("query"))
                    .and_then(Value::as_str)
                    .unwrap_or("list");
                let val = self.tax_lookup(topic);
                let ok = val.get("error").is_none();
                let rendered = serde_json::to_string_pretty(&val).unwrap_or_else(|_| val.to_string());
                Tier0Result {
                    ok,
                    output: clip_and_redact(&rendered, self.max_output_chars),
                    latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
                }
            }
            "ctx_grep" => {
                let pattern = args
                    .get("pattern")
                    .or_else(|| args.get("query"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let max_hits = args
                    .get("max_hits")
                    .and_then(Value::as_u64)
                    .map(|n| n as usize)
                    .unwrap_or(40);
                let ignore_case = args
                    .get("ignore_case")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                match self.ctx_grep(pattern, max_hits, ignore_case) {
                    Ok(hits) => {
                        let out = if hits.is_empty() {
                            format!("(0 matches for {pattern:?})")
                        } else {
                            hits.iter()
                                .map(|(ln, txt)| format!("{ln}: {txt}"))
                                .collect::<Vec<_>>()
                                .join("\n")
                        };
                        Tier0Result {
                            ok: true,
                            output: clip_and_redact(&out, self.max_output_chars),
                            latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
                        }
                    }
                    Err(e) => Tier0Result {
                        ok: false,
                        output: format!("ERROR: {e}"),
                        latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    },
                }
            }
            "ctx_lines" => {
                let start = args
                    .get("start")
                    .or_else(|| args.get("start_line"))
                    .and_then(Value::as_u64)
                    .map(|n| n as usize)
                    .unwrap_or(1);
                let end = args
                    .get("end")
                    .or_else(|| args.get("end_line"))
                    .and_then(Value::as_u64)
                    .map(|n| n as usize)
                    .unwrap_or(start + 79);
                let out = self.ctx_lines(start, end);
                Tier0Result {
                    ok: true,
                    output: clip_and_redact(&out, self.max_output_chars),
                    latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
                }
            }
            "ctx_info" => {
                let info = self.ctx_info();
                Tier0Result {
                    ok: true,
                    output: json!({ "chars": info.chars, "lines": info.lines }).to_string(),
                    latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
                }
            }
            other => Tier0Result {
                ok: false,
                output: format!("ERROR: unknown Tier-0 tool '{other}'"),
                latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
            },
        }
    }
}

/// Extract Python code or topic string from a tool_call arguments JSON object/string.
pub fn extract_calc_arg(args: &Value) -> String {
    if let Some(obj) = args.as_object() {
        for key in [
            "code",
            "topic",
            "expression",
            "expr",
            "script",
            "python",
            "query",
            "input",
        ] {
            if let Some(s) = obj.get(key).and_then(Value::as_str) {
                if !s.trim().is_empty() {
                    return s.to_string();
                }
            }
        }
        for val in obj.values() {
            if let Some(s) = val.as_str() {
                if !s.trim().is_empty() {
                    return s.to_string();
                }
            }
        }
        return String::new();
    }
    if let Some(s) = args.as_str() {
        let trimmed = s.trim();
        if let Ok(parsed) = serde_json::from_str::<Value>(trimmed) {
            if parsed.is_object() {
                return extract_calc_arg(&parsed);
            }
            if let Some(inner) = parsed.as_str() {
                return inner.to_string();
            }
        }
        return trimmed.to_string();
    }
    String::new()
}

fn clip_and_redact(raw: &str, max_chars: usize) -> String {
    let clean = redact_secrets(raw.trim());
    if clean.is_empty() {
        return "(no output)".to_string();
    }
    let char_count = clean.chars().count();
    if char_count <= max_chars {
        return clean;
    }
    let keep = max_chars.saturating_sub(16);
    let prefix: String = clean.chars().take(keep).collect();
    format!("{}\n... [truncated]", prefix.trim_end())
}

// ---------------------------------------------------------------------------
// Static public US Federal Tax & US GAAP lookup tables
// ---------------------------------------------------------------------------

const TAX_TOPICS: &[&str] = &[
    "1031",
    "amt_2026",
    "asc606",
    "asc842",
    "brackets_2026",
    "deadlines",
    "macrs",
    "qbi",
    "scorp_basis",
    "sec453",
    "wash_sale",
];

const TAX_ALIASES: &[(&str, &str)] = &[
    ("2026", "brackets_2026"),
    ("brackets", "brackets_2026"),
    ("standard_deduction", "brackets_2026"),
    ("amt", "amt_2026"),
    ("sec1031", "1031"),
    ("like-kind", "1031"),
    ("like_kind", "1031"),
    ("boot", "1031"),
    ("1367", "scorp_basis"),
    ("s-corp", "scorp_basis"),
    ("scorp", "scorp_basis"),
    ("aaa", "scorp_basis"),
    ("depreciation", "macrs"),
    ("168", "macrs"),
    ("mid-quarter", "macrs"),
    ("mid_quarter", "macrs"),
    ("half-year", "macrs"),
    ("453", "sec453"),
    ("installment", "sec453"),
    ("1245", "sec453"),
    ("recapture", "sec453"),
    ("1091", "wash_sale"),
    ("wash", "wash_sale"),
    ("199a", "qbi"),
    ("lease", "asc842"),
    ("842", "asc842"),
    ("606", "asc606"),
    ("ssp", "asc606"),
    ("revenue", "asc606"),
    ("due", "deadlines"),
    ("7503", "deadlines"),
    ("calendar", "deadlines"),
];

/// Instant (<1ms) authoritative US Federal Tax & GAAP table lookup (zero network).
pub fn tax_lookup(topic: &str) -> Value {
    let q = topic.trim().to_ascii_lowercase();
    if matches!(q.as_str(), "" | "list" | "help" | "topics" | "all") {
        return json!(TAX_TOPICS);
    }
    if let Some(card) = tax_card_by_key(&q) {
        return card;
    }
    for &(alias, key) in TAX_ALIASES {
        if alias == q {
            if let Some(card) = tax_card_by_key(key) {
                return card;
            }
        }
    }
    for &(alias, key) in TAX_ALIASES {
        if q.contains(alias) || alias.contains(q.as_str()) {
            if let Some(card) = tax_card_by_key(key) {
                return card;
            }
        }
    }
    for &key in TAX_TOPICS {
        if q.contains(key) || key.contains(q.as_str()) {
            if let Some(card) = tax_card_by_key(key) {
                return card;
            }
        }
    }
    json!({
        "error": format!("Unknown topic '{topic}'"),
        "available_topics": TAX_TOPICS,
    })
}

fn tax_card_by_key(key: &str) -> Option<Value> {
    match key {
        "brackets_2026" => Some(json!({
            "title": "2026 Federal Income Tax Brackets & Standard Deduction (Rev. Proc. 2025-32 / OBBBA)",
            "standard_deduction": {"Single": 16100, "MFJ": 32200, "HOH": 24150, "MFS": 16100},
            "mfj_brackets": [
                [24800, 0.10],
                [100800, 0.12],
                [211400, 0.22],
                [403550, 0.24],
                [512450, 0.32],
                [768700, 0.35],
                [null, 0.37]
            ],
            "single_brackets": [
                [12400, 0.10],
                [50400, 0.12],
                [105700, 0.22],
                [201775, 0.24],
                [256225, 0.32],
                [640600, 0.35],
                [null, 0.37]
            ],
            "formula": "Progressive marginal tax: sum((min(taxable, cap) - prev_cap) * rate) for each bracket."
        })),
        "amt_2026" => Some(json!({
            "title": "2026 Federal Individual AMT Parameters (IRC §55)",
            "exemption": {"Single": 90100, "MFJ": 140200},
            "phaseout_start": {"Single": 500000, "MFJ": 1000000},
            "phaseout_rate": 0.25,
            "rate_26_up_to": {"Single": 244500, "MFJ": 244500},
            "rates": [0.26, 0.28],
            "formula": "allowed_ex = max(0, ex - 0.25 * max(0, AMTI - phaseout_start)); AMT_base = max(0, AMTI - allowed_ex); TMT = 26%/28% on AMT_base; AMT = max(0, TMT - regular_tax)."
        })),
        "1031" => Some(json!({
            "title": "IRC §1031 Like-Kind Exchange Boot-Netting & Basis Rules (Treas. Reg. §1.1031(d)-2)",
            "critical_rules": [
                "1. Realized Gain = FMV_relinquished - Adjusted_Basis_relinquished - Selling_Costs.",
                "2. Asymmetric Boot-Netting Trap: Excess mortgage ASSUMED offsets debt_relieved ONLY — it NEVER offsets cash boot RECEIVED.",
                "3. Net Mortgage Boot Received = max(0, debt_relieved - debt_assumed - cash_paid).",
                "4. Cash Boot Received = cash_received (CANNOT be reduced by excess mortgage assumed).",
                "5. Total Boot Received = cash_received + max(0, debt_relieved - debt_assumed - cash_paid) + FMV_non_like_kind_received.",
                "6. Recognized Gain = min(max(0, Realized_Gain), Total_Boot_Received).",
                "7. Deferred Gain = Realized_Gain - Recognized_Gain.",
                "8. Replacement_Basis = FMV_replacement - Deferred_Gain = Adjusted_Basis_relinquished + Recognized_Gain + debt_assumed + cash_paid - debt_relieved - cash_received."
            ]
        })),
        "scorp_basis" => Some(json!({
            "title": "S-Corporation Shareholder Stock & Debt Basis Ordering (IRC §1367(a), Treas. Reg. §1.1367-1(f))",
            "ordering_steps": [
                "Step 1 (Increases): Add income + tax-exempt income (restore previously reduced debt basis FIRST before stock basis).",
                "Step 2 (Distributions): Subtract distributions from STOCK basis ONLY (never debt basis); excess = Capital Gain.",
                "Step 3 (Nondeductible Expenses): Subtract from stock basis, then debt basis BEFORE ordinary losses (absent §1.1367-1(g) election).",
                "Step 4 (Losses & Deductions): Subtract from remaining stock basis, then direct shareholder loan basis; excess is suspended."
            ],
            "key_trap": "Shareholder-guaranteed third-party bank loans do NOT create S-Corp debt basis — only direct loans from the shareholder."
        })),
        "macrs" => Some(json!({
            "title": "IRS MACRS GDS Depreciation Tables (IRC §168, Rev. Proc. 87-57 / Pub. 946)",
            "mid_quarter_test": "If >40% of aggregate depreciable personal property basis (excluding §179 and real property) is placed in service in Q4, Mid-Quarter convention applies.",
            "half_year_pct": {
                "3yr_200db": [33.33, 44.45, 14.81, 7.41],
                "5yr_200db": [20.00, 32.00, 19.20, 11.52, 11.52, 5.76],
                "7yr_200db": [14.29, 24.49, 17.49, 12.49, 8.93, 8.92, 8.93, 4.46],
                "10yr_200db": [10.00, 18.00, 14.40, 11.52, 9.22, 7.37, 6.55, 6.55, 6.56, 6.55, 3.28],
                "15yr_150db": [5.00, 9.50, 8.55, 7.70, 6.93, 6.23, 5.90, 5.90, 5.91, 5.90, 5.91, 5.90, 5.91, 5.90, 5.91, 2.95]
            },
            "real_property": "Mid-month convention, straight-line: 27.5 yrs residential rental, 39.0 yrs nonresidential commercial.",
            "depreciation_ordering": "1. Sec. 179 -> 2. Bonus depreciation -> 3. Regular MACRS table %."
        })),
        "sec453" => Some(json!({
            "title": "IRC §453 Installment Sale & §453(i) / §1245 Depreciation Recapture",
            "rules": [
                "1. Total Realized Gain = Selling_Price - Selling_Expenses - Adjusted_Basis.",
                "2. IRC §453(i): ALL §1245 recapture = min(Accumulated_Depr, Total_Gain) recognized as Ordinary Income in Year 1.",
                "3. Adjusted Basis for Gross Profit = Original_Adjusted_Basis + Selling_Expenses + Sec1245_Recapture_Recognized.",
                "4. Gross Profit = Selling_Price - Adjusted_Basis_for_GP.",
                "5. Contract Price = Selling_Price - Mortgages_Assumed + max(0, Mortgages_Assumed - Adjusted_Basis_for_GP).",
                "6. GPR = Gross_Profit / Contract_Price; Year 1 §1231 Gain = (Year1_Cash + Excess_Mortgage) * GPR."
            ]
        })),
        "wash_sale" => Some(json!({
            "title": "IRC §1091 Wash-Sale Rule (61-Day Window)",
            "rules": [
                "1. Applies ONLY to sales at a loss (proceeds < basis).",
                "2. Window: 30 days BEFORE through 30 days AFTER loss sale date.",
                "3. Partial replacement splits the replacement lot into washed + unwashed shares.",
                "4. Disallowed loss is added to washed replacement lot cost basis; holding period tacks."
            ]
        })),
        "qbi" => Some(json!({
            "title": "IRC §199A Qualified Business Income (QBI) Deduction",
            "rules": [
                "1. Base QBI deduction = 20% of QBI, capped at 20% of (Taxable_Income - Net_Capital_Gain).",
                "2. Above upper threshold: W-2/UBIA cap = max(50% * W2_wages, 25% * W2_wages + 2.5% * UBIA).",
                "3. SSTB phases out inside phase-in range and is 0 above upper threshold."
            ]
        })),
        "asc842" => Some(json!({
            "title": "US GAAP ASC 842 Lease Accounting",
            "rules": [
                "1. Initial Lease Liability = PV of remaining lease payments at implicit rate or IBR.",
                "2. Initial ROU Asset = Initial_Lease_Liability + Prepaid_Payments + Initial_Direct_Costs - Lease_Incentives.",
                "3. Operating Lease: straight-line lease expense; Finance Lease: separate interest + ROU amortization."
            ]
        })),
        "asc606" => Some(json!({
            "title": "US GAAP ASC 606 Revenue Recognition (Standalone Selling Price Allocation)",
            "rules": [
                "1. Allocate Transaction Price proportionally by Standalone Selling Price (SSP).",
                "2. Recognize point-in-time on control transfer; over-time ratably over service period."
            ]
        })),
        "deadlines" => Some(json!({
            "title": "Federal Tax Filing Deadlines & Statutory Clocks (IRC §7503)",
            "calendar_year_due_dates": {
                "Form 1065 (Partnership)": "March 15 (6-mo ext: Sept 15)",
                "Form 1120-S (S-Corp)": "March 15 (6-mo ext: Sept 15)",
                "Form 1040 (Individual)": "April 15 (6-mo ext: Oct 15)",
                "Form 1120 (C-Corp)": "April 15 (6-mo ext: Oct 15)",
                "Form 1041 (Trust/Estate)": "April 15 (5.5-mo ext: Sept 30)",
                "Form 990 (Exempt Org)": "May 15 (6-mo ext: Nov 15)"
            },
            "sec7503": "Weekend/DC holiday due dates shift to next business day.",
            "sec1031_clocks": "45 calendar days to identify; 180 calendar days (or return due date w/ ext) to close. NO §7503 extension."
        })),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Isolated Python-3 Tier-0 sandbox runner script
// ---------------------------------------------------------------------------

const PYTHON_CALC_SANDBOX_SCRIPT: &str = r#"
import ast, bisect, calendar, cmath, collections, contextlib, copy, csv, dataclasses, datetime
import decimal, enum, fractions, functools, heapq, io, itertools, json, math, operator
import random, re, resource, sqlite3, statistics, string, sys, typing

try:
    resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
except Exception:
    pass
try:
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
except Exception:
    pass
try:
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
except Exception:
    pass

_ALLOWED_STD = {
    "bisect": bisect, "calendar": calendar, "cmath": cmath, "collections": collections,
    "copy": copy, "csv": csv, "dataclasses": dataclasses, "datetime": datetime,
    "decimal": decimal, "enum": enum, "fractions": fractions, "functools": functools,
    "heapq": heapq, "io": io, "itertools": itertools, "json": json, "math": math,
    "operator": operator, "random": random, "re": re, "statistics": statistics,
    "string": string, "typing": typing,
}

def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0:
        raise ImportError("relative imports are not allowed")
    root = name.split(".")[0]
    if root in _ALLOWED_STD:
        return _ALLOWED_STD[root]
    raise ImportError(f"module {name!r} is not allowed in Tier-0 calc sandbox")

raw = sys.stdin.read()
req = json.loads(raw)
code = req.get("code", "")
prompt_text = req.get("prompt_text", "")
prompt_lines = prompt_text.splitlines()

def _ctx_info():
    return {"chars": len(prompt_text), "lines": len(prompt_lines)}

def _ctx_lines(start=1, end=80):
    if not prompt_lines:
        return ""
    s = max(1, int(start))
    e = min(len(prompt_lines), max(s, min(int(end), s + 199)))
    return "\n".join(f"{i}: {prompt_lines[i - 1]}" for i in range(s, e + 1))

def _ctx_grep(pattern, max_hits=40, ignore_case=False):
    if not prompt_lines or not pattern:
        return []
    flags = re.IGNORECASE if ignore_case else 0
    rx = re.compile(str(pattern), flags)
    cap = max(1, min(100, int(max_hits)))
    hits = []
    for idx, ln in enumerate(prompt_lines, 1):
        if rx.search(ln):
            hits.append((idx, ln[:240]))
            if len(hits) >= cap:
                break
    return hits

def _mem_db():
    return sqlite3.connect(":memory:")

_SAFE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "bin": bin, "bool": bool, "bytes": bytes,
    "callable": callable, "chr": chr, "classmethod": classmethod, "complex": complex,
    "dict": dict, "divmod": divmod, "enumerate": enumerate, "filter": filter, "float": float,
    "format": format, "frozenset": frozenset, "hasattr": hasattr, "hash": hash, "hex": hex,
    "id": id, "int": int, "isinstance": isinstance, "issubclass": issubclass, "iter": iter,
    "len": len, "list": list, "map": map, "max": max, "min": min, "next": next, "oct": oct,
    "ord": ord, "pow": pow, "print": print, "property": property, "range": range,
    "repr": repr, "reversed": reversed, "round": round, "set": set, "slice": slice,
    "sorted": sorted, "staticmethod": staticmethod, "str": str, "sum": sum, "tuple": tuple,
    "zip": zip, "__build_class__": __build_class__, "__import__": _safe_import,
    "ArithmeticError": ArithmeticError, "AssertionError": AssertionError,
    "AttributeError": AttributeError, "Exception": Exception, "ImportError": ImportError,
    "IndexError": IndexError, "KeyError": KeyError, "NotImplementedError": NotImplementedError,
    "OverflowError": OverflowError, "RuntimeError": RuntimeError, "StopIteration": StopIteration,
    "TypeError": TypeError, "ValueError": ValueError, "ZeroDivisionError": ZeroDivisionError,
}

_NS = {
    "__builtins__": _SAFE_BUILTINS, "__name__": "__calc__",
    "ctx_info": _ctx_info, "ctx_lines": _ctx_lines, "ctx_grep": _ctx_grep, "mem_db": _mem_db,
    "Decimal": decimal.Decimal, "Fraction": fractions.Fraction,
    "date": datetime.date, "datetime": datetime.datetime, "timedelta": datetime.timedelta,
    "dataclass": dataclasses.dataclass, "field": dataclasses.field,
    "Counter": collections.Counter, "defaultdict": collections.defaultdict, "deque": collections.deque,
    "math": math, "cmath": cmath, "csv": csv, "json": json, "re": re,
    "itertools": itertools, "collections": collections, "statistics": statistics,
    "sqrt": math.sqrt, "isqrt": math.isqrt, "gcd": math.gcd, "lcm": math.lcm,
    "comb": math.comb, "perm": math.perm, "factorial": math.factorial, "pi": math.pi, "e": math.e,
}

buf = io.StringIO()
try:
    tree = ast.parse(code, filename="<calc>", mode="exec")
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last = tree.body[-1].value
        is_print = isinstance(last, ast.Call) and isinstance(last.func, ast.Name) and last.func.id == "print"
        if not is_print:
            assign = ast.Assign(targets=[ast.Name(id="_calc_out", ctx=ast.Store())], value=last)
            printer = ast.If(
                test=ast.Compare(left=ast.Name(id="_calc_out", ctx=ast.Load()), ops=[ast.IsNot()], comparators=[ast.Constant(value=None)]),
                body=[ast.Expr(value=ast.Call(func=ast.Name(id="print", ctx=ast.Load()), args=[ast.Name(id="_calc_out", ctx=ast.Load())], keywords=[]))],
                orelse=[],
            )
            tree.body[-1:] = [assign, printer]
            ast.fix_missing_locations(tree)
    compiled = compile(tree, "<calc>", "exec")
    with contextlib.redirect_stdout(buf):
        exec(compiled, _NS, _NS)
    out = buf.getvalue()
except BaseException as exc:
    out = buf.getvalue()
    if out and not out.endswith("\n"):
        out += "\n"
    out += f"ERROR: {type(exc).__name__}: {exc}"

sys.stdout.write(json.dumps({"out": out}) + "\n")
sys.stdout.flush()
"#;
