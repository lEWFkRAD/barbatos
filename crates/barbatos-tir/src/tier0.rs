//! Tier-0 stateless/public TIR engine.
//!
//! Safe for BOTH local and remote callers (zero host filesystem access, zero secrets):
//! - Native Rust `ctx_grep` / `ctx_lines` / `ctx_info` over the current prompt context.
//! - Isolated `python_calc` subprocess helper (`python3 -I -S`, `RLIMIT_FSIZE=0`, AST/import
//!   allowlist, timeout-bounded, output-capped, secret-redacted).

use std::process::Stdio;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use regex::{Regex, RegexBuilder};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::Command;
use tokio::sync::Semaphore;

use crate::security::{redact_secrets, validate_python_code};

/// Maximum concurrent `python_calc` subprocesses per process.
const MAX_CONCURRENT_PYTHON_CALC: usize = 4;

/// Hard upper bound on bytes captured from `python_calc` stdout/stderr pipes.
const MAX_SUBPROCESS_CAPTURE_BYTES: u64 = 65_536;

fn python_calc_semaphore() -> &'static Arc<Semaphore> {
    static SEM: OnceLock<Arc<Semaphore>> = OnceLock::new();
    SEM.get_or_init(|| Arc::new(Semaphore::new(MAX_CONCURRENT_PYTHON_CALC)))
}

/// Default wall-clock timeout for a Tier-0 `python_calc` invocation.
pub const DEFAULT_PYTHON_CALC_TIMEOUT: Duration = Duration::from_millis(2500);

/// Default maximum characters returned from a Tier-0 tool call.
pub const DEFAULT_TIER0_MAX_OUTPUT_CHARS: usize = 8192;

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

        let _permit = match tokio::time::timeout(
            self.python_timeout,
            python_calc_semaphore().acquire(),
        )
        .await
        {
            Ok(Ok(p)) => p,
            Ok(Err(_)) => {
                return Tier0Result {
                    ok: false,
                    output: "ERROR: sandbox concurrency semaphore closed".to_string(),
                    latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
                };
            }
            Err(_) => {
                return Tier0Result {
                    ok: false,
                    output: format!(
                        "ERROR: timeout waiting for sandbox slot after {:.1}s",
                        self.python_timeout.as_secs_f64()
                    ),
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

        let mut stdin_opt = child.stdin.take();
        let stdout_opt = child.stdout.take();
        let stderr_opt = child.stderr.take();

        let io_fut = async {
            let write_fut = async {
                if let Some(mut stdin) = stdin_opt.take() {
                    stdin.write_all(&payload).await?;
                    stdin.shutdown().await?;
                }
                Ok::<(), std::io::Error>(())
            };
            let read_stdout_fut = async {
                let mut buf = Vec::new();
                if let Some(stdout) = stdout_opt {
                    let mut limited = stdout.take(MAX_SUBPROCESS_CAPTURE_BYTES);
                    limited.read_to_end(&mut buf).await?;
                }
                Ok::<Vec<u8>, std::io::Error>(buf)
            };
            let read_stderr_fut = async {
                let mut buf = Vec::new();
                if let Some(stderr) = stderr_opt {
                    let mut limited = stderr.take(MAX_SUBPROCESS_CAPTURE_BYTES);
                    limited.read_to_end(&mut buf).await?;
                }
                Ok::<Vec<u8>, std::io::Error>(buf)
            };

            let (write_res, out_res, err_res) =
                tokio::join!(write_fut, read_stdout_fut, read_stderr_fut);
            let status = child.wait().await?;
            let stdout_bytes = out_res?;
            let stderr_bytes = err_res?;
            if let Err(e) = write_res {
                if e.kind() != std::io::ErrorKind::BrokenPipe
                    && stdout_bytes.is_empty()
                    && stderr_bytes.is_empty()
                {
                    return Err(e);
                }
            }
            Ok::<(std::process::ExitStatus, Vec<u8>, Vec<u8>), std::io::Error>((
                status,
                stdout_bytes,
                stderr_bytes,
            ))
        };

        let io_res = tokio::time::timeout(self.python_timeout, io_fut).await;
        let (status, stdout_bytes, stderr_bytes) = match io_res {
                Ok(Ok(res)) => res,
                Ok(Err(e)) => {
                    let _ = child.kill().await;
                    let _ = child.wait().await;
                    return Tier0Result {
                        ok: false,
                        output: format!("ERROR: sandbox I/O failed: {e}"),
                        latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    };
                }
                Err(_) => {
                    let _ = child.kill().await;
                    let _ = child.wait().await;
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
        let stdout_str = String::from_utf8_lossy(&stdout_bytes).trim().to_string();
        let stderr_str = String::from_utf8_lossy(&stderr_bytes).trim().to_string();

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

        if !status.success() {
            let msg = if !stderr_str.is_empty() {
                format!("ERROR: {stderr_str}")
            } else {
                format!("ERROR: sandbox exited with status {status}")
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

    /// Unified dispatcher for any Tier-0 tool (`python_calc`, `calc`, `ctx_grep`, `ctx_lines`, `ctx_info`).
    pub async fn execute(&self, tool_name: &str, args: &Value) -> Tier0Result {
        let t0 = Instant::now();
        match tool_name {
            "python_calc" | "calc" => {
                let code = extract_calc_arg(args);
                self.python_calc(&code).await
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
                    .unwrap_or_else(|| start.saturating_add(79));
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

    /// Synchronous wrapper around `execute` for in-loop blocking decode paths (e.g. Qwen4 Motor B TIR).
    pub fn execute_blocking(&self, tool_name: &str, args: &Value) -> Tier0Result {
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread {
                tokio::task::block_in_place(|| handle.block_on(self.execute(tool_name, args)))
            } else {
                let engine = self.clone();
                let tool = tool_name.to_string();
                let args_owned = args.clone();
                std::thread::spawn(move || {
                    match tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                    {
                        Ok(rt) => rt.block_on(engine.execute(&tool, &args_owned)),
                        Err(e) => Tier0Result {
                            ok: false,
                            output: format!("ERROR: failed to init Tier-0 runtime: {e}"),
                            latency_ms: 0.0,
                        },
                    }
                })
                .join()
                .unwrap_or_else(|_| Tier0Result {
                    ok: false,
                    output: "ERROR: Tier-0 blocking thread panicked".to_string(),
                    latency_ms: 0.0,
                })
            }
        } else {
            match tokio::runtime::Builder::new_current_thread().enable_all().build() {
                Ok(rt) => rt.block_on(self.execute(tool_name, args)),
                Err(e) => Tier0Result {
                    ok: false,
                    output: format!("ERROR: failed to init Tier-0 runtime: {e}"),
                    latency_ms: 0.0,
                },
            }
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
// Isolated Python-3 Tier-0 sandbox runner script
// ---------------------------------------------------------------------------

const PYTHON_CALC_SANDBOX_SCRIPT: &str = include_str!("tier0_sandbox.py");
