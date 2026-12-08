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

const PYTHON_CALC_SANDBOX_SCRIPT: &str = r#"
import ast, bisect, calendar, cmath, collections, contextlib, copy, csv, dataclasses, datetime
import decimal, enum, fractions, functools, heapq, io, itertools, json, math
import random, re, resource, sqlite3, statistics, string, sys, typing

def _enforce_rlimit(res, limit):
    soft, hard = resource.getrlimit(res)
    if hard != resource.RLIM_INFINITY:
        limit = min(limit, hard)
    resource.setrlimit(res, (limit, limit))

# Fail closed if CPU or file-size limits cannot be enforced.
_enforce_rlimit(resource.RLIMIT_CPU, 5)
_enforce_rlimit(resource.RLIMIT_FSIZE, 0)
for _res_name, _lim in (
    ("RLIMIT_AS", 512 * 1024 * 1024),
    ("RLIMIT_NOFILE", 32),
    ("RLIMIT_CORE", 0),
):
    _res = getattr(resource, _res_name, None)
    if _res is not None:
        try:
            _enforce_rlimit(_res, _lim)
        except Exception:
            pass

_ALLOWED_STD = {
    "bisect": bisect, "calendar": calendar, "cmath": cmath, "collections": collections,
    "copy": copy, "csv": csv, "dataclasses": dataclasses, "datetime": datetime,
    "decimal": decimal, "enum": enum, "fractions": fractions, "functools": functools,
    "heapq": heapq, "itertools": itertools, "json": json, "math": math,
    "random": random, "re": re, "statistics": statistics,
    "string": string, "typing": typing,
}

_BLOCKED_NAMES = frozenset({
    "open", "eval", "exec", "compile", "getattr", "setattr", "delattr",
    "globals", "locals", "vars", "dir", "breakpoint", "input", "memoryview",
    "type", "object", "super", "help", "__import__", "FileIO", "open_code",
})

class _SafeAstValidator(ast.NodeVisitor):
    def _check_ident(self, name, kind):
        if not isinstance(name, str) or not name.isascii():
            raise ValueError(f"non-ASCII {kind} {name!r} is not allowed in Tier-0 calc sandbox")
        if name.startswith("_"):
            raise ValueError(f"private/dunder {kind} {name!r} is not allowed in Tier-0 calc sandbox")
        if name in _BLOCKED_NAMES:
            raise ValueError(f"{kind} {name!r} is not allowed in Tier-0 calc sandbox")

    def visit_Name(self, node):
        self._check_ident(node.id, "name")
        self.generic_visit(node)

    def visit_Attribute(self, node):
        if not isinstance(node.attr, str) or not node.attr.isascii():
            raise ValueError(f"non-ASCII attribute {node.attr!r} is not allowed in Tier-0 calc sandbox")
        if node.attr.startswith("_") or node.attr in ("format_map", "FileIO", "open_code"):
            raise ValueError(f"attribute {node.attr!r} is not allowed in Tier-0 calc sandbox")
        self.generic_visit(node)

    def visit_Import(self, node):
        for alias in node.names:
            if not alias.name.isascii() or any(p.startswith("_") for p in alias.name.split(".")):
                raise ImportError(f"module {alias.name!r} is not allowed in Tier-0 calc sandbox")
            root = alias.name.split(".")[0]
            if root not in _ALLOWED_STD:
                raise ImportError(f"module {alias.name!r} is not allowed in Tier-0 calc sandbox")
            if alias.asname is not None:
                self._check_ident(alias.asname, "import alias")
        self.generic_visit(node)

    def visit_ImportFrom(self, node):
        if node.level != 0:
            raise ImportError("relative imports are not allowed in Tier-0 calc sandbox")
        mod = node.module or ""
        if not mod or not mod.isascii() or any(p.startswith("_") for p in mod.split(".")):
            raise ImportError(f"module {mod!r} is not allowed in Tier-0 calc sandbox")
        root = mod.split(".")[0]
        if root not in _ALLOWED_STD:
            raise ImportError(f"module {mod!r} is not allowed in Tier-0 calc sandbox")
        for alias in node.names:
            if alias.name == "*":
                raise ImportError("wildcard imports are not allowed in Tier-0 calc sandbox")
            self._check_ident(alias.name, "imported name")
            if alias.asname is not None:
                self._check_ident(alias.asname, "import alias")
        self.generic_visit(node)

    def visit_Global(self, node):
        for n in node.names:
            self._check_ident(n, "global name")
        self.generic_visit(node)

    def visit_Nonlocal(self, node):
        for n in node.names:
            self._check_ident(n, "nonlocal name")
        self.generic_visit(node)

    def visit_FunctionDef(self, node):
        self._check_ident(node.name, "function name")
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node):
        self._check_ident(node.name, "function name")
        self.generic_visit(node)

    def visit_ClassDef(self, node):
        self._check_ident(node.name, "class name")
        self.generic_visit(node)

    def visit_arg(self, node):
        self._check_ident(node.arg, "argument name")
        self.generic_visit(node)

    def visit_keyword(self, node):
        if node.arg is not None:
            self._check_ident(node.arg, "keyword argument")
        self.generic_visit(node)

    def visit_ExceptHandler(self, node):
        if node.name is not None:
            self._check_ident(node.name, "exception variable")
        self.generic_visit(node)

def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0:
        raise ImportError("relative imports are not allowed")
    if not isinstance(name, str) or not name.isascii():
        raise ImportError(f"module {name!r} is not allowed in Tier-0 calc sandbox")
    parts = name.split(".")
    if any(p.startswith("_") for p in parts):
        raise ImportError(f"module {name!r} is not allowed in Tier-0 calc sandbox")
    for item in (fromlist or ()):
        if not isinstance(item, str) or not item.isascii() or item.startswith("_") or item == "*":
            raise ImportError(f"import of {item!r} is not allowed in Tier-0 calc sandbox")
    root = parts[0]
    if root in _ALLOWED_STD:
        return _ALLOWED_STD[root]
    raise ImportError(f"module {name!r} is not allowed in Tier-0 calc sandbox")

def _safe_hasattr(obj, name):
    if not isinstance(name, str) or not name.isascii() or name.startswith("_"):
        return False
    return hasattr(obj, name)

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

_SQLITE_ALLOWED_ACTIONS = frozenset(
    _c for _c in (
        getattr(sqlite3, _name, None) for _name in (
            "SQLITE_SELECT", "SQLITE_INSERT", "SQLITE_UPDATE", "SQLITE_DELETE",
            "SQLITE_READ", "SQLITE_CREATE_TABLE", "SQLITE_CREATE_TEMP_TABLE",
            "SQLITE_DROP_TABLE", "SQLITE_DROP_TEMP_TABLE",
            "SQLITE_CREATE_INDEX", "SQLITE_CREATE_TEMP_INDEX",
            "SQLITE_DROP_INDEX", "SQLITE_DROP_TEMP_INDEX",
            "SQLITE_CREATE_VIEW", "SQLITE_CREATE_TEMP_VIEW",
            "SQLITE_DROP_VIEW", "SQLITE_DROP_TEMP_VIEW",
            "SQLITE_TRANSACTION", "SQLITE_SAVEPOINT", "SQLITE_ANALYZE",
            "SQLITE_RECURSIVE",
        )
    )
    if _c is not None
)

def _sqlite_authorizer(action_code, arg1, arg2, dbname, source):
    if action_code in _SQLITE_ALLOWED_ACTIONS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY

class _MemCursor:
    __slots__ = ("_cur",)
    def __init__(self, cur):
        self._cur = cur
    def execute(self, sql, params=()):
        self._cur.execute(sql, params)
        return self
    def executemany(self, sql, seq):
        self._cur.executemany(sql, seq)
        return self
    def fetchone(self):
        return self._cur.fetchone()
    def fetchmany(self, size=1):
        return self._cur.fetchmany(size)
    def fetchall(self):
        return self._cur.fetchall()
    def close(self):
        return self._cur.close()
    @property
    def description(self):
        return self._cur.description
    @property
    def rowcount(self):
        return self._cur.rowcount
    def __iter__(self):
        return iter(self._cur)

class _MemDB:
    __slots__ = ("_con",)
    def __init__(self, con):
        self._con = con
    def cursor(self):
        return _MemCursor(self._con.cursor())
    def execute(self, sql, params=()):
        return _MemCursor(self._con.execute(sql, params))
    def executemany(self, sql, seq):
        return _MemCursor(self._con.executemany(sql, seq))
    def commit(self):
        return self._con.commit()
    def rollback(self):
        return self._con.rollback()
    def close(self):
        return self._con.close()
    def __enter__(self):
        return self
    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is None:
            self._con.commit()
        else:
            self._con.rollback()
        return False

def _mem_db():
    con = sqlite3.connect(":memory:")
    con.set_authorizer(_sqlite_authorizer)
    return _MemDB(con)

_SAFE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "bin": bin, "bool": bool, "bytes": bytes,
    "callable": callable, "chr": chr, "classmethod": classmethod, "complex": complex,
    "dict": dict, "divmod": divmod, "enumerate": enumerate, "filter": filter, "float": float,
    "format": format, "frozenset": frozenset, "hasattr": _safe_hasattr, "hash": hash, "hex": hex,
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
    "StringIO": io.StringIO,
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
    _SafeAstValidator().visit(tree)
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

if len(out) > 32768:
    out = out[:32768] + "\n... [truncated]"
sys.stdout.write(json.dumps({"out": out}) + "\n")
sys.stdout.flush()
"#;
