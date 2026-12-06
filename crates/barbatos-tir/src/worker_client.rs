//! Async Unix-domain-socket JSON-RPC client for the isolated `0600` Tier-1 TIR worker daemon.
//!
//! Speaks the exact newline-delimited JSON-RPC protocol of `tir_worker.py`:
//! - Request line:  `{"method": "...", "params": {...}}\n`
//! - Response line: `{"ok": true, "output": "...", "ms": 1.23}\n` or `{"ok": false, "error": "...", "ms": 0.45}\n`

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;
use tokio::sync::Mutex;

use crate::security::redact_secrets;

/// Default RPC call timeout (2.5 seconds).
pub const DEFAULT_WORKER_TIMEOUT: Duration = Duration::from_millis(2500);

/// Default maximum response output bytes returned to the model after redaction.
pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 32_768;

/// Hard upper bound on a single JSON-RPC line read from the Unix socket.
pub const DEFAULT_MAX_RPC_LINE_BYTES: usize = 262_144;

/// Configuration for `TirWorkerClient`.
#[derive(Debug, Clone)]
pub struct TirWorkerConfig {
    pub socket_path: PathBuf,
    pub timeout: Duration,
    pub max_output_bytes: usize,
    pub max_rpc_line_bytes: usize,
    pub redact_output: bool,
    /// When true on Unix, refuse to connect if socket permissions are wider than `0600`.
    /// When false (default), wider permissions emit a warning log while `SO_PEERCRED` UID
    /// verification is still strictly enforced.
    pub require_strict_socket_permissions: bool,
}

impl TirWorkerConfig {
    pub fn new(socket_path: impl Into<PathBuf>) -> Self {
        Self {
            socket_path: socket_path.into(),
            timeout: DEFAULT_WORKER_TIMEOUT,
            max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
            max_rpc_line_bytes: DEFAULT_MAX_RPC_LINE_BYTES,
            redact_output: true,
            require_strict_socket_permissions: false,
        }
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    pub fn with_max_output_bytes(mut self, max_output_bytes: usize) -> Self {
        self.max_output_bytes = max_output_bytes;
        self
    }

    pub fn with_redact_output(mut self, redact_output: bool) -> Self {
        self.redact_output = redact_output;
        self
    }

    pub fn with_strict_socket_permissions(mut self, require: bool) -> Self {
        self.require_strict_socket_permissions = require;
        self
    }
}

/// Structured response from a `TirWorkerClient` RPC call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkerResponse {
    pub ok: bool,
    pub output: String,
    pub latency_ms: f64,
    pub error: Option<String>,
}

#[derive(Deserialize)]
struct WireResponse {
    #[serde(default)]
    ok: bool,
    #[serde(default)]
    output: Option<String>,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    ms: Option<f64>,
}

#[derive(Default)]
struct ConnState {
    reader: Option<BufReader<UnixStream>>,
    generation: u64,
}

/// Async Unix-domain-socket client for talking to the `0600` Tier-1 `tir_worker` daemon.
///
/// Features:
/// - Persistent connection with automatic single-attempt reconnect on broken pipe / EOF for
///   idempotent methods (never auto-retrying mutating `sandbox_*` RPCs or oversized responses).
/// - Connection generation tracking so a mutex-wait timeout never drops another caller's healthy stream.
/// - Unix socket permission verification and `SO_PEERCRED` same-UID enforcement on connect.
/// - Per-call timeout enforcement (`tokio::time::timeout`).
/// - Bounded response line reading & UTF-8-safe output byte capping.
/// - Defense-in-depth secret redaction via `redact_secrets`.
pub struct TirWorkerClient {
    config: TirWorkerConfig,
    conn: Mutex<ConnState>,
}

impl std::fmt::Debug for TirWorkerClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TirWorkerClient")
            .field("socket_path", &self.config.socket_path)
            .field("timeout", &self.config.timeout)
            .field("max_output_bytes", &self.config.max_output_bytes)
            .finish()
    }
}

impl TirWorkerClient {
    pub fn new(config: TirWorkerConfig) -> Self {
        Self {
            config,
            conn: Mutex::new(ConnState::default()),
        }
    }

    pub fn from_socket(socket_path: impl Into<PathBuf>) -> Self {
        Self::new(TirWorkerConfig::new(socket_path))
    }

    pub fn socket_path(&self) -> &Path {
        &self.config.socket_path
    }

    pub fn config(&self) -> &TirWorkerConfig {
        &self.config
    }

    /// Verify that the worker Unix socket exists and has strict `0600` permissions on Unix.
    /// Returns `Ok(true)` if strictly `0600`, `Ok(false)` (with a warning log) if permissions are wider.
    pub fn check_socket_permissions(&self) -> Result<bool> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let meta = std::fs::metadata(&self.config.socket_path).with_context(|| {
                format!(
                    "TIR worker socket not found: {}",
                    self.config.socket_path.display()
                )
            })?;
            let mode = meta.permissions().mode() & 0o777;
            if mode & 0o077 != 0 {
                tracing::warn!(
                    socket = %self.config.socket_path.display(),
                    mode = format_args!("{mode:04o}"),
                    "TIR worker socket permissions are wider than 0600"
                );
                return Ok(false);
            }
            Ok(true)
        }
        #[cfg(not(unix))]
        {
            Ok(self.config.socket_path.exists())
        }
    }

    /// Health-check the worker via `{"method": "ping", "params": {}}`, returning round-trip latency in ms.
    pub async fn ping(&self) -> Result<f64> {
        let resp = self.call("ping", json!({})).await?;
        if !resp.ok {
            bail!(
                "TIR worker ping failed: {}",
                resp.error.unwrap_or_else(|| resp.output.clone())
            );
        }
        if resp.output.trim() != "pong" {
            bail!("unexpected TIR worker ping response: {:?}", resp.output);
        }
        Ok(resp.latency_ms)
    }

    /// Drop any cached Unix socket connection.
    pub async fn disconnect(&self) {
        let mut guard = self.conn.lock().await;
        guard.reader = None;
    }

    async fn disconnect_if_generation(&self, generation: u64) {
        let mut guard = self.conn.lock().await;
        if guard.generation == generation {
            guard.reader = None;
        }
    }

    async fn connect(&self) -> Result<UnixStream> {
        #[cfg(unix)]
        {
            match self.check_socket_permissions() {
                Ok(true) => {}
                Ok(false) => {
                    if self.config.require_strict_socket_permissions {
                        bail!(
                            "TIR worker socket {} has permissions wider than 0600",
                            self.config.socket_path.display()
                        );
                    }
                }
                Err(e) => return Err(e),
            }
        }

        let stream = UnixStream::connect(&self.config.socket_path)
            .await
            .map_err(|e| {
                anyhow!(
                    "failed to connect to TIR worker socket {}: {e}",
                    self.config.socket_path.display()
                )
            })?;

        #[cfg(unix)]
        {
            let cred = stream.peer_cred().with_context(|| {
                format!(
                    "failed to query SO_PEERCRED for TIR worker socket {}",
                    self.config.socket_path.display()
                )
            })?;
            let expected_uid = current_euid();
            if cred.uid() != expected_uid {
                bail!(
                    "TIR worker peer UID {} does not match current EUID {} on {}",
                    cred.uid(),
                    expected_uid,
                    self.config.socket_path.display()
                );
            }
        }

        Ok(stream)
    }

    /// Execute an RPC call using the configured default timeout.
    pub async fn call(&self, method: &str, params: Value) -> Result<WorkerResponse> {
        self.call_with_timeout(method, params, self.config.timeout)
            .await
    }

    /// Execute an RPC call with an explicit timeout override.
    pub async fn call_with_timeout(
        &self,
        method: &str,
        params: Value,
        timeout: Duration,
    ) -> Result<WorkerResponse> {
        let t0 = Instant::now();
        let params_obj = if params.is_object() {
            params
        } else {
            json!({})
        };
        let mut payload = serde_json::to_vec(&json!({
            "method": method,
            "params": params_obj,
        }))
        .context("failed to serialize TIR worker RPC request")?;
        payload.push(b'\n');

        let allow_retry = !is_mutating_worker_method(method);
        let active_gen = AtomicU64::new(0);
        let fut = self.exchange_with_reconnect(&payload, allow_retry, &active_gen);
        let raw_line = match tokio::time::timeout(timeout, fut).await {
            Ok(res) => res?,
            Err(_) => {
                // Only drop the cached stream if THIS call actually touched that generation,
                // preventing a waiter that timed out on the mutex from breaking another caller's live stream.
                let touched_gen = active_gen.load(Ordering::SeqCst);
                if touched_gen != 0 {
                    self.disconnect_if_generation(touched_gen).await;
                }
                return Err(anyhow!(
                    "TIR worker call '{method}' timed out after {:.2}s",
                    timeout.as_secs_f64()
                ));
            }
        };

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let wire: WireResponse = serde_json::from_str(&raw_line).with_context(|| {
            format!(
                "invalid JSON response from TIR worker: {:?}",
                truncate_utf8(&raw_line, 200)
            )
        })?;

        let latency_ms = wire.ms.unwrap_or(elapsed_ms);
        if wire.ok {
            let processed = self.postprocess_output(&wire.output.unwrap_or_default());
            Ok(WorkerResponse {
                ok: true,
                output: processed,
                latency_ms,
                error: None,
            })
        } else {
            let err_raw = wire
                .error
                .unwrap_or_else(|| "unknown worker error".to_string());
            let err_clean = self.postprocess_output(&err_raw);
            Ok(WorkerResponse {
                ok: false,
                output: format!("ERROR: {err_clean}"),
                latency_ms,
                error: Some(err_clean),
            })
        }
    }

    async fn exchange_with_reconnect(
        &self,
        payload: &[u8],
        allow_retry: bool,
        active_gen: &AtomicU64,
    ) -> Result<String> {
        let mut guard = self.conn.lock().await;
        let max_attempts = if allow_retry { 2 } else { 1 };
        let mut last_err: Option<anyhow::Error> = None;

        for attempt in 0..max_attempts {
            if guard.reader.is_none() {
                let stream = self.connect().await?;
                let next_gen = guard.generation.wrapping_add(1).max(1);
                guard.generation = next_gen;
                guard.reader = Some(BufReader::new(stream));
            }

            let cur_gen = guard.generation;
            active_gen.store(cur_gen, Ordering::SeqCst);
            let reader = guard.reader.as_mut().expect("connection initialized");
            match send_and_read_line(reader, payload, self.config.max_rpc_line_bytes).await {
                Ok(line) => return Ok(line),
                Err(WireIoError::OversizedLine(limit)) => {
                    guard.reader = None;
                    return Err(anyhow!(
                        "TIR worker response exceeded max line limit ({limit} bytes)"
                    ));
                }
                Err(WireIoError::Io(e)) => {
                    tracing::debug!(
                        attempt,
                        error = %e,
                        socket = %self.config.socket_path.display(),
                        "TIR worker socket I/O error; resetting connection"
                    );
                    guard.reader = None;
                    last_err = Some(e);
                }
            }
        }

        Err(last_err.unwrap_or_else(|| anyhow!("TIR worker RPC exchange failed")))
    }

    fn postprocess_output(&self, raw: &str) -> String {
        let redacted = if self.config.redact_output {
            redact_secrets(raw)
        } else {
            raw.to_string()
        };
        if redacted.len() <= self.config.max_output_bytes {
            return redacted;
        }
        let clipped = truncate_utf8(&redacted, self.config.max_output_bytes);
        format!("{clipped}\n... [truncated at {} bytes]", self.config.max_output_bytes)
    }
}

fn is_mutating_worker_method(method: &str) -> bool {
    matches!(method, "sandbox_patch" | "sandbox_shell" | "sandbox_test")
}

#[cfg(unix)]
fn current_euid() -> u32 {
    extern "C" {
        fn geteuid() -> u32;
    }
    // SAFETY: POSIX `geteuid()` has no preconditions and never fails.
    unsafe { geteuid() }
}

enum WireIoError {
    OversizedLine(usize),
    Io(anyhow::Error),
}

async fn send_and_read_line(
    reader: &mut BufReader<UnixStream>,
    payload: &[u8],
    max_line_bytes: usize,
) -> std::result::Result<String, WireIoError> {
    reader
        .get_mut()
        .write_all(payload)
        .await
        .context("failed to write RPC request to TIR worker")
        .map_err(WireIoError::Io)?;
    reader
        .get_mut()
        .flush()
        .await
        .context("failed to flush RPC request to TIR worker")
        .map_err(WireIoError::Io)?;

    let mut buf = Vec::with_capacity(1024);
    loop {
        let available = reader
            .fill_buf()
            .await
            .context("failed to read RPC response from TIR worker")
            .map_err(WireIoError::Io)?;
        if available.is_empty() {
            if buf.is_empty() {
                return Err(WireIoError::Io(anyhow!(
                    "TIR worker closed connection before responding"
                )));
            }
            break;
        }
        if let Some(pos) = available.iter().position(|&b| b == b'\n') {
            let take = pos + 1;
            if buf.len() + take > max_line_bytes {
                return Err(WireIoError::OversizedLine(max_line_bytes));
            }
            buf.extend_from_slice(&available[..pos]);
            reader.consume(take);
            break;
        } else {
            let avail_len = available.len();
            if buf.len() + avail_len > max_line_bytes {
                return Err(WireIoError::OversizedLine(max_line_bytes));
            }
            buf.extend_from_slice(available);
            reader.consume(avail_len);
        }
    }

    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn truncate_utf8(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}
