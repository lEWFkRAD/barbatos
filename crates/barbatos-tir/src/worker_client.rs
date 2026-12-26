//! Async Unix-domain-socket JSON-RPC client for the isolated `0600` Tier-1 TIR worker daemon.
//!
//! Speaks the exact newline-delimited JSON-RPC protocol of `tir_worker.py`:
//! - Request line:  `{"method": "...", "params": {...}}\n`
//! - Response line: `{"ok": true, "output": "...", "ms": 1.23}\n` or `{"ok": false, "error": "...", "ms": 0.45}\n`

use std::net::SocketAddr;
#[cfg(not(unix))]
use std::net::{IpAddr, Ipv4Addr};
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::task::{Context as TaskContext, Poll};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWrite, AsyncWriteExt, BufReader, ReadBuf};
use tokio::net::TcpStream;
#[cfg(unix)]
use tokio::net::UnixStream;
use tokio::sync::{Mutex, Semaphore};

use crate::fsm::VIEW_IMAGE_TOOL_NAME;
use crate::security::redact_secrets;

/// Default RPC call timeout (2.5 seconds).
pub const DEFAULT_WORKER_TIMEOUT: Duration = Duration::from_millis(2500);

/// Default worker-side subprocess budgets for the sandbox execution methods
/// (mirroring `tir_shadow.py`: `sandbox_test` default 6s / cap 10s;
/// `sandbox_shell` default 8s / cap 15s).
pub const SANDBOX_TEST_DEFAULT_TIMEOUT_S: f64 = 6.0;
pub const SANDBOX_SHELL_DEFAULT_TIMEOUT_S: f64 = 8.0;
/// Upper bound on any client-side method-aware timeout.
pub const MAX_METHOD_AWARE_TIMEOUT: Duration = Duration::from_secs(20);
/// Grace period added on top of the requested sandbox subprocess timeout.
pub const SANDBOX_TIMEOUT_GRACE: Duration = Duration::from_secs(3);

/// Compute the effective RPC timeout for a worker method. Mutating sandbox execution methods
/// (`sandbox_test`, `sandbox_shell`) are allowed to run for `requested_timeout_s + 3s`
/// (capped at 20s) so the client does not abandon an execution the worker is still running.
pub fn method_aware_timeout(method: &str, params: &Value, base: Duration) -> Duration {
    match method {
        "sandbox_test" | "sandbox_shell" => {
            let default_s = if method == "sandbox_test" {
                SANDBOX_TEST_DEFAULT_TIMEOUT_S
            } else {
                SANDBOX_SHELL_DEFAULT_TIMEOUT_S
            };
            let requested_s = params
                .get("timeout_s")
                .and_then(|v| {
                    v.as_f64()
                        .or_else(|| v.as_str().and_then(|s| s.trim().parse().ok()))
                })
                .filter(|v| *v > 0.0)
                .unwrap_or(default_s);
            let requested = Duration::from_secs_f64(requested_s.min(30.0));
            let with_grace = requested.saturating_add(SANDBOX_TIMEOUT_GRACE);
            base.max(with_grace).min(MAX_METHOD_AWARE_TIMEOUT)
        }
        _ => base,
    }
}

/// Default maximum pooled concurrent Unix-socket connections to `tir_worker.py`.
pub const DEFAULT_WORKER_POOL_SIZE: usize = 8;

/// Default maximum idle lifetime for a pooled Unix socket before proactively re-dialing.
/// Kept safely below `tir_worker.py`'s 5.0s per-connection socket timeout (`conn.settimeout(5.0)`).
pub const DEFAULT_WORKER_IDLE_TTL: Duration = Duration::from_secs(3);

/// Default maximum response output bytes returned to the model after redaction.
pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 32_768;

/// Hard upper bound on a single JSON-RPC line read from the Unix socket.
pub const DEFAULT_MAX_RPC_LINE_BYTES: usize = 262_144;

/// Response line limit for `view_image` only: 20 MiB of image bytes as base64, plus framing.
pub const VIEW_IMAGE_MAX_RPC_LINE_BYTES: usize = 28 * 1024 * 1024;

/// Transport endpoint for connecting to the Tier-1 TIR worker daemon.
///
/// - On Unix (`#[cfg(unix)]`): defaults to a `0600` Unix domain socket with `SO_PEERCRED` UID check.
/// - Cross-platform / Windows: supports strict loopback TCP (`127.0.0.1:<port>` / `[::1]:<port>`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorkerTransport {
    #[cfg(unix)]
    UnixSocket(PathBuf),
    LoopbackTcp(SocketAddr),
}

impl WorkerTransport {
    /// Build a transport from a socket path or `"127.0.0.1:<port>"` address string.
    pub fn from_path_or_addr(path: PathBuf) -> Self {
        if let Some(s) = path.to_str() {
            if let Ok(addr) = s.trim().parse::<SocketAddr>() {
                return WorkerTransport::LoopbackTcp(addr);
            }
        }
        #[cfg(unix)]
        {
            WorkerTransport::UnixSocket(path)
        }
        #[cfg(not(unix))]
        {
            // On Windows, a path file may contain a `127.0.0.1:<port>` descriptor written by the worker;
            // default to loopback port 0 (resolved lazily or overridden via `from_loopback_tcp`).
            let addr = std::fs::read_to_string(&path)
                .ok()
                .and_then(|txt| txt.trim().parse::<SocketAddr>().ok())
                .unwrap_or_else(|| SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0));
            WorkerTransport::LoopbackTcp(addr)
        }
    }
}

enum WorkerStream {
    #[cfg(unix)]
    Unix(UnixStream),
    Tcp(TcpStream),
}

impl AsyncRead for WorkerStream {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<std::io::Result<()>> {
        match self.get_mut() {
            #[cfg(unix)]
            WorkerStream::Unix(s) => Pin::new(s).poll_read(cx, buf),
            WorkerStream::Tcp(s) => Pin::new(s).poll_read(cx, buf),
        }
    }
}

impl AsyncWrite for WorkerStream {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
        buf: &[u8],
    ) -> Poll<std::io::Result<usize>> {
        match self.get_mut() {
            #[cfg(unix)]
            WorkerStream::Unix(s) => Pin::new(s).poll_write(cx, buf),
            WorkerStream::Tcp(s) => Pin::new(s).poll_write(cx, buf),
        }
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<std::io::Result<()>> {
        match self.get_mut() {
            #[cfg(unix)]
            WorkerStream::Unix(s) => Pin::new(s).poll_flush(cx),
            WorkerStream::Tcp(s) => Pin::new(s).poll_flush(cx),
        }
    }

    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<std::io::Result<()>> {
        match self.get_mut() {
            #[cfg(unix)]
            WorkerStream::Unix(s) => Pin::new(s).poll_shutdown(cx),
            WorkerStream::Tcp(s) => Pin::new(s).poll_shutdown(cx),
        }
    }
}

/// Configuration for `TirWorkerClient`.
#[derive(Debug, Clone)]
pub struct TirWorkerConfig {
    pub socket_path: PathBuf,
    pub transport: WorkerTransport,
    pub timeout: Duration,
    pub max_output_bytes: usize,
    pub max_rpc_line_bytes: usize,
    pub redact_output: bool,
    /// When true on Unix, refuse to connect if socket permissions are wider than `0600`.
    /// When false (default), wider permissions emit a warning log while `SO_PEERCRED` UID
    /// verification is still strictly enforced.
    pub require_strict_socket_permissions: bool,
    /// Maximum concurrent connections in the worker pool (for parallel TIR batches).
    pub max_pool_size: usize,
    /// Maximum idle time a pooled socket is reused before proactively dialing a fresh connection.
    pub idle_ttl: Duration,
}

impl TirWorkerConfig {
    pub fn new(socket_path: impl Into<PathBuf>) -> Self {
        let path = socket_path.into();
        let transport = WorkerTransport::from_path_or_addr(path.clone());
        Self {
            socket_path: path,
            transport,
            timeout: DEFAULT_WORKER_TIMEOUT,
            max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
            max_rpc_line_bytes: DEFAULT_MAX_RPC_LINE_BYTES,
            redact_output: true,
            require_strict_socket_permissions: false,
            max_pool_size: DEFAULT_WORKER_POOL_SIZE,
            idle_ttl: DEFAULT_WORKER_IDLE_TTL,
        }
    }

    pub fn from_loopback_tcp(addr: SocketAddr) -> Self {
        Self {
            socket_path: PathBuf::from(addr.to_string()),
            transport: WorkerTransport::LoopbackTcp(addr),
            timeout: DEFAULT_WORKER_TIMEOUT,
            max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
            max_rpc_line_bytes: DEFAULT_MAX_RPC_LINE_BYTES,
            redact_output: true,
            require_strict_socket_permissions: false,
            max_pool_size: DEFAULT_WORKER_POOL_SIZE,
            idle_ttl: DEFAULT_WORKER_IDLE_TTL,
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

    pub fn with_max_pool_size(mut self, max_pool_size: usize) -> Self {
        self.max_pool_size = max_pool_size.max(1);
        self
    }

    pub fn with_idle_ttl(mut self, idle_ttl: Duration) -> Self {
        self.idle_ttl = idle_ttl;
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
    /// Base64 image payload (`view_image` only); bypasses text redaction and clipping.
    pub image_b64: Option<String>,
}

#[derive(Deserialize)]
struct WireResponse {
    #[serde(default)]
    image_b64: Option<String>,
    #[serde(default)]
    ok: bool,
    #[serde(default)]
    output: Option<String>,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    ms: Option<f64>,
}

struct PooledConn {
    reader: BufReader<WorkerStream>,
    generation: u64,
    last_used: Instant,
}

/// Async pooled Unix-domain-socket client for talking to the `0600` Tier-1 `tir_worker` daemon.
///
/// Features:
/// - Bounded connection pool (`max_pool_size`, default 8) so parallel TIR read batches execute
///   truly concurrently against `tir_worker.py`'s multi-threaded `TirUnixServer`.
/// - Automatic single-attempt reconnect on broken pipe / EOF for idempotent methods (never
///   auto-retrying mutating `sandbox_*` RPCs or oversized responses).
/// - Per-call isolation: a timed-out or failed call drops only its own connection without
///   affecting healthy sibling connections in flight.
/// - Unix socket permission verification and `SO_PEERCRED` same-UID enforcement on connect.
/// - Per-call timeout enforcement (`tokio::time::timeout`).
/// - Bounded response line reading & UTF-8-safe output byte capping.
/// - Defense-in-depth secret redaction via `redact_secrets`.
pub struct TirWorkerClient {
    config: TirWorkerConfig,
    pool_sem: Arc<Semaphore>,
    idle: Mutex<Vec<PooledConn>>,
    next_gen: AtomicU64,
}

impl std::fmt::Debug for TirWorkerClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TirWorkerClient")
            .field("socket_path", &self.config.socket_path)
            .field("timeout", &self.config.timeout)
            .field("max_output_bytes", &self.config.max_output_bytes)
            .field("max_pool_size", &self.config.max_pool_size)
            .finish()
    }
}

impl TirWorkerClient {
    pub fn new(config: TirWorkerConfig) -> Self {
        let cap = config.max_pool_size.max(1);
        Self {
            config,
            pool_sem: Arc::new(Semaphore::new(cap)),
            idle: Mutex::new(Vec::with_capacity(cap)),
            next_gen: AtomicU64::new(1),
        }
    }

    pub fn from_socket(socket_path: impl Into<PathBuf>) -> Self {
        Self::new(TirWorkerConfig::new(socket_path))
    }

    pub fn from_loopback_tcp(addr: SocketAddr) -> Self {
        Self::new(TirWorkerConfig::from_loopback_tcp(addr))
    }

    pub fn transport(&self) -> &WorkerTransport {
        &self.config.transport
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

    /// Drop all cached idle Unix socket connections.
    pub async fn disconnect(&self) {
        let mut guard = self.idle.lock().await;
        guard.clear();
    }

    async fn connect(&self) -> Result<WorkerStream> {
        match &self.config.transport {
            #[cfg(unix)]
            WorkerTransport::UnixSocket(path) => {
                match self.check_socket_permissions() {
                    Ok(true) => {}
                    Ok(false) => {
                        if self.config.require_strict_socket_permissions {
                            bail!(
                                "TIR worker socket {} has permissions wider than 0600",
                                path.display()
                            );
                        }
                    }
                    Err(e) => return Err(e),
                }
                let stream = UnixStream::connect(path).await.map_err(|e| {
                    anyhow!(
                        "failed to connect to TIR worker socket {}: {e}",
                        path.display()
                    )
                })?;
                let cred = stream.peer_cred().with_context(|| {
                    format!(
                        "failed to query SO_PEERCRED for TIR worker socket {}",
                        path.display()
                    )
                })?;
                let expected_uid = current_euid();
                if cred.uid() != expected_uid {
                    bail!(
                        "TIR worker peer UID {} does not match current EUID {} on {}",
                        cred.uid(),
                        expected_uid,
                        path.display()
                    );
                }
                Ok(WorkerStream::Unix(stream))
            }
            WorkerTransport::LoopbackTcp(addr) => {
                if !addr.ip().is_loopback() {
                    bail!(
                        "refusing non-loopback TIR worker TCP endpoint {addr} (strict loopback required)"
                    );
                }
                let stream = TcpStream::connect(addr).await.map_err(|e| {
                    anyhow!("failed to connect to TIR worker loopback TCP {addr}: {e}")
                })?;
                let _ = stream.set_nodelay(true);
                Ok(WorkerStream::Tcp(stream))
            }
        }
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
        let timeout = method_aware_timeout(method, &params_obj, timeout);
        let mut payload = serde_json::to_vec(&json!({
            "method": method,
            "params": params_obj,
        }))
        .context("failed to serialize TIR worker RPC request")?;
        payload.push(b'\n');

        let allow_retry = !is_mutating_worker_method(method);
        let max_line_bytes = if method == VIEW_IMAGE_TOOL_NAME {
            self.config
                .max_rpc_line_bytes
                .max(VIEW_IMAGE_MAX_RPC_LINE_BYTES)
        } else {
            self.config.max_rpc_line_bytes
        };
        let fut = self.exchange_with_reconnect(&payload, allow_retry, max_line_bytes);
        let raw_line = match tokio::time::timeout(timeout, fut).await {
            Ok(res) => res?,
            Err(_) => {
                // Dropping `fut` drops only this call's checked-out stream and releases its
                // semaphore permit cleanly without disturbing any healthy sibling streams.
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
                image_b64: wire.image_b64.filter(|_| method == VIEW_IMAGE_TOOL_NAME),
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
                image_b64: None,
            })
        }
    }

    async fn exchange_with_reconnect(
        &self,
        payload: &[u8],
        allow_retry: bool,
        max_line_bytes: usize,
    ) -> Result<String> {
        let _permit = self
            .pool_sem
            .acquire()
            .await
            .map_err(|_| anyhow!("TIR worker connection pool closed"))?;
        let max_attempts = if allow_retry { 2 } else { 1 };
        let mut last_err: Option<anyhow::Error> = None;

        for attempt in 0..max_attempts {
            // Only reuse a warm pooled socket on the initial attempt and only if it is younger
            // than `idle_ttl` (preventing broken-pipe errors against `tir_worker.py`'s 5s timeout).
            // Retries (`attempt > 0`) ALWAYS dial a fresh socket rather than popping another
            // potentially dead socket from `idle`.
            let (mut active, was_reused) = if attempt == 0 && !self.config.idle_ttl.is_zero() {
                let reused = {
                    let mut idle = self.idle.lock().await;
                    let ttl = self.config.idle_ttl;
                    idle.retain(|c| c.last_used.elapsed() < ttl);
                    idle.pop()
                };
                if let Some(conn) = reused {
                    (conn, true)
                } else {
                    let stream = self.connect().await?;
                    let gen = self.next_gen.fetch_add(1, Ordering::Relaxed);
                    (
                        PooledConn {
                            reader: BufReader::new(stream),
                            generation: gen,
                            last_used: Instant::now(),
                        },
                        false,
                    )
                }
            } else {
                let stream = self.connect().await?;
                let gen = self.next_gen.fetch_add(1, Ordering::Relaxed);
                (
                    PooledConn {
                        reader: BufReader::new(stream),
                        generation: gen,
                        last_used: Instant::now(),
                    },
                    false,
                )
            };

            let active_gen = active.generation;
            match send_and_read_line(&mut active.reader, payload, max_line_bytes).await {
                Ok(line) => {
                    active.last_used = Instant::now();
                    let mut idle = self.idle.lock().await;
                    if idle.len() < self.config.max_pool_size.max(1) {
                        idle.push(active);
                    }
                    return Ok(line);
                }
                Err(WireIoError::OversizedLine(limit)) => {
                    return Err(anyhow!(
                        "TIR worker response exceeded max line limit ({limit} bytes)"
                    ));
                }
                Err(WireIoError::Io(e)) => {
                    if was_reused {
                        // A reused pooled socket died; purge any equal-or-older idle sockets so
                        // concurrent siblings don't hit the same closed batch.
                        let mut idle = self.idle.lock().await;
                        idle.retain(|c| c.generation > active_gen);
                    }
                    tracing::debug!(
                        attempt,
                        was_reused,
                        error = %e,
                        socket = %self.config.socket_path.display(),
                        "TIR worker socket I/O error; resetting connection"
                    );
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
        format!(
            "{clipped}\n... [truncated at {} bytes]",
            self.config.max_output_bytes
        )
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
    reader: &mut BufReader<WorkerStream>,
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

#[cfg(test)]
mod pool_tests {
    use super::*;
    use tokio::net::TcpListener;
    #[cfg(unix)]
    use tokio::net::UnixListener;

    #[test]
    fn method_aware_timeout_extends_sandbox_calls_only() {
        let base = Duration::from_millis(2500);
        assert_eq!(method_aware_timeout("fs_inspect", &json!({}), base), base);
        // No timeout_s given: sandbox_test uses 6s + 3s grace = 9s.
        assert_eq!(
            method_aware_timeout("sandbox_test", &json!({}), base),
            Duration::from_secs(9)
        );
        // No timeout_s given: sandbox_shell uses 8s + 3s grace = 11s.
        assert_eq!(
            method_aware_timeout("sandbox_shell", &json!({}), base),
            Duration::from_secs(11)
        );
        // Explicit timeout_s is honored plus grace.
        assert_eq!(
            method_aware_timeout("sandbox_test", &json!({"timeout_s": 10}), base),
            Duration::from_secs(13)
        );
        // Capped at 20s.
        assert_eq!(
            method_aware_timeout("sandbox_shell", &json!({"timeout_s": 60}), base),
            MAX_METHOD_AWARE_TIMEOUT
        );
    }

    #[tokio::test]
    async fn loopback_tcp_transport_roundtrip_and_rejects_non_loopback() {
        // Non-loopback TCP endpoint must be rejected unconditionally
        let bad_addr: SocketAddr = "10.0.0.1:9999".parse().unwrap();
        let bad_client = TirWorkerClient::from_loopback_tcp(bad_addr);
        let err = bad_client.ping().await.unwrap_err();
        assert!(
            err.to_string().contains("non-loopback"),
            "unexpected error: {err}"
        );

        // Strict loopback TCP round-trip (Windows/cross-platform transport path)
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            if let Ok((stream, _)) = listener.accept().await {
                let mut reader = BufReader::new(stream);
                let mut line = String::new();
                if reader.read_line(&mut line).await.unwrap_or(0) > 0 {
                    let resp = r#"{"ok":true,"output":"pong","ms":0.2}"#.to_string() + "\n";
                    let _ = reader.get_mut().write_all(resp.as_bytes()).await;
                    let _ = reader.get_mut().flush().await;
                }
            }
        });
        let client = TirWorkerClient::from_loopback_tcp(addr);
        assert_eq!(client.transport(), &WorkerTransport::LoopbackTcp(addr));
        let ms = client.ping().await.expect("loopback TCP ping must succeed");
        assert!(ms >= 0.0);
        srv.abort();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn stale_pooled_sockets_retry_with_fresh_dial_and_respect_idle_ttl() {
        let sock = std::env::temp_dir().join(format!(
            "barbatos-tir-pool-stale-{}.sock",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&sock);
        let listener = UnixListener::bind(&sock).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&sock, std::fs::Permissions::from_mode(0o600)).unwrap();
        }

        // Mock server that closes every connection immediately after answering ONE request
        // (simulating `tir_worker.py`'s idle socket timeout leaving dead sockets in the pool).
        let srv = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    let mut reader = BufReader::new(stream);
                    let mut line = String::new();
                    if reader.read_line(&mut line).await.unwrap_or(0) > 0 {
                        let resp = r#"{"ok":true,"output":"fresh-ok","ms":0.1}"#.to_string() + "\n";
                        let _ = reader.get_mut().write_all(resp.as_bytes()).await;
                        let _ = reader.get_mut().flush().await;
                    }
                    // Drop stream immediately so the client's pooled socket becomes dead!
                });
            }
        });

        let client = Arc::new(TirWorkerClient::new(
            TirWorkerConfig::new(&sock)
                .with_max_pool_size(4)
                .with_idle_ttl(Duration::from_millis(60)),
        ));

        // Wave 1: fill pool with 4 sockets that the mock server immediately closes after 1 reply.
        let mut set1 = tokio::task::JoinSet::new();
        for _ in 0..4 {
            let c = Arc::clone(&client);
            set1.spawn(async move { c.call("fs_inspect", json!({"op": "stat"})).await });
        }
        while let Some(res) = set1.join_next().await {
            let r = res.unwrap().unwrap();
            assert!(r.ok && r.output == "fresh-ok");
        }
        // Small pause so server closes all 4 connections while still within idle_ttl.
        tokio::time::sleep(Duration::from_millis(15)).await;

        // Wave 2 (within idle_ttl): all 4 popped pooled sockets are dead, yet retry MUST dial
        // fresh sockets rather than popping another dead socket from `idle` -> 4/4 succeed!
        let mut set2 = tokio::task::JoinSet::new();
        for _ in 0..4 {
            let c = Arc::clone(&client);
            set2.spawn(async move { c.call("fs_inspect", json!({"op": "stat"})).await });
        }
        while let Some(res) = set2.join_next().await {
            let r = res
                .unwrap()
                .expect("stale pool retry must succeed with fresh dial");
            assert!(r.ok && r.output == "fresh-ok");
        }

        // Wave 3 (past idle_ttl): even a non-retrying mutating method (`sandbox_patch`) must
        // proactively skip expired idle sockets and dial a fresh connection without EPIPE!
        tokio::time::sleep(Duration::from_millis(80)).await;
        let mut_res = client
            .call("sandbox_patch", json!({"patch": ""}))
            .await
            .expect("mutating call past idle_ttl must proactively dial fresh socket");
        assert!(mut_res.ok && mut_res.output == "fresh-ok");

        srv.abort();
        let _ = std::fs::remove_file(&sock);
    }
}
