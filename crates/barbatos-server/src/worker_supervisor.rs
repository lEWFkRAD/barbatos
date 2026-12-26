//! Managed lifecycle supervisor for the out-of-process Tier-1 `tir_worker.py` daemon.
//!
//! When `--auto-spawn-tir-worker` is enabled and no live worker is already listening at
//! `--tir-worker-socket`, spawns:
//!   `python3 <script> --socket <path>`
//! with a sanitized environment (`env_clear()` + allowlist + `PYTHONPATH`), sets `umask(0o077)`
//! in `pre_exec` so the Unix socket is created atomically with `0600` permissions, waits up to
//! 3s for socket readiness, supervises the child asynchronously with bounded exponential backoff
//! (1s -> 30s), and cleanly terminates the child process on `Drop` / graceful shutdown.
//!
//! A worker that is slow, or that stops, does not hold up the engine: chats work without its tools,
//! and the supervisor goes on waiting for it, or starts it again.

use std::fs::{self, DirBuilder};
use std::path::{Path, PathBuf};
#[cfg(test)]
use std::process::Command;
use std::process::{Child, Stdio};
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{anyhow, Context, Result};
use tokio::process::{Child as TokioChild, Command as TokioCommand};
use tokio::sync::watch;
use tokio::task::JoinHandle;

#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};
#[cfg(unix)]
use std::os::unix::net::UnixStream;
#[cfg(all(unix, test))]
use std::os::unix::process::CommandExt;

/// How long the start of the engine waits for the worker.
pub const WORKER_READY_TIMEOUT: Duration = Duration::from_secs(3);
/// How long a worker may take in the background before it is stopped and started again.
pub const WORKER_START_LIMIT: Duration = Duration::from_secs(60);
const WORKER_POLL_INTERVAL: Duration = Duration::from_millis(25);
const WORKER_STOP_GRACE: Duration = Duration::from_millis(1500);
const RESTART_BACKOFF_MIN: Duration = Duration::from_secs(1);
const RESTART_BACKOFF_MAX: Duration = Duration::from_secs(30);
const HEALTHY_UPTIME_RESET: Duration = Duration::from_secs(30);

#[cfg(unix)]
const CHILD_ENV_ALLOWLIST: &[&str] = &[
    "PATH",
    "HOME",
    "LANG",
    "LC_ALL",
    "XDG_RUNTIME_DIR",
    "DBUS_SESSION_BUS_ADDRESS",
    "TMPDIR",
];

#[cfg(not(unix))]
const CHILD_ENV_ALLOWLIST: &[&str] = &[
    "PATH",
    "HOME",
    "USERPROFILE",
    "LOCALAPPDATA",
    "SYSTEMROOT",
    "TEMP",
    "TMP",
];

#[cfg(unix)]
extern "C" {
    fn kill(pid: i32, sig: i32) -> i32;
    fn umask(mask: u32) -> u32;
    fn geteuid() -> u32;
}

#[cfg(unix)]
const SIGTERM: i32 = 15;

/// Resolve the default `tir_worker.py` path from `BARBATOS_TIR_WORKER`, `$HOME`, or a relative fallback.
pub fn default_tir_worker_script() -> PathBuf {
    if let Ok(p) = std::env::var("BARBATOS_TIR_WORKER") {
        let trimmed = p.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if let Some(home) = std::env::var_os("HOME").filter(|h| !h.is_empty()) {
        return PathBuf::from(home).join("basalt-tir-rsi/kernel/serve/tir_worker.py");
    }
    PathBuf::from("basalt-tir-rsi/kernel/serve/tir_worker.py")
}

/// Resolve the default `PYTHONPATH` for the TIR worker from `BARBATOS_TIR_PYTHONPATH`, `$HOME`, or a relative fallback.
pub fn default_tir_pythonpath() -> String {
    if let Ok(p) = std::env::var("BARBATOS_TIR_PYTHONPATH") {
        let trimmed = p.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    if let Some(home) = std::env::var_os("HOME").filter(|h| !h.is_empty()) {
        return PathBuf::from(home)
            .join("basalt-tir-rsi/kernel")
            .to_string_lossy()
            .into_owned();
    }
    "basalt-tir-rsi/kernel".to_string()
}

/// Default local Hindsight API URL handed to `tir_worker.py` when no override is set.
pub const DEFAULT_HINDSIGHT_URL: &str = "http://127.0.0.1:9177";

/// Resolve the `--hindsight-url` passed to `tir_worker.py` from `BARBATOS_HINDSIGHT_URL`
/// or `HINDSIGHT_URL`, defaulting to `http://127.0.0.1:9177`. Explicit disable values
/// (`0`, `off`, `false`, `none`, `disabled`) suppress the flag.
pub fn resolve_hindsight_url() -> Option<String> {
    for key in ["BARBATOS_HINDSIGHT_URL", "HINDSIGHT_URL"] {
        if let Ok(v) = std::env::var(key) {
            let t = v.trim();
            if !t.is_empty() {
                let low = t.to_ascii_lowercase();
                if matches!(low.as_str(), "0" | "off" | "false" | "none" | "disabled") {
                    return None;
                }
                return Some(t.trim_end_matches('/').to_string());
            }
        }
    }
    Some(DEFAULT_HINDSIGHT_URL.to_string())
}

/// Resolve the optional `--hindsight-bank` from `BARBATOS_HINDSIGHT_BANK` or
/// `HINDSIGHT_BANK`; omitted when unset so the worker uses its own default bank.
pub fn resolve_hindsight_bank() -> Option<String> {
    for key in ["BARBATOS_HINDSIGHT_BANK", "HINDSIGHT_BANK"] {
        if let Ok(v) = std::env::var(key) {
            let t = v.trim();
            if !t.is_empty() {
                return Some(t.to_string());
            }
        }
    }
    None
}

/// Configuration for `TirWorkerSupervisor`.
#[derive(Debug, Clone)]
pub struct WorkerSupervisorConfig {
    pub socket_path: Option<PathBuf>,
    pub script_path: PathBuf,
    pub ready_timeout: Duration,
    pub start_limit: Duration,
}

impl Default for WorkerSupervisorConfig {
    fn default() -> Self {
        Self {
            socket_path: None,
            script_path: default_tir_worker_script(),
            ready_timeout: WORKER_READY_TIMEOUT,
            start_limit: WORKER_START_LIMIT,
        }
    }
}

/// Manages an optional spawned `tir_worker.py` child process, its background restart supervisor,
/// and its private Unix socket.
pub struct TirWorkerSupervisor {
    socket_path: PathBuf,
    sync_child: Option<Child>,
    stop_tx: Option<watch::Sender<bool>>,
    current_pid: Arc<AtomicI32>,
    supervisor_task: Option<JoinHandle<()>>,
    owns_socket: bool,
    owns_dir: Option<PathBuf>,
}

impl TirWorkerSupervisor {
    /// Async entry point for Tokio contexts: ensures a Tier-1 TIR worker is reachable at
    /// `cfg.socket_path` (or a private `0700` runtime socket), spawns it without blocking Tokio
    /// threads, and starts a background supervision task that restarts the worker with bounded
    /// exponential backoff (`1s -> 30s`) if it crashes.
    ///
    /// Waits up to `ready_timeout` for the worker. Later it is still used once it is ready. Only a
    /// wrong setup is an error, such as a missing script or a socket directory that is not private.
    pub async fn ensure_or_spawn_async(cfg: WorkerSupervisorConfig) -> Result<Self> {
        let (socket_path, owns_socket, owns_dir) = resolve_socket_location(cfg.socket_path)?;

        if probe_unix_socket(&socket_path) {
            let _ = enforce_socket_0600(&socket_path);
            tracing::info!(
                socket = %socket_path.display(),
                "TIR worker already running (reusing existing socket)"
            );
            return Ok(Self {
                socket_path,
                sync_child: None,
                stop_tx: None,
                current_pid: Arc::new(AtomicI32::new(0)),
                supervisor_task: None,
                owns_socket: false,
                owns_dir: None,
            });
        }

        if !cfg.script_path.exists() {
            cleanup_owned_paths(&socket_path, owns_socket, owns_dir.as_deref());
            return Err(anyhow!(
                "TIR worker script not found: {}",
                cfg.script_path.display()
            ));
        }

        if let Some(parent) = socket_path.parent() {
            if !parent.as_os_str().is_empty() && !parent.exists() {
                ensure_private_dir(parent)?;
            }
        }

        if socket_path.exists() {
            let _ = fs::remove_file(&socket_path);
        }

        let pythonpath = build_pythonpath(&cfg.script_path);
        let mut child = spawn_tokio_worker(&cfg.script_path, &socket_path, &pythonpath)?;
        let initial_pid = child.id().unwrap_or(0);

        let waited =
            wait_for_tokio_worker_ready(&mut child, &socket_path, cfg.ready_timeout, None).await;
        match &waited {
            Ok(()) => tracing::info!(
                pid = initial_pid,
                socket = %socket_path.display(),
                "auto-spawned TIR worker (mode 0600)"
            ),
            Err(err) => tracing::warn!(
                error = %err,
                "starting without the TIR worker; its tools are off until it is ready"
            ),
        }

        let current_pid = Arc::new(AtomicI32::new(initial_pid as i32));
        let (stop_tx, stop_rx) = watch::channel(false);
        let supervisor_task = tokio::spawn(supervise_worker_loop(
            child,
            waited.is_ok(),
            cfg.script_path,
            socket_path.clone(),
            pythonpath,
            cfg.start_limit,
            Arc::clone(&current_pid),
            stop_rx,
        ));

        Ok(Self {
            socket_path,
            sync_child: None,
            stop_tx: Some(stop_tx),
            current_pid,
            supervisor_task: Some(supervisor_task),
            owns_socket: true,
            owns_dir,
        })
    }

    /// Synchronous entry point for non-async callers / unit tests.
    #[cfg(test)]
    pub fn ensure_or_spawn(cfg: WorkerSupervisorConfig) -> Result<Self> {
        let (socket_path, owns_socket, owns_dir) = resolve_socket_location(cfg.socket_path)?;

        if probe_unix_socket(&socket_path) {
            let _ = enforce_socket_0600(&socket_path);
            tracing::info!(
                socket = %socket_path.display(),
                "TIR worker already running (reusing existing socket)"
            );
            return Ok(Self {
                socket_path,
                sync_child: None,
                stop_tx: None,
                current_pid: Arc::new(AtomicI32::new(0)),
                supervisor_task: None,
                owns_socket: false,
                owns_dir: None,
            });
        }

        if !cfg.script_path.exists() {
            cleanup_owned_paths(&socket_path, owns_socket, owns_dir.as_deref());
            return Err(anyhow!(
                "TIR worker script not found: {}",
                cfg.script_path.display()
            ));
        }

        if let Some(parent) = socket_path.parent() {
            if !parent.as_os_str().is_empty() && !parent.exists() {
                ensure_private_dir(parent)?;
            }
        }

        if socket_path.exists() {
            let _ = fs::remove_file(&socket_path);
        }

        let pythonpath = build_pythonpath(&cfg.script_path);
        let mut child = spawn_sync_worker(&cfg.script_path, &socket_path, &pythonpath)?;

        let deadline = Instant::now() + cfg.ready_timeout;
        let mut ready = false;
        while Instant::now() < deadline {
            if let Some(status) = child.try_wait()? {
                cleanup_owned_paths(&socket_path, owns_socket, owns_dir.as_deref());
                return Err(anyhow!(
                    "tir_worker.py exited prematurely before binding {} (status: {status})",
                    socket_path.display()
                ));
            }
            if socket_path.exists() {
                enforce_socket_0600(&socket_path)?;
                if probe_unix_socket(&socket_path) {
                    enforce_socket_0600(&socket_path)?;
                    ready = true;
                    break;
                }
            }
            std::thread::sleep(WORKER_POLL_INTERVAL);
        }

        if !ready {
            terminate_sync_child(&mut child);
            cleanup_owned_paths(&socket_path, true, owns_dir.as_deref());
            return Err(anyhow!(
                "tir_worker.py did not become ready at {} within {:.1}s",
                socket_path.display(),
                cfg.ready_timeout.as_secs_f64()
            ));
        }

        let pid = child.id();
        tracing::info!(
            pid,
            socket = %socket_path.display(),
            "auto-spawned TIR worker (mode 0600)"
        );

        Ok(Self {
            socket_path,
            sync_child: Some(child),
            stop_tx: None,
            current_pid: Arc::new(AtomicI32::new(pid as i32)),
            supervisor_task: None,
            owns_socket: true,
            owns_dir,
        })
    }

    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    /// Returns `true` if this supervisor spawned and owns a child process.
    #[cfg(test)]
    pub fn spawned_child(&self) -> bool {
        self.sync_child.is_some() || self.supervisor_task.is_some()
    }

    /// Gracefully stop the background supervision task and child process asynchronously without
    /// blocking Tokio worker threads, then remove owned socket/dir artifacts.
    pub async fn shutdown_async(&mut self) {
        if let Some(tx) = self.stop_tx.take() {
            let _ = tx.send(true);
        }
        if let Some(handle) = self.supervisor_task.take() {
            let _ = handle.await;
        }
        if let Some(mut child) = self.sync_child.take() {
            terminate_sync_child(&mut child);
        }
        self.current_pid.store(0, Ordering::SeqCst);
        cleanup_owned_paths(
            &self.socket_path,
            self.owns_socket,
            self.owns_dir.as_deref(),
        );
        self.owns_socket = false;
        self.owns_dir = None;
    }

    /// Synchronous shutdown used by `Drop`. Safe to call multiple times.
    pub fn shutdown(&mut self) {
        if let Some(tx) = self.stop_tx.take() {
            let _ = tx.send(true);
        }
        if let Some(handle) = self.supervisor_task.take() {
            handle.abort();
        }
        if let Some(mut child) = self.sync_child.take() {
            terminate_sync_child(&mut child);
        } else {
            let pid = self.current_pid.swap(0, Ordering::SeqCst);
            #[cfg(unix)]
            if pid > 0 {
                // SAFETY: standard POSIX kill(pid, SIGTERM) on our own direct child PID.
                unsafe {
                    let _ = kill(pid, SIGTERM);
                }
            }
        }
        cleanup_owned_paths(
            &self.socket_path,
            self.owns_socket,
            self.owns_dir.as_deref(),
        );
        self.owns_socket = false;
        self.owns_dir = None;
    }
}

impl Drop for TirWorkerSupervisor {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Runs until `stop_rx` says stop. `ready` tells whether `child` already answers.
#[allow(clippy::too_many_arguments)]
async fn supervise_worker_loop(
    child: TokioChild,
    mut ready: bool,
    script_path: PathBuf,
    socket_path: PathBuf,
    pythonpath: String,
    start_limit: Duration,
    current_pid: Arc<AtomicI32>,
    mut stop_rx: watch::Receiver<bool>,
) {
    let mut backoff = RESTART_BACKOFF_MIN;
    let mut running = Some(child);

    loop {
        if let Some(mut child) = running.take() {
            if !ready {
                let started = wait_for_tokio_worker_ready(
                    &mut child,
                    &socket_path,
                    start_limit,
                    Some(&mut stop_rx),
                );
                match started.await {
                    Ok(()) => {
                        ready = true;
                        tracing::info!(
                            pid = child.id().unwrap_or(0),
                            socket = %socket_path.display(),
                            "TIR worker is ready (mode 0600)"
                        );
                    }
                    Err(err) => {
                        terminate_tokio_child(&mut child).await;
                        current_pid.store(0, Ordering::SeqCst);
                        if *stop_rx.borrow() {
                            return;
                        }
                        tracing::error!(
                            error = %err,
                            backoff_secs = backoff.as_secs(),
                            "TIR worker did not start; trying again"
                        );
                    }
                }
            }
            if ready {
                let started_at = Instant::now();
                tokio::select! {
                    _ = wait_for_stop(&mut stop_rx) => {
                        terminate_tokio_child(&mut child).await;
                        current_pid.store(0, Ordering::SeqCst);
                        return;
                    }
                    exit_res = child.wait() => {
                        current_pid.store(0, Ordering::SeqCst);
                        if *stop_rx.borrow() {
                            return;
                        }
                        if started_at.elapsed() >= HEALTHY_UPTIME_RESET {
                            backoff = RESTART_BACKOFF_MIN;
                        }
                        tracing::warn!(
                            status = ?exit_res,
                            socket = %socket_path.display(),
                            backoff_secs = backoff.as_secs(),
                            "TIR worker exited unexpectedly; restarting with backoff"
                        );
                    }
                }
            }
        }

        // Wait backoff duration, aborting immediately if shutdown is requested.
        tokio::select! {
            _ = wait_for_stop(&mut stop_rx) => {}
            _ = tokio::time::sleep(backoff) => {}
        }
        if *stop_rx.borrow() {
            return;
        }
        if !ready {
            backoff = (backoff * 2).min(RESTART_BACKOFF_MAX);
        }
        ready = false;
        let _ = fs::remove_file(&socket_path);
        match spawn_tokio_worker(&script_path, &socket_path, &pythonpath) {
            Ok(child) => {
                current_pid.store(child.id().unwrap_or(0) as i32, Ordering::SeqCst);
                running = Some(child);
            }
            Err(err) => tracing::error!(
                error = %err,
                next_backoff_secs = backoff.as_secs(),
                "failed to respawn TIR worker; backing off"
            ),
        }
    }
}

async fn wait_for_stop(stop_rx: &mut watch::Receiver<bool>) {
    loop {
        if *stop_rx.borrow() {
            return;
        }
        if stop_rx.changed().await.is_err() {
            return;
        }
    }
}

async fn wait_for_tokio_worker_ready(
    child: &mut TokioChild,
    socket_path: &Path,
    ready_timeout: Duration,
    mut stop_rx: Option<&mut watch::Receiver<bool>>,
) -> Result<()> {
    let deadline = Instant::now() + ready_timeout;
    while Instant::now() < deadline {
        if let Some(rx) = stop_rx.as_ref() {
            if *rx.borrow() {
                return Err(anyhow!("TIR worker startup cancelled"));
            }
        }
        if let Some(status) = child.try_wait()? {
            return Err(anyhow!(
                "tir_worker.py exited prematurely before binding {} (status: {status})",
                socket_path.display()
            ));
        }
        if socket_path.exists() {
            enforce_socket_0600(socket_path)?;
            if probe_unix_socket(socket_path) {
                enforce_socket_0600(socket_path)?;
                return Ok(());
            }
        }
        if let Some(rx) = stop_rx.as_deref_mut() {
            tokio::select! {
                _ = wait_for_stop(rx) => {
                    return Err(anyhow!("TIR worker startup cancelled"));
                }
                _ = tokio::time::sleep(WORKER_POLL_INTERVAL) => {}
            }
        } else {
            tokio::time::sleep(WORKER_POLL_INTERVAL).await;
        }
    }
    Err(anyhow!(
        "tir_worker.py did not become ready at {} within {:.1}s",
        socket_path.display(),
        ready_timeout.as_secs_f64()
    ))
}

fn resolve_socket_location(
    socket_opt: Option<PathBuf>,
) -> Result<(PathBuf, bool, Option<PathBuf>)> {
    if let Some(path) = socket_opt {
        return Ok((path, false, None));
    }

    if let Some(runtime_dir) = std::env::var_os("XDG_RUNTIME_DIR").filter(|v| !v.is_empty()) {
        let barbatos_dir = PathBuf::from(runtime_dir).join("barbatos");
        ensure_private_dir(&barbatos_dir)?;
        let sock = barbatos_dir.join(format!("tir-worker-{}.sock", std::process::id()));
        return Ok((sock, true, None));
    }

    let dir = std::env::temp_dir().join(format!("barbatos-tir-{}", std::process::id()));
    ensure_private_dir(&dir)?;
    let sock = dir.join("worker.sock");
    Ok((sock, true, Some(dir)))
}

fn ensure_private_dir(dir: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        match fs::symlink_metadata(dir) {
            Ok(meta) => {
                if meta.file_type().is_symlink() || !meta.is_dir() {
                    return Err(anyhow!(
                        "refusing to use non-directory or symlink as private TIR socket dir: {}",
                        dir.display()
                    ));
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let mut builder = DirBuilder::new();
                builder.recursive(true).mode(0o700);
                builder.create(dir).with_context(|| {
                    format!("failed to create private TIR socket dir {}", dir.display())
                })?;
            }
            Err(e) => {
                return Err(e).with_context(|| {
                    format!("failed to stat private TIR socket dir {}", dir.display())
                });
            }
        }

        let meta = fs::symlink_metadata(dir)
            .with_context(|| format!("failed to stat private TIR socket dir {}", dir.display()))?;
        if meta.file_type().is_symlink() || !meta.is_dir() {
            return Err(anyhow!(
                "refusing to use non-directory or symlink as private TIR socket dir: {}",
                dir.display()
            ));
        }
        // SAFETY: POSIX geteuid() has no failure modes or preconditions.
        let my_uid = unsafe { geteuid() };
        if meta.uid() != my_uid {
            return Err(anyhow!(
                "private TIR socket dir {} is owned by uid {} (expected {})",
                dir.display(),
                meta.uid(),
                my_uid
            ));
        }
        let mode = meta.permissions().mode() & 0o777;
        if mode & 0o077 != 0 {
            fs::set_permissions(dir, fs::Permissions::from_mode(0o700)).with_context(|| {
                format!(
                    "failed to tighten permissions on private TIR socket dir {} (was {:04o})",
                    dir.display(),
                    mode
                )
            })?;
            let recheck = fs::symlink_metadata(dir)?.permissions().mode() & 0o777;
            if recheck & 0o077 != 0 {
                return Err(anyhow!(
                    "private TIR socket dir {} still has unsafe mode {:04o}",
                    dir.display(),
                    recheck
                ));
            }
        }
        Ok(())
    }
    #[cfg(not(unix))]
    {
        fs::create_dir_all(dir).with_context(|| {
            format!("failed to create private TIR socket dir {}", dir.display())
        })?;
        Ok(())
    }
}

fn cleanup_owned_paths(socket_path: &Path, owns_socket: bool, owns_dir: Option<&Path>) {
    if owns_socket {
        let _ = fs::remove_file(socket_path);
    }
    if let Some(dir) = owns_dir {
        let _ = fs::remove_dir(dir);
    }
}

fn spawn_tokio_worker(
    script_path: &Path,
    socket_path: &Path,
    pythonpath: &str,
) -> Result<TokioChild> {
    let mut cmd = TokioCommand::new("python3");
    cmd.arg(script_path).arg("--socket").arg(socket_path);
    if let Some(url) = resolve_hindsight_url() {
        cmd.arg("--hindsight-url").arg(url);
    }
    if let Some(bank) = resolve_hindsight_bank() {
        cmd.arg("--hindsight-bank").arg(bank);
    }
    cmd.env_clear();
    for key in CHILD_ENV_ALLOWLIST {
        if let Some(val) = std::env::var_os(key) {
            cmd.env(key, val);
        }
    }
    cmd.env("PYTHONPATH", pythonpath)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::inherit())
        .kill_on_drop(true);
    #[cfg(unix)]
    {
        // SAFETY: `umask(0o077)` is async-signal-safe per POSIX.1-2008 and restricts the
        // worker's file creation mask before exec so the Unix socket is created atomically as 0600.
        unsafe {
            cmd.pre_exec(|| {
                umask(0o077);
                Ok(())
            });
        }
    }
    cmd.spawn().with_context(|| {
        format!(
            "failed to spawn TIR worker: python3 {} --socket {}",
            script_path.display(),
            socket_path.display()
        )
    })
}

#[cfg(test)]
fn spawn_sync_worker(script_path: &Path, socket_path: &Path, pythonpath: &str) -> Result<Child> {
    let mut cmd = Command::new("python3");
    cmd.arg(script_path).arg("--socket").arg(socket_path);
    if let Some(url) = resolve_hindsight_url() {
        cmd.arg("--hindsight-url").arg(url);
    }
    if let Some(bank) = resolve_hindsight_bank() {
        cmd.arg("--hindsight-bank").arg(bank);
    }
    cmd.env_clear();
    for key in CHILD_ENV_ALLOWLIST {
        if let Some(val) = std::env::var_os(key) {
            cmd.env(key, val);
        }
    }
    cmd.env("PYTHONPATH", pythonpath)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::inherit());
    #[cfg(unix)]
    {
        // SAFETY: `umask(0o077)` is async-signal-safe per POSIX.1-2008.
        unsafe {
            cmd.pre_exec(|| {
                umask(0o077);
                Ok(())
            });
        }
    }
    cmd.spawn().with_context(|| {
        format!(
            "failed to spawn TIR worker: python3 {} --socket {}",
            script_path.display(),
            socket_path.display()
        )
    })
}

pub fn build_pythonpath(script_path: &Path) -> String {
    let kernel_root = script_path
        .parent()
        .and_then(|parent| {
            if parent.file_name().and_then(|n| n.to_str()) == Some("serve") {
                parent.parent()
            } else {
                Some(parent)
            }
        })
        .map(|p| p.to_string_lossy().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(default_tir_pythonpath);

    let extra = std::env::var("BARBATOS_TIR_PYTHONPATH")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            std::env::var("PYTHONPATH")
                .ok()
                .filter(|s| !s.trim().is_empty())
        });

    let sep = if cfg!(windows) { ";" } else { ":" };
    match extra {
        Some(existing) if existing != kernel_root => format!("{kernel_root}{sep}{existing}"),
        _ => kernel_root,
    }
}

#[cfg(unix)]
fn probe_unix_socket(path: &Path) -> bool {
    if !path.exists() {
        return false;
    }
    UnixStream::connect(path).is_ok()
}

#[cfg(not(unix))]
fn probe_unix_socket(path: &Path) -> bool {
    let addr_opt = path
        .to_str()
        .and_then(|s| s.trim().parse::<std::net::SocketAddr>().ok())
        .or_else(|| {
            std::fs::read_to_string(path)
                .ok()
                .and_then(|txt| txt.trim().parse::<std::net::SocketAddr>().ok())
        });
    match addr_opt {
        Some(addr) if addr.ip().is_loopback() => {
            std::net::TcpStream::connect_timeout(&addr, Duration::from_millis(100)).is_ok()
        }
        _ => false,
    }
}

#[cfg(unix)]
fn enforce_socket_0600(path: &Path) -> Result<()> {
    fs::set_permissions(path, fs::Permissions::from_mode(0o600)).with_context(|| {
        format!(
            "failed to enforce 0600 permissions on TIR worker socket {}",
            path.display()
        )
    })
}

#[cfg(not(unix))]
fn enforce_socket_0600(_path: &Path) -> Result<()> {
    Ok(())
}

async fn terminate_tokio_child(child: &mut TokioChild) {
    if let Ok(Some(_)) = child.try_wait() {
        return;
    }
    #[cfg(unix)]
    {
        if let Some(pid) = child.id() {
            if pid > 0 && pid <= i32::MAX as u32 {
                // SAFETY: standard POSIX kill(pid, SIGTERM) on our own direct child PID.
                unsafe {
                    let _ = kill(pid as i32, SIGTERM);
                }
            }
        }
        if tokio::time::timeout(WORKER_STOP_GRACE, child.wait())
            .await
            .is_ok()
        {
            return;
        }
    }
    let _ = child.kill().await;
    let _ = child.wait().await;
}

fn terminate_sync_child(child: &mut Child) {
    if let Ok(Some(_)) = child.try_wait() {
        return;
    }
    #[cfg(unix)]
    {
        let pid = child.id() as i32;
        if pid > 0 {
            // SAFETY: standard POSIX kill(pid, SIGTERM) on our own direct child PID.
            unsafe {
                let _ = kill(pid, SIGTERM);
            }
        }
        let deadline = Instant::now() + WORKER_STOP_GRACE;
        while Instant::now() < deadline {
            if let Ok(Some(_)) = child.try_wait() {
                return;
            }
            std::thread::sleep(Duration::from_millis(25));
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_temp_dir(label: &str) -> PathBuf {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = if cfg!(target_os = "macos") {
            PathBuf::from("/tmp")
        } else {
            std::env::temp_dir()
        };
        let short_label: String = label.chars().take(8).collect();
        let dir = base.join(format!(
            "bsup-{short_label}-{}-{}-{n}",
            std::process::id(),
            nanos % 1_000_000_000
        ));
        ensure_private_dir(&dir).unwrap();
        dir
    }

    #[test]
    fn derives_kernel_pythonpath_from_serve_script() {
        let p = build_pythonpath(Path::new("/opt/basalt-tir-rsi/kernel/serve/tir_worker.py"));
        assert!(
            p == "/opt/basalt-tir-rsi/kernel" || p.starts_with("/opt/basalt-tir-rsi/kernel:"),
            "unexpected PYTHONPATH: {p}"
        );
    }

    #[test]
    fn hindsight_url_and_bank_resolution_defaults() {
        // Default URL is always passed when no explicit override is configured.
        if std::env::var("BARBATOS_HINDSIGHT_URL").is_err()
            && std::env::var("HINDSIGHT_URL").is_err()
        {
            assert_eq!(
                resolve_hindsight_url().as_deref(),
                Some(DEFAULT_HINDSIGHT_URL)
            );
            assert_eq!(DEFAULT_HINDSIGHT_URL, "http://127.0.0.1:9177");
        }
        // Bank is optional and absent unless configured.
        if std::env::var("BARBATOS_HINDSIGHT_BANK").is_err()
            && std::env::var("HINDSIGHT_BANK").is_err()
        {
            assert!(resolve_hindsight_bank().is_none());
        }
    }

    #[cfg(unix)]
    #[test]
    fn reuses_already_running_socket_without_spawning() {
        use std::os::unix::net::UnixListener;

        let dir = unique_temp_dir("reuse");
        let sock = dir.join("existing.sock");
        let _listener = UnixListener::bind(&sock).unwrap();

        let sup = TirWorkerSupervisor::ensure_or_spawn(WorkerSupervisorConfig {
            socket_path: Some(sock.clone()),
            script_path: PathBuf::from("/nonexistent/should_not_be_invoked.py"),
            ready_timeout: Duration::from_secs(1),
            ..Default::default()
        })
        .expect("should reuse already listening socket");

        assert!(!sup.spawned_child());
        assert_eq!(sup.socket_path(), sock.as_path());
        drop(sup);
        // Reused socket should NOT be deleted by supervisor drop
        assert!(sock.exists());
        let _ = fs::remove_file(&sock);
        let _ = fs::remove_dir(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn spawns_worker_enforces_0600_and_cleans_up_on_drop() {
        let dir = unique_temp_dir("spawn");
        let sock = dir.join("worker.sock");
        let script = dir.join("mock_tir_worker.py");
        fs::write(
            &script,
            r#"import argparse, os, signal, socket, sys, time
ap = argparse.ArgumentParser()
ap.add_argument("--socket", required=True)
args, _ = ap.parse_known_args()
sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
sock.bind(args.socket)
sock.listen(4)
running = True
def handle_term(signum, frame):
    global running
    running = False
signal.signal(signal.SIGTERM, handle_term)
sock.settimeout(0.1)
while running:
    try:
        conn, _ = sock.accept()
        conn.close()
    except socket.timeout:
        pass
sock.close()
"#,
        )
        .unwrap();

        let sup = TirWorkerSupervisor::ensure_or_spawn(WorkerSupervisorConfig {
            socket_path: Some(sock.clone()),
            script_path: script.clone(),
            ready_timeout: Duration::from_secs(3),
            ..Default::default()
        })
        .expect("supervisor should spawn mock worker and wait for readiness");

        assert!(sup.spawned_child());
        assert!(probe_unix_socket(&sock));

        let mode = fs::metadata(&sock).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "socket permissions must be atomically 0600");

        drop(sup);
        assert!(
            !sock.exists(),
            "owned socket should be removed after supervisor drop"
        );
        let _ = fs::remove_file(&script);
        let _ = fs::remove_dir(&dir);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn async_supervisor_sanitizes_env_and_restarts_on_crash() {
        let dir = unique_temp_dir("async-restart");
        let sock = dir.join("worker.sock");
        let script = dir.join("mock_async_worker.py");
        let starts_file = dir.join("starts.log");
        let leaked_file = dir.join("leaked.log");
        fs::write(
            &script,
            format!(
                r#"import argparse, os, signal, socket
ap = argparse.ArgumentParser()
ap.add_argument("--socket", required=True)
args, _ = ap.parse_known_args()
with open({starts_path:?}, "a") as f:
    f.write(f"{{os.getpid()}}\n")
with open({leaked_path:?}, "w") as f:
    f.write(os.environ.get("BARBATOS_SECRET_SHOULD_NOT_LEAK", ""))
sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
sock.bind(args.socket)
sock.listen(4)
running = True
def handle_term(signum, frame):
    global running
    running = False
signal.signal(signal.SIGTERM, handle_term)
sock.settimeout(0.1)
while running:
    try:
        conn, _ = sock.accept()
        conn.close()
    except socket.timeout:
        pass
sock.close()
"#,
                starts_path = starts_file.to_string_lossy(),
                leaked_path = leaked_file.to_string_lossy(),
            ),
        )
        .unwrap();

        std::env::set_var("BARBATOS_SECRET_SHOULD_NOT_LEAK", "top-secret-value");
        let mut sup = TirWorkerSupervisor::ensure_or_spawn_async(WorkerSupervisorConfig {
            socket_path: Some(sock.clone()),
            script_path: script.clone(),
            ready_timeout: Duration::from_secs(3),
            ..Default::default()
        })
        .await
        .expect("async supervisor should spawn mock worker");

        assert!(sup.spawned_child());
        assert_eq!(fs::read_to_string(&leaked_file).unwrap(), "");
        let mode = fs::metadata(&sock).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "socket must be 0600 via pre_exec umask");

        // Kill worker once to verify background supervisor restarts it after 1s backoff.
        let pid1 = sup.current_pid.load(Ordering::SeqCst);
        assert!(pid1 > 0);
        unsafe {
            let _ = kill(pid1, SIGTERM);
        }

        let deadline = Instant::now() + Duration::from_secs(5);
        let mut restarted = false;
        while Instant::now() < deadline {
            let pid2 = sup.current_pid.load(Ordering::SeqCst);
            if pid2 > 0 && pid2 != pid1 && probe_unix_socket(&sock) {
                restarted = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        assert!(
            restarted,
            "background supervisor must restart crashed worker"
        );

        sup.shutdown_async().await;
        assert!(!sock.exists());
        let _ = fs::remove_file(&starts_file);
        let _ = fs::remove_file(&leaked_file);
        let _ = fs::remove_file(&script);
        let _ = fs::remove_dir(&dir);
    }

    /// A worker script that runs `before` first, then listens until it is stopped.
    #[cfg(unix)]
    fn write_worker(dir: &Path, before: &str) -> PathBuf {
        let script = dir.join("mock_worker.py");
        let text = format!(
            r#"import os, socket, sys, time
D = os.path.dirname(os.path.abspath(sys.argv[0]))
with open(D + "/starts.log", "a") as f: f.write("x")
N = os.path.getsize(D + "/starts.log")
{before}
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.bind(sys.argv[sys.argv.index("--socket") + 1])
s.listen(4)
while True: s.accept()[0].close()
"#
        );
        fs::write(&script, text).unwrap();
        script
    }

    #[cfg(unix)]
    async fn start(dir: &Path, before: &str, limit_ms: u64) -> Result<TirWorkerSupervisor> {
        TirWorkerSupervisor::ensure_or_spawn_async(WorkerSupervisorConfig {
            socket_path: Some(dir.join("worker.sock")),
            script_path: write_worker(dir, before),
            ready_timeout: Duration::from_millis(200),
            start_limit: Duration::from_millis(limit_ms),
        })
        .await
    }

    #[cfg(unix)]
    async fn answers_within(sup: &TirWorkerSupervisor, limit: Duration) -> bool {
        let end = Instant::now() + limit;
        while Instant::now() < end {
            if probe_unix_socket(sup.socket_path()) {
                return true;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        false
    }

    #[cfg(unix)]
    fn starts(dir: &Path) -> u64 {
        fs::metadata(dir.join("starts.log")).map_or(0, |m| m.len())
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_slow_worker_does_not_hold_up_the_engine_and_is_used_later() {
        let dir = unique_temp_dir("slow");
        let t = Instant::now();
        let mut sup = start(&dir, "time.sleep(1.5)", 20_000).await.unwrap();
        assert!(t.elapsed() < Duration::from_millis(1200), "waited for it");
        assert!(!probe_unix_socket(sup.socket_path()));
        assert!(answers_within(&sup, Duration::from_secs(10)).await);
        assert_eq!(starts(&dir), 1, "the same worker, not a new one");
        sup.shutdown_async().await;
        assert!(!sup.socket_path().exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_worker_that_stops_or_hangs_at_the_start_is_started_again() {
        for (name, before, limit) in [
            ("exits", "if N == 1: sys.exit(3)", 20_000),
            ("hangs", "if N == 1: time.sleep(600)", 1000),
        ] {
            let dir = unique_temp_dir(name);
            let mut sup = start(&dir, before, limit).await.unwrap();
            assert!(
                answers_within(&sup, Duration::from_secs(15)).await,
                "{name}"
            );
            assert_eq!(starts(&dir), 2, "{name}");
            sup.shutdown_async().await;
            let _ = fs::remove_dir_all(&dir);
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn stopping_the_engine_also_stops_a_worker_that_is_still_starting() {
        let dir = unique_temp_dir("stop");
        let mut sup = start(&dir, "time.sleep(600)", 60_000).await.unwrap();
        let pid = sup.current_pid.load(Ordering::SeqCst);
        assert!(pid > 0);
        let t = Instant::now();
        sup.shutdown_async().await;
        assert!(t.elapsed() < Duration::from_secs(5));
        // SAFETY: signal 0 only asks whether the process exists.
        assert_ne!(unsafe { kill(pid, 0) }, 0, "still running");
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_missing_script_is_still_an_error() {
        let dir = unique_temp_dir("missing");
        let cfg = WorkerSupervisorConfig {
            socket_path: Some(dir.join("worker.sock")),
            script_path: dir.join("nothing.py"),
            ..Default::default()
        };
        assert!(TirWorkerSupervisor::ensure_or_spawn_async(cfg)
            .await
            .is_err());
        let _ = fs::remove_dir_all(&dir);
    }
}
