//! Managed lifecycle supervisor for the out-of-process Tier-1 `tir_worker.py` daemon.
//!
//! When `--auto-spawn-tir-worker` is enabled and no live worker is already listening at
//! `--tir-worker-socket`, spawns:
//!   `python3 <script> --socket <path>`
//! with `PYTHONPATH` configured, enforces `0600` Unix socket permissions, waits up to 3s for
//! socket readiness, and cleanly terminates the child process on `Drop` / graceful shutdown.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{anyhow, Context, Result};

#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
#[cfg(unix)]
use std::os::unix::net::UnixStream;

pub const DEFAULT_TIR_WORKER_SCRIPT: &str =
    "/home/jeffrey-watts/basalt-tir-rsi/kernel/serve/tir_worker.py";
pub const DEFAULT_TIR_PYTHONPATH: &str = "/home/jeffrey-watts/basalt-tir-rsi/kernel";
pub const WORKER_READY_TIMEOUT: Duration = Duration::from_secs(3);
const WORKER_POLL_INTERVAL: Duration = Duration::from_millis(25);
const WORKER_STOP_GRACE: Duration = Duration::from_millis(1500);

#[cfg(unix)]
extern "C" {
    fn kill(pid: i32, sig: i32) -> i32;
}

#[cfg(unix)]
const SIGTERM: i32 = 15;

/// Configuration for `TirWorkerSupervisor`.
#[derive(Debug, Clone)]
pub struct WorkerSupervisorConfig {
    pub socket_path: Option<PathBuf>,
    pub script_path: PathBuf,
    pub ready_timeout: Duration,
}

impl Default for WorkerSupervisorConfig {
    fn default() -> Self {
        Self {
            socket_path: None,
            script_path: PathBuf::from(DEFAULT_TIR_WORKER_SCRIPT),
            ready_timeout: WORKER_READY_TIMEOUT,
        }
    }
}

/// Manages an optional spawned `tir_worker.py` child process and its Unix socket.
pub struct TirWorkerSupervisor {
    socket_path: PathBuf,
    child: Option<Child>,
    owns_socket: bool,
    owns_dir: Option<PathBuf>,
}

impl TirWorkerSupervisor {
    /// Ensure a Tier-1 TIR worker is reachable at `cfg.socket_path` (or a private temp socket).
    ///
    /// If a live worker is already accepting connections on `cfg.socket_path`, reuses it without
    /// spawning a duplicate process. Otherwise spawns `python3 <script> --socket <path>`, enforces
    /// `0600` permissions on the socket, and waits up to `cfg.ready_timeout` (default 3s).
    pub fn ensure_or_spawn(cfg: WorkerSupervisorConfig) -> Result<Self> {
        let (socket_path, owns_socket, owns_dir) = match cfg.socket_path {
            Some(path) => (path, false, None),
            None => {
                let dir = std::env::temp_dir().join(format!("barbatos-tir-{}", std::process::id()));
                fs::create_dir_all(&dir).with_context(|| {
                    format!("failed to create private TIR socket dir {}", dir.display())
                })?;
                #[cfg(unix)]
                {
                    let _ = fs::set_permissions(&dir, fs::Permissions::from_mode(0o700));
                }
                let sock = dir.join("worker.sock");
                (sock, true, Some(dir))
            }
        };

        // If a worker is already listening at this socket, reuse it cleanly.
        if probe_unix_socket(&socket_path) {
            let _ = enforce_socket_0600(&socket_path);
            println!(
                "barbatos TIR worker already running at {} (reusing existing socket)",
                socket_path.display()
            );
            return Ok(Self {
                socket_path,
                child: None,
                owns_socket: false,
                owns_dir: None,
            });
        }

        if !cfg.script_path.exists() {
            return Err(anyhow!(
                "TIR worker script not found: {}",
                cfg.script_path.display()
            ));
        }

        if let Some(parent) = socket_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).with_context(|| {
                    format!("failed to create socket parent dir {}", parent.display())
                })?;
            }
        }

        // Remove stale socket file if present (connect probe already failed above).
        if socket_path.exists() {
            let _ = fs::remove_file(&socket_path);
        }

        let pythonpath = build_pythonpath(&cfg.script_path);
        let mut child = Command::new("python3")
            .arg(&cfg.script_path)
            .arg("--socket")
            .arg(&socket_path)
            .env("PYTHONPATH", &pythonpath)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit())
            .spawn()
            .with_context(|| {
                format!(
                    "failed to spawn TIR worker: python3 {} --socket {}",
                    cfg.script_path.display(),
                    socket_path.display()
                )
            })?;

        let deadline = Instant::now() + cfg.ready_timeout;
        let mut ready = false;
        while Instant::now() < deadline {
            if let Some(status) = child.try_wait()? {
                if owns_socket {
                    let _ = fs::remove_file(&socket_path);
                }
                if let Some(ref dir) = owns_dir {
                    let _ = fs::remove_dir(dir);
                }
                return Err(anyhow!(
                    "tir_worker.py exited prematurely before binding {} (status: {status})",
                    socket_path.display()
                ));
            }
            if socket_path.exists() {
                enforce_socket_0600(&socket_path)?;
                if probe_unix_socket(&socket_path) {
                    // Re-verify 0600 right after bind/listen completes.
                    enforce_socket_0600(&socket_path)?;
                    ready = true;
                    break;
                }
            }
            std::thread::sleep(WORKER_POLL_INTERVAL);
        }

        if !ready {
            terminate_child(&mut child);
            let _ = fs::remove_file(&socket_path);
            if let Some(ref dir) = owns_dir {
                let _ = fs::remove_dir(dir);
            }
            return Err(anyhow!(
                "tir_worker.py did not become ready at {} within {:.1}s",
                socket_path.display(),
                cfg.ready_timeout.as_secs_f64()
            ));
        }

        println!(
            "barbatos auto-spawned TIR worker (pid {}) on {} (mode 0600)",
            child.id(),
            socket_path.display()
        );

        Ok(Self {
            socket_path,
            child: Some(child),
            owns_socket: true,
            owns_dir,
        })
    }

    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    /// Returns `true` if this supervisor spawned and owns a child process.
    #[allow(dead_code)]
    pub fn spawned_child(&self) -> bool {
        self.child.is_some()
    }

    /// Cleanly terminate the supervised child process (SIGTERM, then SIGKILL fallback) and remove
    /// any owned socket file. Safe to call multiple times.
    pub fn shutdown(&mut self) {
        if let Some(mut child) = self.child.take() {
            terminate_child(&mut child);
        }
        if self.owns_socket {
            let _ = fs::remove_file(&self.socket_path);
            self.owns_socket = false;
        }
        if let Some(dir) = self.owns_dir.take() {
            let _ = fs::remove_dir(&dir);
        }
    }
}

impl Drop for TirWorkerSupervisor {
    fn drop(&mut self) {
        self.shutdown();
    }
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
        .unwrap_or_else(|| DEFAULT_TIR_PYTHONPATH.to_string());

    match std::env::var("PYTHONPATH") {
        Ok(existing) if !existing.trim().is_empty() => format!("{kernel_root}:{existing}"),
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
fn probe_unix_socket(_path: &Path) -> bool {
    false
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

fn terminate_child(child: &mut Child) {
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
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_temp_dir(label: &str) -> PathBuf {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "barbatos-srv-sup-{label}-{}-{nanos}-{n}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn derives_kernel_pythonpath_from_serve_script() {
        let p = build_pythonpath(Path::new(DEFAULT_TIR_WORKER_SCRIPT));
        assert!(
            p == DEFAULT_TIR_PYTHONPATH || p.starts_with(&format!("{DEFAULT_TIR_PYTHONPATH}:")),
            "unexpected PYTHONPATH: {p}"
        );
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
args = ap.parse_args()
sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
sock.bind(args.socket)
os.chmod(args.socket, 0o666)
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
        })
        .expect("supervisor should spawn mock worker and wait for readiness");

        assert!(sup.spawned_child());
        assert!(probe_unix_socket(&sock));

        let mode = fs::metadata(&sock).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "socket permissions must be enforced to 0600");

        drop(sup);
        assert!(
            !sock.exists(),
            "owned socket should be removed after supervisor drop"
        );
        let _ = fs::remove_file(&script);
        let _ = fs::remove_dir(&dir);
    }
}
