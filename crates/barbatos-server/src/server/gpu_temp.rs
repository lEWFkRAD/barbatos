//! Cached GPU temperature probing and thermal-guard configuration.

use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::sync::Mutex;

const GPU_TEMP_CACHE_TTL: Duration = Duration::from_secs(5);
const GPU_TEMP_QUERY_TIMEOUT: Duration = Duration::from_secs(1);
const DEFAULT_BG_MAX_TEMP_C: f64 = 82.0;

pub(super) fn bg_max_temp_c() -> f64 {
    std::env::var("BARBATOS_BG_MAX_TEMP_C")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(DEFAULT_BG_MAX_TEMP_C)
}

#[derive(Clone, Copy)]
struct GpuTempState {
    last_probe: Instant,
    last_known_temp_c: Option<f64>,
}

#[derive(Clone, Default)]
pub struct GpuTempCache {
    inner: Arc<Mutex<Option<GpuTempState>>>,
}

impl GpuTempCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Return cached GPU temperature in Celsius (5s TTL), coalescing concurrent `nvidia-smi`
    /// probes under an async mutex. On probe error/timeout, retains the last known reading
    /// (or returns `None` if no reading was ever obtained) instead of silently reporting `0.0`°C.
    pub async fn get_temp_c(&self, device_id: i32) -> Option<f64> {
        let mut guard = self.inner.lock().await;
        if let Some(st) = *guard {
            if st.last_probe.elapsed() < GPU_TEMP_CACHE_TTL {
                return st.last_known_temp_c;
            }
        }

        let measured = query_gpu_temp_c(device_id).await;
        let resolved = match measured {
            Some(temp) => Some(temp),
            None => {
                let prev = guard.and_then(|s| s.last_known_temp_c);
                if let Some(t) = prev {
                    tracing::warn!(
                        device_id,
                        retained_temp_c = t,
                        "GPU temperature probe failed; retaining last known temperature"
                    );
                } else {
                    tracing::warn!(
                        device_id,
                        "GPU temperature probe failed with no prior reading"
                    );
                }
                prev
            }
        };
        *guard = Some(GpuTempState {
            last_probe: Instant::now(),
            last_known_temp_c: resolved,
        });
        resolved
    }
}

async fn query_gpu_temp_c(device_id: i32) -> Option<f64> {
    let idx = device_id.max(0).to_string();
    let mut cmd = tokio::process::Command::new("nvidia-smi");
    cmd.args([
        "--query-gpu=temperature.gpu",
        "--format=csv,noheader,nounits",
        "-i",
        &idx,
    ])
    .kill_on_drop(true)
    .stdin(std::process::Stdio::null())
    .stdout(std::process::Stdio::piped())
    .stderr(std::process::Stdio::null());

    let child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            tracing::warn!(error = %e, device_id, "failed to spawn nvidia-smi");
            return None;
        }
    };

    match tokio::time::timeout(GPU_TEMP_QUERY_TIMEOUT, child.wait_with_output()).await {
        Ok(Ok(output)) if output.status.success() => {
            let stdout = String::from_utf8_lossy(&output.stdout);
            parse_nvidia_smi_temp(&stdout)
        }
        Ok(Ok(output)) => {
            tracing::warn!(status = ?output.status, device_id, "nvidia-smi returned non-zero status");
            None
        }
        Ok(Err(e)) => {
            tracing::warn!(error = %e, device_id, "nvidia-smi wait_with_output error");
            None
        }
        Err(_) => {
            tracing::warn!(device_id, "nvidia-smi probe timed out; child killed");
            None
        }
    }
}

pub(super) fn parse_nvidia_smi_temp(stdout: &str) -> Option<f64> {
    stdout
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .and_then(|line| line.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
}
