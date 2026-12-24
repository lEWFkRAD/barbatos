//! Pure-Rust replacement for the C CUDA-graph shim
//! (`barbatos_graph_begin_capture` / `end_capture` / `launch` / `destroy` in
//! `cuda/src/device.cu`).
//!
//! The C functions are four thin wrappers over the CUDA runtime API. This
//! module declares those runtime entry points directly and calls them from
//! Rust, so no barbatos C code sits between `CudaGraphExec` and libcudart.
//! Semantics mirror the C shim exactly:
//!
//! - begin: `cudaStreamBeginCapture` with `cudaStreamCaptureModeThreadLocal`
//! - end: `cudaStreamEndCapture`, `cudaGraphInstantiate` (flags 0), the
//!   source graph is destroyed either way, then `cudaGraphUpload` with its
//!   result ignored (pre-upload so the first replay avoids the upload stall)
//! - launch: `cudaGraphLaunch`
//! - destroy: null is a no-op success, else `cudaGraphExecDestroy`
//!
//! Gated by `BARBATOS_RUST_GRAPHS`, read once (graphs bake in the capture
//! path, so switching mid-process would silently mix the two). Default off:
//! the C shim stays the live path until this one passes the parity gate.

use std::ffi::{c_void, CStr};
use std::sync::OnceLock;

use crate::wrappers::{CudaError, Result};

/// Whether the Rust graph path is active in this process.
pub fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let on = std::env::var("BARBATOS_RUST_GRAPHS")
            .is_ok_and(|v| matches!(v.trim(), "1" | "true" | "on"));
        if on {
            eprintln!("Rust CUDA graph shim active (BARBATOS_RUST_GRAPHS)");
        }
        on
    })
}

// cudaStreamCaptureModeThreadLocal
const STREAM_CAPTURE_MODE_THREAD_LOCAL: u32 = 1;

#[cfg(not(any(feature = "cpu-stub", target_os = "macos")))]
extern "C" {
    fn cudaStreamBeginCapture(stream: *mut c_void, mode: u32) -> i32;
    fn cudaStreamEndCapture(stream: *mut c_void, out_graph: *mut *mut c_void) -> i32;
    fn cudaGraphInstantiate(out_exec: *mut *mut c_void, graph: *mut c_void, flags: u64) -> i32;
    fn cudaGraphDestroy(graph: *mut c_void) -> i32;
    fn cudaGraphUpload(exec: *mut c_void, stream: *mut c_void) -> i32;
    fn cudaGraphLaunch(exec: *mut c_void, stream: *mut c_void) -> i32;
    fn cudaGraphExecDestroy(exec: *mut c_void) -> i32;
    fn cudaGetErrorName(code: i32) -> *const std::ffi::c_char;
    fn cudaGetErrorString(code: i32) -> *const std::ffi::c_char;
}

/// The CPU-stub and Metal builds do not link libcudart. They get the same entry
/// points here, and each one fails, so turning on `BARBATOS_RUST_GRAPHS` there
/// returns an error instead of breaking the link.
#[cfg(any(feature = "cpu-stub", target_os = "macos"))]
#[allow(non_snake_case)]
mod no_cudart {
    use std::ffi::{c_char, c_void};

    const UNAVAILABLE: i32 = -1;

    pub unsafe fn cudaStreamBeginCapture(_stream: *mut c_void, _mode: u32) -> i32 {
        UNAVAILABLE
    }
    pub unsafe fn cudaStreamEndCapture(_stream: *mut c_void, _out: *mut *mut c_void) -> i32 {
        UNAVAILABLE
    }
    pub unsafe fn cudaGraphInstantiate(
        _out: *mut *mut c_void,
        _graph: *mut c_void,
        _flags: u64,
    ) -> i32 {
        UNAVAILABLE
    }
    pub unsafe fn cudaGraphDestroy(_graph: *mut c_void) -> i32 {
        UNAVAILABLE
    }
    pub unsafe fn cudaGraphUpload(_exec: *mut c_void, _stream: *mut c_void) -> i32 {
        UNAVAILABLE
    }
    pub unsafe fn cudaGraphLaunch(_exec: *mut c_void, _stream: *mut c_void) -> i32 {
        UNAVAILABLE
    }
    pub unsafe fn cudaGraphExecDestroy(_exec: *mut c_void) -> i32 {
        UNAVAILABLE
    }
    pub unsafe fn cudaGetErrorName(_code: i32) -> *const c_char {
        std::ptr::null()
    }
    pub unsafe fn cudaGetErrorString(_code: i32) -> *const c_char {
        std::ptr::null()
    }
}
#[cfg(any(feature = "cpu-stub", target_os = "macos"))]
use no_cudart::*;

fn check_rt(code: i32, what: &str) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    let (name, msg) = unsafe {
        let name = cudaGetErrorName(code);
        let msg = cudaGetErrorString(code);
        (
            if name.is_null() {
                format!("cudaError{code}")
            } else {
                CStr::from_ptr(name).to_string_lossy().into_owned()
            },
            if msg.is_null() {
                String::new()
            } else {
                CStr::from_ptr(msg).to_string_lossy().into_owned()
            },
        )
    };
    Err(CudaError::Runtime {
        code,
        message: format!("{what}: {name}: {msg}"),
    })
}

/// Begin stream capture (thread-local mode), mirroring
/// `barbatos_graph_begin_capture`.
///
/// # Safety
/// `stream` must be a live `cudaStream_t`.
pub unsafe fn begin_capture(stream: *mut c_void) -> Result<()> {
    check_rt(
        unsafe { cudaStreamBeginCapture(stream, STREAM_CAPTURE_MODE_THREAD_LOCAL) },
        "cudaStreamBeginCapture",
    )
}

/// End stream capture, instantiate the executable graph, and pre-upload it,
/// mirroring `barbatos_graph_end_capture`. On success returns the
/// `cudaGraphExec_t` as an opaque pointer.
///
/// # Safety
/// `stream` must be capturing (see [`begin_capture`]).
pub unsafe fn end_capture(stream: *mut c_void) -> Result<*mut c_void> {
    let mut graph: *mut c_void = std::ptr::null_mut();
    check_rt(
        unsafe { cudaStreamEndCapture(stream, &mut graph) },
        "cudaStreamEndCapture",
    )?;
    let mut exec: *mut c_void = std::ptr::null_mut();
    let rc = unsafe { cudaGraphInstantiate(&mut exec, graph, 0) };
    unsafe { cudaGraphDestroy(graph) };
    check_rt(rc, "cudaGraphInstantiate")?;
    // Pre-upload so the first replay avoids the upload stall; the C shim
    // ignores this result and so do we.
    let _ = unsafe { cudaGraphUpload(exec, stream) };
    Ok(exec)
}

/// Launch a captured executable graph, mirroring `barbatos_graph_launch`.
///
/// # Safety
/// `exec` must be a live `cudaGraphExec_t` from [`end_capture`]; `stream` a
/// live `cudaStream_t`.
pub unsafe fn launch(exec: *mut c_void, stream: *mut c_void) -> Result<()> {
    check_rt(unsafe { cudaGraphLaunch(exec, stream) }, "cudaGraphLaunch")
}

/// Destroy an executable graph, mirroring `barbatos_graph_destroy` (null is
/// a no-op success).
///
/// # Safety
/// `exec` must be a live `cudaGraphExec_t` from [`end_capture`] or null, and
/// must not be used afterwards.
pub unsafe fn destroy(exec: *mut c_void) -> Result<()> {
    if exec.is_null() {
        return Ok(());
    }
    check_rt(
        unsafe { cudaGraphExecDestroy(exec) },
        "cudaGraphExecDestroy",
    )
}

#[cfg(all(test, feature = "cpu-stub"))]
mod cpu_stub_tests {
    use super::*;

    #[test]
    fn capture_and_launch_fail_cleanly_without_cudart() {
        let null = std::ptr::null_mut();
        assert!(unsafe { begin_capture(null) }.is_err());
        assert!(unsafe { end_capture(null) }.is_err());
        assert!(unsafe { launch(null, null) }.is_err());
    }
}
