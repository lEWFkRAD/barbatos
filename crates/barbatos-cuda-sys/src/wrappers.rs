//! Safe RAII wrappers (`DeviceBuf`, `PinnedBuf`, `CudaStream`, `CudaGraphExec`, `CudaEvent`)
//! and runtime GPU backend capability discovery (`GpuBackendCaps`).

use std::ffi::{c_char, c_void, CStr};
use std::ptr::NonNull;
use thiserror::Error;

use crate::ffi;
#[cfg(feature = "inkling2")]
use crate::{BARBATOS_FP8_PAGE_BYTES, BARBATOS_RES2_PAGE_BYTES};

#[derive(Debug, Error)]
pub enum CudaError {
    #[error("CUDA error ({code}): {message}")]
    Runtime { code: i32, message: String },
    #[error("buffer size mismatch: expected {expected} bytes, got {actual}")]
    SizeMismatch { expected: usize, actual: usize },
}

pub type Result<T> = std::result::Result<T, CudaError>;

#[repr(C)]
#[derive(Debug, Clone)]
pub struct RawGpuInfo {
    pub device_id: i32,
    pub compute_major: i32,
    pub compute_minor: i32,
    pub total_vram_bytes: u64,
    pub free_vram_bytes: u64,
    pub name: [c_char; 128],
}

#[derive(Debug, Clone)]
pub struct GpuInfo {
    pub device_id: i32,
    pub compute_major: i32,
    pub compute_minor: i32,
    pub total_vram_bytes: u64,
    pub free_vram_bytes: u64,
    pub name: String,
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BarbatosKvEncoding {
    Fp8Exact = 0,
    LoopResidualInt2 = 1,
    LoopAnchorShared = 2,
}

/// 16-byte device parameter struct for [`ffi::barbatos_sample_gumbel_f32`].
/// When `per_row != 0`, `sample_params_dev` points to an array of `rows` structs.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct BarbatosGumbelParams {
    pub inv_temp: f32,
    pub per_row: u32,
    pub seed: u64,
}

/// 32-byte device parameter struct for [`ffi::barbatos_sample_topkp_f32`].
/// When `per_row != 0`, `params_dev` points to an array of `rows` structs.
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default)]
pub struct BarbatosTopKpParams {
    pub inv_temp: f32,
    pub min_p: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub seed: u64,
    pub per_row: u32,
    pub pad: u32,
}

/// 32-byte per-row logit penalty descriptor for [`ffi::barbatos_apply_penalties_f32`].
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default)]
pub struct BarbatosLogitPenaltyDesc {
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    pub n_entries: i32,
    pub entry_offset: i32,
    pub pad0: i32,
    pub pad1: i32,
    pub pad2: i32,
}

/// Active GPU execution backend kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuBackendKind {
    Cuda,
    Metal,
}

/// Runtime-discovered hardware & backend capabilities for HAL dispatch (replaces `cfg!(target_os = "macos")`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuBackendCaps {
    pub backend_kind: GpuBackendKind,
    pub supports_graphs: bool,
    pub supports_pdl: bool,
    pub supports_unified_mmap: bool,
    pub supports_nvfp4_hw: bool,
    pub supports_fp8_hw: bool,
    pub supports_dflash2_kernels: bool,
    pub default_max_exec_rows: usize,
    pub default_qwen4_slots: usize,
}

impl GpuBackendCaps {
    /// Default capabilities derived from compile-time target before `init_device()` runs.
    pub const fn compile_time_default() -> Self {
        #[cfg(target_os = "macos")]
        {
            Self {
                backend_kind: GpuBackendKind::Metal,
                supports_graphs: false,
                supports_pdl: false,
                supports_unified_mmap: true,
                supports_nvfp4_hw: false,
                supports_fp8_hw: false,
                supports_dflash2_kernels: true,
                default_max_exec_rows: 256,
                default_qwen4_slots: 1,
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            Self {
                backend_kind: GpuBackendKind::Cuda,
                supports_graphs: true,
                supports_pdl: true,
                supports_unified_mmap: false,
                supports_nvfp4_hw: true,
                supports_fp8_hw: true,
                supports_dflash2_kernels: true,
                default_max_exec_rows: 2048,
                default_qwen4_slots: 12,
            }
        }
    }
}

static CACHED_BACKEND_CAPS: std::sync::RwLock<Option<GpuBackendCaps>> =
    std::sync::RwLock::new(None);

/// Return the active GPU backend capabilities (populated by [`init_device`], falling back to
/// [`GpuBackendCaps::compile_time_default`] if queried prior to device initialization).
pub fn backend_caps() -> GpuBackendCaps {
    if let Ok(guard) = CACHED_BACKEND_CAPS.read() {
        if let Some(caps) = *guard {
            return caps;
        }
    }
    GpuBackendCaps::compile_time_default()
}

impl GpuInfo {
    /// Hardware & backend capabilities corresponding to this initialized GPU device.
    pub fn caps(&self) -> GpuBackendCaps {
        #[cfg(target_os = "macos")]
        {
            GpuBackendCaps::compile_time_default()
        }
        #[cfg(not(target_os = "macos"))]
        {
            let sm = self.compute_major * 10 + self.compute_minor;
            GpuBackendCaps {
                backend_kind: GpuBackendKind::Cuda,
                supports_graphs: true,
                supports_pdl: sm >= 90,
                supports_unified_mmap: false,
                supports_nvfp4_hw: sm >= 120,
                supports_fp8_hw: sm >= 89,
                supports_dflash2_kernels: true,
                default_max_exec_rows: 2048,
                default_qwen4_slots: 12,
            }
        }
    }
}

/// Set runtime `M_TILE` override for large-batch NVFP4 MoE MMA (`0` = auto heuristic, `32`/`64`/`128` = forced).
pub fn set_moe_m_tile(m_tile: i32) {
    unsafe { ffi::barbatos_set_moe_m_tile(m_tile) };
}

/// Set runtime QSA decode split-K count (`0` = batch-adaptive auto; explicit `8`, `16`, `32`, or `64`).
pub fn set_qsa_split_k(split_k: i32) {
    unsafe { ffi::barbatos_set_qsa_split_k(split_k) };
}

/// Set runtime QSA decode radix indexer override (`<0` = env default, `0` = legacy 64-bin, `>0` = 1-pass FP16-radix).
pub fn set_qsa_radix_decode(enabled: i32) {
    unsafe { ffi::barbatos_set_qsa_radix_decode(enabled) };
}

pub fn check(code: i32) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    let msg = unsafe {
        let ptr = ffi::barbatos_cuda_last_error();
        if ptr.is_null() {
            format!("CUDA error code {code}")
        } else {
            let s = CStr::from_ptr(ptr).to_string_lossy().into_owned();
            if s.is_empty() {
                format!("CUDA error code {code}")
            } else {
                s
            }
        }
    };
    Err(CudaError::Runtime { code, message: msg })
}

pub fn device_count() -> Result<i32> {
    let n = unsafe { ffi::barbatos_cuda_device_count() };
    if n < 0 {
        let code = n.checked_neg().unwrap_or(1);
        check(code)?;
        return Err(CudaError::Runtime {
            code,
            message: format!("barbatos_cuda_device_count returned {n}"),
        });
    }
    Ok(n)
}

pub fn init_device(device_id: i32) -> Result<GpuInfo> {
    let mut raw = RawGpuInfo {
        device_id: 0,
        compute_major: 0,
        compute_minor: 0,
        total_vram_bytes: 0,
        free_vram_bytes: 0,
        name: [0; 128],
    };
    check(unsafe { ffi::barbatos_cuda_init(device_id, &mut raw) })?;
    // Load the Rust kernels before any graph capture, and fail at startup if the cubin is bad.
    #[cfg(feature = "rust-kernels")]
    if crate::rk::switch::enabled() {
        let n = crate::rk::preload().map_err(|(name, code)| CudaError::Runtime {
            code,
            message: format!("loading Rust kernel {name}"),
        })?;
        eprintln!("[rust-kernels] {n} Rust GPU kernels active");
    }
    let name_bytes: [u8; 128] = raw.name.map(|c| c as u8);
    let name = match CStr::from_bytes_until_nul(&name_bytes) {
        Ok(cstr) => cstr.to_string_lossy().into_owned(),
        Err(_) => String::from_utf8_lossy(&name_bytes).into_owned(),
    };
    let info = GpuInfo {
        device_id: raw.device_id,
        compute_major: raw.compute_major,
        compute_minor: raw.compute_minor,
        total_vram_bytes: raw.total_vram_bytes,
        free_vram_bytes: raw.free_vram_bytes,
        name,
    };
    ACTIVE_DEVICE_ID.store(info.device_id, std::sync::atomic::Ordering::Relaxed);
    if let Ok(mut guard) = CACHED_BACKEND_CAPS.write() {
        *guard = Some(info.caps());
    }
    Ok(info)
}

static ACTIVE_DEVICE_ID: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

/// Returns the device ID most recently initialized via [`init_device`] (defaults to `0`).
pub fn active_device_id() -> i32 {
    ACTIVE_DEVICE_ID.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn mem_info(device_id: i32) -> Result<(u64, u64)> {
    let mut free = 0u64;
    let mut total = 0u64;
    check(unsafe { ffi::barbatos_cuda_mem_info(device_id, &mut free, &mut total) })?;
    Ok((free, total))
}

pub struct CudaStream {
    raw: NonNull<c_void>,
}

unsafe impl Send for CudaStream {}
unsafe impl Sync for CudaStream {}

impl CudaStream {
    pub fn new() -> Result<Self> {
        let mut raw: *mut c_void = std::ptr::null_mut();
        check(unsafe { ffi::barbatos_cuda_stream_create(&mut raw) })?;
        Ok(Self {
            raw: NonNull::new(raw).ok_or_else(|| CudaError::Runtime {
                code: -1,
                message: "barbatos_cuda_stream_create returned null".into(),
            })?,
        })
    }

    pub fn raw(&self) -> *mut c_void {
        self.raw.as_ptr()
    }

    pub fn sync(&self) -> Result<()> {
        check(unsafe { ffi::barbatos_cuda_stream_sync(self.raw.as_ptr()) })
    }

    /// Make this stream wait for `event` without stalling the host (CUDA-Graph-capture safe for fork/join DAGs!).
    pub fn wait_event(&self, event: &CudaEvent) -> Result<()> {
        check(unsafe { ffi::barbatos_cuda_stream_wait_event(self.raw.as_ptr(), event.raw()) })
    }

    /// Configure Blackwell L2 cache persisting access policy window for `[base_ptr, base_ptr + num_bytes)`.
    ///
    /// # Safety
    /// `base_ptr` must either be null (with `num_bytes == 0` to clear the window) or point to a
    /// valid CUDA device allocation of at least `num_bytes` bytes that remains valid while this
    /// stream executes kernels using the persisting policy.
    pub unsafe fn set_l2_persist(
        &self,
        base_ptr: *mut c_void,
        num_bytes: usize,
        hit_ratio: f32,
    ) -> Result<()> {
        check(unsafe {
            ffi::barbatos_cuda_set_l2_persist(self.raw.as_ptr(), base_ptr, num_bytes, hit_ratio)
        })
    }
}

pub fn set_l2_persist_limit(bytes: usize) -> Result<()> {
    check(unsafe { ffi::barbatos_cuda_set_l2_persist_limit(bytes) })
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        let _ = unsafe { ffi::barbatos_cuda_stream_destroy(self.raw.as_ptr()) };
    }
}

pub struct CudaGraphExec {
    raw: NonNull<c_void>,
}

unsafe impl Send for CudaGraphExec {}
unsafe impl Sync for CudaGraphExec {}

impl CudaGraphExec {
    pub fn begin_capture(stream: &CudaStream) -> Result<()> {
        if crate::graph_rust::enabled() {
            return unsafe { crate::graph_rust::begin_capture(stream.raw()) };
        }
        check(unsafe { ffi::barbatos_graph_begin_capture(stream.raw()) })
    }

    pub fn end_capture(stream: &CudaStream) -> Result<Self> {
        let raw = if crate::graph_rust::enabled() {
            unsafe { crate::graph_rust::end_capture(stream.raw()) }?
        } else {
            let mut raw: *mut c_void = std::ptr::null_mut();
            check(unsafe { ffi::barbatos_graph_end_capture(stream.raw(), &mut raw) })?;
            raw
        };
        Ok(Self {
            raw: NonNull::new(raw).ok_or_else(|| CudaError::Runtime {
                code: -1,
                message: "barbatos_graph_end_capture returned null".into(),
            })?,
        })
    }

    pub fn launch(&self, stream: &CudaStream) -> Result<()> {
        if crate::graph_rust::enabled() {
            return unsafe { crate::graph_rust::launch(self.raw.as_ptr(), stream.raw()) };
        }
        check(unsafe { ffi::barbatos_graph_launch(self.raw.as_ptr(), stream.raw()) })
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if crate::graph_rust::enabled() {
            let _ = unsafe { crate::graph_rust::destroy(self.raw.as_ptr()) };
        } else {
            let _ = unsafe { ffi::barbatos_graph_destroy(self.raw.as_ptr()) };
        }
    }
}

/// RAII wrapper around `cudaEvent_t` for zero-sync GPU hardware profiling.
pub struct CudaEvent {
    raw: NonNull<c_void>,
}

unsafe impl Send for CudaEvent {}
unsafe impl Sync for CudaEvent {}

impl CudaEvent {
    pub fn new() -> Result<Self> {
        let mut raw: *mut c_void = std::ptr::null_mut();
        check(unsafe { ffi::barbatos_cuda_event_create(&mut raw) })?;
        Ok(Self {
            raw: NonNull::new(raw).ok_or_else(|| CudaError::Runtime {
                code: -1,
                message: "barbatos_cuda_event_create returned null".into(),
            })?,
        })
    }

    pub fn new_notiming() -> Result<Self> {
        let mut raw: *mut c_void = std::ptr::null_mut();
        check(unsafe { ffi::barbatos_cuda_event_create_notiming(&mut raw) })?;
        Ok(Self {
            raw: NonNull::new(raw).ok_or_else(|| CudaError::Runtime {
                code: -1,
                message: "barbatos_cuda_event_create_notiming returned null".into(),
            })?,
        })
    }

    pub fn raw(&self) -> *mut c_void {
        self.raw.as_ptr()
    }

    pub fn record(&self, stream: &CudaStream) -> Result<()> {
        check(unsafe { ffi::barbatos_cuda_event_record(self.raw.as_ptr(), stream.raw()) })
    }

    pub fn elapsed_ms(&self, end: &CudaEvent) -> Result<f32> {
        let mut ms = 0.0f32;
        check(unsafe {
            ffi::barbatos_cuda_event_elapsed_ms(&mut ms, self.raw.as_ptr(), end.raw.as_ptr())
        })?;
        Ok(ms)
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        let _ = unsafe { ffi::barbatos_cuda_event_destroy(self.raw.as_ptr()) };
    }
}

/// RAII guard for CUDA Graph stream capture.
///
/// If dropped without calling [`StreamCaptureGuard::finish`], calls `barbatos_graph_end_capture`
/// (and destroys any resulting executable graph) so panics or early returns never leave the stream
/// permanently poisoned in capture mode.
pub struct StreamCaptureGuard<'a> {
    stream: &'a CudaStream,
    active: bool,
}

impl<'a> StreamCaptureGuard<'a> {
    pub fn begin(stream: &'a CudaStream) -> Result<Self> {
        CudaGraphExec::begin_capture(stream)?;
        Ok(Self {
            stream,
            active: true,
        })
    }

    pub fn finish(mut self) -> Result<CudaGraphExec> {
        self.active = false;
        CudaGraphExec::end_capture(self.stream)
    }
}

impl Drop for StreamCaptureGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            if crate::graph_rust::enabled() {
                if let Ok(raw) = unsafe { crate::graph_rust::end_capture(self.stream.raw()) } {
                    let _ = unsafe { crate::graph_rust::destroy(raw) };
                }
            } else {
                let mut raw: *mut c_void = std::ptr::null_mut();
                let rc = unsafe { ffi::barbatos_graph_end_capture(self.stream.raw(), &mut raw) };
                if rc == 0 && !raw.is_null() {
                    let _ = unsafe { ffi::barbatos_graph_destroy(raw) };
                }
            }
        }
    }
}

pub struct DeviceBuf {
    ptr: NonNull<c_void>,
    bytes: usize,
}

unsafe impl Send for DeviceBuf {}
unsafe impl Sync for DeviceBuf {}

impl DeviceBuf {
    pub fn alloc(bytes: usize) -> Result<Self> {
        if bytes == 0 {
            return Ok(Self {
                ptr: NonNull::dangling(),
                bytes: 0,
            });
        }
        let mut raw: *mut c_void = std::ptr::null_mut();
        check(unsafe { ffi::barbatos_cuda_malloc(&mut raw, bytes) })?;
        Ok(Self {
            ptr: NonNull::new(raw).ok_or_else(|| CudaError::Runtime {
                code: -1,
                message: "barbatos_cuda_malloc returned null".into(),
            })?,
            bytes,
        })
    }

    /// Zero-copy read-only `mmap` + Metal `newBufferWithBytesNoCopy` on macOS Apple Silicon.
    /// Returns `Ok(None)` on non-macOS targets or when the range is not page-aligned / mappable,
    /// allowing callers to fall back transparently to `DeviceBuf::alloc` + copy.
    #[cfg(target_os = "macos")]
    pub fn map_file_readonly(
        file: &std::fs::File,
        file_offset: u64,
        bytes: usize,
    ) -> Result<Option<Self>> {
        use std::os::unix::io::AsRawFd;
        if bytes == 0 {
            return Ok(None);
        }
        let mut raw: *mut c_void = std::ptr::null_mut();
        let rc = unsafe {
            ffi::barbatos_metal_mmap_file_buf(file.as_raw_fd(), file_offset, bytes, &mut raw)
        };
        if rc != 0 || raw.is_null() {
            return Ok(None);
        }
        Ok(Some(Self {
            ptr: NonNull::new(raw).unwrap(),
            bytes,
        }))
    }

    #[cfg(target_os = "macos")]
    pub fn map_expert_slab_readonly(
        file: &std::fs::File,
        file_offset: u64,
        n_expert: usize,
        blob_bytes: usize,
    ) -> Result<Option<Self>> {
        use std::os::unix::io::AsRawFd;
        let Some(total_bytes) = n_expert.checked_mul(blob_bytes) else {
            return Ok(None);
        };
        if total_bytes == 0 {
            return Ok(None);
        }
        let mut raw: *mut c_void = std::ptr::null_mut();
        let rc = unsafe {
            ffi::barbatos_metal_mmap_expert_slab(
                file.as_raw_fd(),
                file_offset,
                n_expert,
                blob_bytes,
                &mut raw,
            )
        };
        if rc != 0 || raw.is_null() {
            return Ok(None);
        }
        Ok(Some(Self {
            ptr: NonNull::new(raw).unwrap(),
            bytes: total_bytes,
        }))
    }

    #[cfg(not(target_os = "macos"))]
    pub fn map_expert_slab_readonly(
        _file: &std::fs::File,
        _file_offset: u64,
        _n_expert: usize,
        _blob_bytes: usize,
    ) -> Result<Option<Self>> {
        Ok(None)
    }

    #[cfg(not(target_os = "macos"))]
    pub fn map_file_readonly(
        _file: &std::fs::File,
        _file_offset: u64,
        _bytes: usize,
    ) -> Result<Option<Self>> {
        Ok(None)
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn as_ptr(&self) -> *const c_void {
        self.ptr.as_ptr() as *const c_void
    }

    pub fn as_mut_ptr(&mut self) -> *mut c_void {
        self.ptr.as_ptr()
    }

    pub fn device_addr(&self) -> u64 {
        self.ptr.as_ptr() as u64
    }

    pub fn zero_async(&mut self, stream: &CudaStream) -> Result<()> {
        if self.bytes == 0 {
            return Ok(());
        }
        check(unsafe {
            ffi::barbatos_cuda_memset_async(self.ptr.as_ptr(), 0, self.bytes, stream.raw())
        })
    }

    /// Asynchronously copies `src` into the start of this device buffer on `stream`.
    ///
    /// Note: `src` must remain valid until `stream` completes the transfer (e.g., via `stream.sync()`),
    /// or be backed by pinned memory whose lifetime outlives the asynchronous copy.
    pub fn copy_from_host_async(&mut self, src: &[u8], stream: &CudaStream) -> Result<()> {
        if src.len() > self.bytes {
            return Err(CudaError::SizeMismatch {
                expected: self.bytes,
                actual: src.len(),
            });
        }
        if src.is_empty() {
            return Ok(());
        }
        check(unsafe {
            ffi::barbatos_cuda_memcpy_h2d_async(
                self.ptr.as_ptr(),
                src.as_ptr() as *const c_void,
                src.len(),
                stream.raw(),
            )
        })
    }

    /// Asynchronously copies `dst.len()` bytes from the start of this device buffer into `dst` on `stream`.
    ///
    /// Note: `dst` must remain valid and not be read until `stream` completes the transfer.
    pub fn copy_to_host_async(&self, dst: &mut [u8], stream: &CudaStream) -> Result<()> {
        if dst.len() > self.bytes {
            return Err(CudaError::SizeMismatch {
                expected: self.bytes,
                actual: dst.len(),
            });
        }
        if dst.is_empty() {
            return Ok(());
        }
        check(unsafe {
            ffi::barbatos_cuda_memcpy_d2h_async(
                dst.as_mut_ptr() as *mut c_void,
                self.ptr.as_ptr() as *const c_void,
                dst.len(),
                stream.raw(),
            )
        })
    }

    /// Asynchronously copies `dst.len()` bytes starting at `byte_offset` from this device buffer into `dst`.
    ///
    /// Note: `dst` must remain valid and not be read until `stream` completes the transfer.
    pub fn copy_range_to_host_async(
        &self,
        byte_offset: usize,
        dst: &mut [u8],
        stream: &CudaStream,
    ) -> Result<()> {
        let end = byte_offset
            .checked_add(dst.len())
            .ok_or(CudaError::SizeMismatch {
                expected: self.bytes,
                actual: usize::MAX,
            })?;
        if end > self.bytes {
            return Err(CudaError::SizeMismatch {
                expected: self.bytes,
                actual: end,
            });
        }
        if dst.is_empty() {
            return Ok(());
        }
        check(unsafe {
            ffi::barbatos_cuda_memcpy_d2h_async(
                dst.as_mut_ptr() as *mut c_void,
                self.ptr.as_ptr().add(byte_offset) as *const c_void,
                dst.len(),
                stream.raw(),
            )
        })
    }

    pub fn copy_from_device_async(&mut self, src: &DeviceBuf, stream: &CudaStream) -> Result<()> {
        if src.bytes > self.bytes {
            return Err(CudaError::SizeMismatch {
                expected: self.bytes,
                actual: src.bytes,
            });
        }
        if src.bytes == 0 {
            return Ok(());
        }
        check(unsafe {
            ffi::barbatos_cuda_memcpy_d2d_async(
                self.ptr.as_ptr(),
                src.ptr.as_ptr() as *const c_void,
                src.bytes,
                stream.raw(),
            )
        })
    }

    pub fn copy_range_h2d_async(
        &mut self,
        dst_off: usize,
        src: &[u8],
        stream: &CudaStream,
    ) -> Result<()> {
        let end = dst_off
            .checked_add(src.len())
            .ok_or(CudaError::SizeMismatch {
                expected: self.bytes,
                actual: usize::MAX,
            })?;
        if end > self.bytes || dst_off > isize::MAX as usize {
            return Err(CudaError::SizeMismatch {
                expected: self.bytes,
                actual: end,
            });
        }
        if src.is_empty() {
            return Ok(());
        }
        check(unsafe {
            ffi::barbatos_cuda_memcpy_h2d_async(
                (self.ptr.as_ptr() as *mut u8).add(dst_off) as *mut c_void,
                src.as_ptr() as *const c_void,
                src.len(),
                stream.raw(),
            )
        })
    }

    pub fn copy_range_d2h_async(
        &self,
        src_off: usize,
        dst: &mut [u8],
        stream: &CudaStream,
    ) -> Result<()> {
        let end = src_off
            .checked_add(dst.len())
            .ok_or(CudaError::SizeMismatch {
                expected: self.bytes,
                actual: usize::MAX,
            })?;
        if end > self.bytes || src_off > isize::MAX as usize {
            return Err(CudaError::SizeMismatch {
                expected: self.bytes,
                actual: end,
            });
        }
        if dst.is_empty() {
            return Ok(());
        }
        check(unsafe {
            ffi::barbatos_cuda_memcpy_d2h_async(
                dst.as_mut_ptr() as *mut c_void,
                (self.ptr.as_ptr() as *const u8).add(src_off) as *const c_void,
                dst.len(),
                stream.raw(),
            )
        })
    }

    pub fn copy_within_d2d_async(
        &mut self,
        dst_off: usize,
        src_off: usize,
        bytes: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let dst_end = dst_off.checked_add(bytes).ok_or(CudaError::SizeMismatch {
            expected: self.bytes,
            actual: usize::MAX,
        })?;
        let src_end = src_off.checked_add(bytes).ok_or(CudaError::SizeMismatch {
            expected: self.bytes,
            actual: usize::MAX,
        })?;
        if dst_end > self.bytes
            || src_end > self.bytes
            || dst_off > isize::MAX as usize
            || src_off > isize::MAX as usize
        {
            return Err(CudaError::SizeMismatch {
                expected: self.bytes,
                actual: dst_end.max(src_end),
            });
        }
        if bytes == 0 {
            return Ok(());
        }
        if dst_off < src_end && src_off < dst_end {
            return Err(CudaError::Runtime {
                code: -1,
                message: format!(
                    "copy_within_d2d_async ranges overlap: dst=[{dst_off}..{dst_end}), src=[{src_off}..{src_end})"
                ),
            });
        }
        check(unsafe {
            ffi::barbatos_cuda_memcpy_d2d_async(
                (self.ptr.as_ptr() as *mut u8).add(dst_off) as *mut c_void,
                (self.ptr.as_ptr() as *const u8).add(src_off) as *const c_void,
                bytes,
                stream.raw(),
            )
        })
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        if self.bytes > 0 {
            let _ = unsafe { ffi::barbatos_cuda_free(self.ptr.as_ptr()) };
        }
    }
}

pub struct PinnedBuf {
    ptr: NonNull<u8>,
    bytes: usize,
}

unsafe impl Send for PinnedBuf {}
unsafe impl Sync for PinnedBuf {}

impl PinnedBuf {
    pub fn alloc(bytes: usize) -> Result<Self> {
        if bytes == 0 {
            return Ok(Self {
                ptr: NonNull::dangling(),
                bytes: 0,
            });
        }
        let mut raw: *mut c_void = std::ptr::null_mut();
        check(unsafe { ffi::barbatos_cuda_malloc_pinned(&mut raw, bytes) })?;
        Ok(Self {
            ptr: NonNull::new(raw as *mut u8).ok_or_else(|| CudaError::Runtime {
                code: -1,
                message: "barbatos_cuda_malloc_pinned returned null".into(),
            })?,
            bytes,
        })
    }

    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.bytes) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.bytes) }
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for PinnedBuf {
    fn drop(&mut self) {
        if self.bytes > 0 {
            let _ = unsafe { ffi::barbatos_cuda_free_pinned(self.ptr.as_ptr() as *mut c_void) };
        }
    }
}

pub fn vec_add_f32(
    a: &DeviceBuf,
    b: &DeviceBuf,
    out: &mut DeviceBuf,
    n: usize,
    stream: &CudaStream,
) -> Result<()> {
    let n_i32 = i32::try_from(n).map_err(|_| CudaError::Runtime {
        code: -1,
        message: format!("vec_add_f32 element count {n} exceeds i32::MAX"),
    })?;
    let req_bytes = n
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or(CudaError::SizeMismatch {
            expected: usize::MAX,
            actual: a.bytes().min(b.bytes()).min(out.bytes()),
        })?;
    if a.bytes() < req_bytes {
        return Err(CudaError::SizeMismatch {
            expected: req_bytes,
            actual: a.bytes(),
        });
    }
    if b.bytes() < req_bytes {
        return Err(CudaError::SizeMismatch {
            expected: req_bytes,
            actual: b.bytes(),
        });
    }
    if out.bytes() < req_bytes {
        return Err(CudaError::SizeMismatch {
            expected: req_bytes,
            actual: out.bytes(),
        });
    }
    if n == 0 {
        return Ok(());
    }
    check(unsafe {
        ffi::barbatos_cuda_vec_add_f32(
            a.as_ptr() as *const f32,
            b.as_ptr() as *const f32,
            out.as_mut_ptr() as *mut f32,
            n_i32,
            stream.raw(),
        )
    })
}

#[cfg(feature = "inkling2")]
pub fn residual_compact_page(
    fp8_page_pool: &DeviceBuf,
    src_fp8_page_id: u32,
    res2_page_pool: &mut DeviceBuf,
    dst_res2_page_id: u32,
    stream: &CudaStream,
) -> Result<()> {
    let fp8_req = (src_fp8_page_id as usize)
        .checked_add(1)
        .and_then(|p| p.checked_mul(BARBATOS_FP8_PAGE_BYTES))
        .ok_or(CudaError::SizeMismatch {
            expected: usize::MAX,
            actual: fp8_page_pool.bytes(),
        })?;
    if fp8_page_pool.bytes() < fp8_req {
        return Err(CudaError::SizeMismatch {
            expected: fp8_req,
            actual: fp8_page_pool.bytes(),
        });
    }
    let res2_req = (dst_res2_page_id as usize)
        .checked_add(1)
        .and_then(|p| p.checked_mul(BARBATOS_RES2_PAGE_BYTES))
        .ok_or(CudaError::SizeMismatch {
            expected: usize::MAX,
            actual: res2_page_pool.bytes(),
        })?;
    if res2_page_pool.bytes() < res2_req {
        return Err(CudaError::SizeMismatch {
            expected: res2_req,
            actual: res2_page_pool.bytes(),
        });
    }
    check(unsafe {
        ffi::barbatos_residual_compact_page(
            fp8_page_pool.as_ptr() as *const u8,
            src_fp8_page_id,
            res2_page_pool.as_mut_ptr() as *mut u8,
            dst_res2_page_id,
            stream.raw(),
        )
    })
}

/// Refcounted physical GPU memory chunk allocated via CUDA VMM (`cuMemCreate`).
///
/// Wrapped in `Arc<VmmPhysicalChunk>` so multiple `VmmBuf` virtual address ranges
/// can share the exact same physical 2 MiB GPU page with hardware-enforced Copy-on-Write
/// (`Arc::strong_count > 1`). Automatically releases the physical allocation when the
/// last mapping drops.
#[derive(Debug)]
pub struct VmmPhysicalChunk {
    handle: u64,
    bytes: usize,
}

impl VmmPhysicalChunk {
    pub fn alloc(device_id: i32, chunk_bytes: usize) -> Result<std::sync::Arc<Self>> {
        let mut handle = 0u64;
        check(unsafe { ffi::barbatos_vmm_alloc_chunk(device_id, chunk_bytes, &mut handle) })?;
        Ok(std::sync::Arc::new(Self {
            handle,
            bytes: chunk_bytes,
        }))
    }

    #[inline]
    pub fn handle(&self) -> u64 {
        self.handle
    }

    #[inline]
    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for VmmPhysicalChunk {
    fn drop(&mut self) {
        if self.handle != 0 {
            let _ = unsafe { ffi::barbatos_vmm_release_chunk(self.handle) };
        }
    }
}

/// Dynamically-mapped CUDA Virtual Memory buffer with Copy-on-Write page sharing (MOD-302 Wave D).
///
/// Reserves a contiguous virtual address range of `reserved_bytes` at creation (`0` physical VRAM)
/// and maps 2 MiB physical chunks (`VmmPhysicalChunk`) on demand as `ensure_writable_range` is called.
/// Because the virtual base address `va` is immutable for the buffer's lifetime, all GPU kernels
/// and captured CUDA Graphs see a standard contiguous device pointer.
pub struct VmmBuf {
    va: u64,
    reserved_bytes: usize,
    logical_bytes: usize,
    chunk_bytes: usize,
    device_id: i32,
    mapped: Vec<Option<std::sync::Arc<VmmPhysicalChunk>>>,
    writable: Vec<bool>,
    cow_splits: u64,
}

unsafe impl Send for VmmBuf {}
unsafe impl Sync for VmmBuf {}

impl VmmBuf {
    /// Query hardware VMM allocation granularity (typically 2 MiB on NVIDIA GPUs).
    pub fn granularity(device_id: i32) -> Result<usize> {
        let mut gran = 0usize;
        check(unsafe { ffi::barbatos_vmm_granularity(device_id, &mut gran) })?;
        if gran == 0 {
            return Err(CudaError::Runtime {
                code: -1,
                message: "CUDA VMM returned zero granularity".into(),
            });
        }
        Ok(gran)
    }

    /// Reserve a contiguous virtual address range of at least `logical_bytes` with 0 physical VRAM.
    pub fn reserve(logical_bytes: usize) -> Result<Self> {
        let device_id = active_device_id();
        let gran = Self::granularity(device_id)?;
        let n_chunks = logical_bytes.div_ceil(gran).max(1);
        let reserved_bytes = n_chunks * gran;
        let mut va = 0u64;
        check(unsafe { ffi::barbatos_vmm_reserve(reserved_bytes, gran, &mut va) })?;
        Ok(Self {
            va,
            reserved_bytes,
            logical_bytes,
            chunk_bytes: gran,
            device_id,
            mapped: vec![None; n_chunks],
            writable: vec![false; n_chunks],
            cow_splits: 0,
        })
    }

    #[inline]
    pub fn as_ptr(&self) -> *const c_void {
        self.va as *const c_void
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut c_void {
        self.va as *mut c_void
    }

    #[inline]
    pub fn bytes(&self) -> usize {
        self.logical_bytes
    }

    #[inline]
    pub fn chunk_bytes(&self) -> usize {
        self.chunk_bytes
    }

    #[inline]
    pub fn num_chunks(&self) -> usize {
        self.mapped.len()
    }

    #[inline]
    pub fn mapped_physical_bytes(&self) -> usize {
        self.mapped.iter().filter(|c| c.is_some()).count() * self.chunk_bytes
    }

    #[inline]
    pub fn shared_chunk_count(&self) -> usize {
        self.mapped
            .iter()
            .filter_map(|c| c.as_ref())
            .filter(|arc| std::sync::Arc::strong_count(arc) > 1)
            .count()
    }

    #[inline]
    pub fn cow_splits(&self) -> u64 {
        self.cow_splits
    }

    /// Ensure every chunk overlapping `[byte_start, byte_end)` is mapped AND privately writable.
    ///
    /// - Unmapped chunks are allocated on demand and zeroed async.
    /// - Shared CoW chunks (`Arc::strong_count > 1`) are transparently split: a fresh private
    ///   physical chunk is allocated, existing bytes before `byte_start` (when `preserve_prefix`
    ///   is true) are copied D2D via a temporary staging VA, and the new chunk is mapped RW at
    ///   the exact same virtual offset.
    /// - Private read-only chunks (`strong_count == 1 && !writable`) are upgraded to RW in-place.
    pub fn ensure_writable_range(
        &mut self,
        byte_start: usize,
        byte_end: usize,
        preserve_prefix: bool,
        stream: &CudaStream,
    ) -> Result<usize> {
        let clamped_end = byte_end.min(self.reserved_bytes);
        if clamped_end <= byte_start {
            return Ok(0);
        }
        let first_chunk = byte_start / self.chunk_bytes;
        let last_chunk = (clamped_end - 1) / self.chunk_bytes;
        let mut newly_mapped_bytes = 0usize;

        for ci in first_chunk..=last_chunk {
            if ci >= self.mapped.len() {
                break;
            }
            let offset = ci * self.chunk_bytes;
            match self.mapped[ci].as_ref() {
                None => {
                    let chunk = VmmPhysicalChunk::alloc(self.device_id, self.chunk_bytes)?;
                    check(unsafe {
                        ffi::barbatos_vmm_map(
                            self.va,
                            offset,
                            self.chunk_bytes,
                            chunk.handle(),
                            self.device_id,
                            0,
                        )
                    })?;
                    // Record the live MMU mapping before any stream op so a later error can never
                    // leave `self.mapped[ci]` out of sync with the CUDA virtual address table.
                    self.mapped[ci] = Some(chunk);
                    self.writable[ci] = true;
                    newly_mapped_bytes += self.chunk_bytes;
                    check(unsafe {
                        ffi::barbatos_cuda_memset_async(
                            (self.va + offset as u64) as *mut c_void,
                            0,
                            self.chunk_bytes,
                            stream.raw(),
                        )
                    })?;
                }
                Some(existing) if std::sync::Arc::strong_count(existing) > 1 => {
                    // Hardware Copy-on-Write split!
                    let new_chunk = VmmPhysicalChunk::alloc(self.device_id, self.chunk_bytes)?;
                    let copy_bytes = if preserve_prefix { self.chunk_bytes } else { 0 };
                    if copy_bytes > 0 {
                        // Reserve a transient VA to D2D-copy the prefix from the shared chunk
                        // before unmapping the shared chunk at `self.va + offset`.
                        let mut tmp_va = 0u64;
                        check(unsafe {
                            ffi::barbatos_vmm_reserve(
                                self.chunk_bytes,
                                self.chunk_bytes,
                                &mut tmp_va,
                            )
                        })?;
                        let map_res = unsafe {
                            ffi::barbatos_vmm_map(
                                tmp_va,
                                0,
                                self.chunk_bytes,
                                new_chunk.handle(),
                                self.device_id,
                                0,
                            )
                        };
                        if map_res != 0 {
                            let _ = unsafe { ffi::barbatos_vmm_free_va(tmp_va, self.chunk_bytes) };
                            check(map_res)?;
                        }
                        let copy_res = unsafe {
                            ffi::barbatos_cuda_memcpy_d2d_async(
                                tmp_va as *mut c_void,
                                (self.va + offset as u64) as *const c_void,
                                copy_bytes,
                                stream.raw(),
                            )
                        };
                        let sync_res = stream.sync();
                        let _ = unsafe { ffi::barbatos_vmm_unmap(tmp_va, 0, self.chunk_bytes) };
                        let _ = unsafe { ffi::barbatos_vmm_free_va(tmp_va, self.chunk_bytes) };
                        check(copy_res)?;
                        sync_res?;
                    } else {
                        // Overwriting from start of chunk: synchronize before remapping VA.
                        stream.sync()?;
                    }
                    check(unsafe { ffi::barbatos_vmm_unmap(self.va, offset, self.chunk_bytes) })?;
                    // Immediately mirror the unmap so a failed remap or memset never leaves a
                    // stale chunk handle pretending this VA slice is still mapped.
                    self.mapped[ci] = None;
                    self.writable[ci] = false;
                    check(unsafe {
                        ffi::barbatos_vmm_map(
                            self.va,
                            offset,
                            self.chunk_bytes,
                            new_chunk.handle(),
                            self.device_id,
                            0,
                        )
                    })?;
                    self.mapped[ci] = Some(new_chunk);
                    self.writable[ci] = true;
                    self.cow_splits += 1;
                    newly_mapped_bytes += self.chunk_bytes;
                    if copy_bytes == 0 {
                        check(unsafe {
                            ffi::barbatos_cuda_memset_async(
                                (self.va + offset as u64) as *mut c_void,
                                0,
                                self.chunk_bytes,
                                stream.raw(),
                            )
                        })?;
                    }
                }
                Some(_) if !self.writable[ci] => {
                    check(unsafe {
                        ffi::barbatos_vmm_set_access(
                            self.va,
                            offset,
                            self.chunk_bytes,
                            self.device_id,
                            0,
                        )
                    })?;
                    self.writable[ci] = true;
                }
                Some(_) => {}
            }
        }
        Ok(newly_mapped_bytes)
    }

    /// Export physical chunk `chunk_idx` as an immutable Read-Only CoW `Arc<VmmPhysicalChunk>`.
    ///
    /// Marks `self`'s mapping at `chunk_idx` hardware `PROT_READ` (`writable = false`) so any
    /// subsequent write on `self` will trigger a Copy-on-Write split (`Arc::strong_count > 1`)
    /// rather than mutating the shared physical page.
    ///
    /// Caller MUST ensure all in-flight GPU writes to `self` have completed (`stream.sync()`)
    /// before calling this method.
    pub fn export_chunk_ro(
        &mut self,
        chunk_idx: usize,
    ) -> Result<Option<std::sync::Arc<VmmPhysicalChunk>>> {
        if chunk_idx >= self.mapped.len() {
            return Ok(None);
        }
        let Some(chunk) = self.mapped[chunk_idx].as_ref().cloned() else {
            return Ok(None);
        };
        if self.writable[chunk_idx] {
            let offset = chunk_idx * self.chunk_bytes;
            check(unsafe {
                ffi::barbatos_vmm_set_access(self.va, offset, self.chunk_bytes, self.device_id, 1)
            })?;
            self.writable[chunk_idx] = false;
        }
        Ok(Some(chunk))
    }

    /// Map an externally held `Arc<VmmPhysicalChunk>` at `chunk_idx` as Read-Only CoW (`PROT_READ`).
    ///
    /// Unmaps any previously mapped chunk at `chunk_idx` (or skips the remap entirely when `self`
    /// already maps the exact same `VmmPhysicalChunk` allocation). Caller MUST ensure no in-flight
    /// GPU kernel is accessing `self` at `chunk_idx` (`stream.sync()`) before calling.
    pub fn map_shared_chunk_ro(
        &mut self,
        chunk_idx: usize,
        chunk: std::sync::Arc<VmmPhysicalChunk>,
    ) -> Result<bool> {
        if chunk_idx >= self.mapped.len() || chunk.bytes() != self.chunk_bytes {
            return Ok(false);
        }
        let offset = chunk_idx * self.chunk_bytes;
        if let Some(existing) = self.mapped[chunk_idx].as_ref() {
            if std::sync::Arc::ptr_eq(existing, &chunk) {
                if self.writable[chunk_idx] {
                    check(unsafe {
                        ffi::barbatos_vmm_set_access(
                            self.va,
                            offset,
                            self.chunk_bytes,
                            self.device_id,
                            1,
                        )
                    })?;
                    self.writable[chunk_idx] = false;
                }
                return Ok(true);
            }
            check(unsafe { ffi::barbatos_vmm_unmap(self.va, offset, self.chunk_bytes) })?;
            self.mapped[chunk_idx] = None;
            self.writable[chunk_idx] = false;
        }
        check(unsafe {
            ffi::barbatos_vmm_map(
                self.va,
                offset,
                self.chunk_bytes,
                chunk.handle(),
                self.device_id,
                1,
            )
        })?;
        self.mapped[chunk_idx] = Some(chunk);
        self.writable[chunk_idx] = false;
        Ok(true)
    }

    /// Share physical chunk `chunk_idx` zero-copy from `src` into `self` as Read-Only CoW.
    ///
    /// Both `src` and `self` point to the exact same `Arc<VmmPhysicalChunk>` with hardware
    /// `PROT_READ`, consuming 0 extra physical VRAM and 0 D2D copy bytes!
    pub fn share_chunk_from(&mut self, chunk_idx: usize, src: &mut VmmBuf) -> Result<bool> {
        if chunk_idx >= self.mapped.len()
            || chunk_idx >= src.mapped.len()
            || self.chunk_bytes != src.chunk_bytes
        {
            return Ok(false);
        }
        let Some(src_chunk) = src.export_chunk_ro(chunk_idx)? else {
            return Ok(false);
        };
        self.map_shared_chunk_ro(chunk_idx, src_chunk)
    }

    /// Return true iff every VMM chunk overlapping `[byte_offset, byte_offset + len)` is mapped.
    pub fn is_range_mapped(&self, byte_offset: usize, len: usize) -> bool {
        if len == 0 {
            return true;
        }
        let Some(end) = byte_offset.checked_add(len) else {
            return false;
        };
        if end > self.logical_bytes {
            return false;
        }
        let first_chunk = byte_offset / self.chunk_bytes;
        let last_chunk = (end - 1) / self.chunk_bytes;
        (first_chunk..=last_chunk).all(|ci| ci < self.mapped.len() && self.mapped[ci].is_some())
    }

    /// Asynchronously copy `[byte_offset, byte_offset + dst.len())` to host memory.
    /// Any unmapped VMM chunks in the requested range are zero-filled on the host so callers
    /// (e.g. KV dumps or neural-pulse telemetry) never fault on unmapped virtual addresses.
    pub fn copy_range_to_host_async(
        &self,
        byte_offset: usize,
        dst: &mut [u8],
        stream: &CudaStream,
    ) -> Result<()> {
        let end = byte_offset
            .checked_add(dst.len())
            .ok_or(CudaError::SizeMismatch {
                expected: self.logical_bytes,
                actual: usize::MAX,
            })?;
        if end > self.logical_bytes {
            return Err(CudaError::SizeMismatch {
                expected: self.logical_bytes,
                actual: end,
            });
        }
        if dst.is_empty() {
            return Ok(());
        }
        let mut cur = byte_offset;
        let mut dst_off = 0usize;
        while cur < end {
            let ci = cur / self.chunk_bytes;
            let chunk_end = ((ci + 1) * self.chunk_bytes).min(end);
            let seg_len = chunk_end - cur;
            if ci < self.mapped.len() && self.mapped[ci].is_some() {
                check(unsafe {
                    ffi::barbatos_cuda_memcpy_d2h_async(
                        dst[dst_off..dst_off + seg_len].as_mut_ptr() as *mut c_void,
                        (self.va + cur as u64) as *const c_void,
                        seg_len,
                        stream.raw(),
                    )
                })?;
            } else {
                dst[dst_off..dst_off + seg_len].fill(0);
            }
            cur = chunk_end;
            dst_off += seg_len;
        }
        Ok(())
    }

    /// Asynchronously copy `dst.len()` bytes starting at offset 0 to host memory.
    pub fn copy_to_host_async(&self, dst: &mut [u8], stream: &CudaStream) -> Result<()> {
        self.copy_range_to_host_async(0, dst, stream)
    }

    /// Unmap and release physical chunks `start_chunk..num_chunks`, reclaiming physical VRAM.
    pub fn unmap_from_chunk(&mut self, start_chunk: usize) -> usize {
        self.unmap_chunks(start_chunk, self.mapped.len())
    }

    /// Unmap and release physical chunks `start_chunk..end_chunk`. Returns the bytes freed.
    ///
    /// Caller MUST ensure no in-flight GPU work uses them (`stream.sync()`) before calling.
    pub fn unmap_chunks(&mut self, start_chunk: usize, end_chunk: usize) -> usize {
        let mut freed = 0usize;
        for ci in start_chunk..end_chunk.min(self.mapped.len()) {
            if self.mapped[ci].is_some() {
                let offset = ci * self.chunk_bytes;
                let _ = unsafe { ffi::barbatos_vmm_unmap(self.va, offset, self.chunk_bytes) };
                self.mapped[ci] = None;
                self.writable[ci] = false;
                freed += self.chunk_bytes;
            }
        }
        freed
    }
}

impl Drop for VmmBuf {
    fn drop(&mut self) {
        self.unmap_from_chunk(0);
        if self.va != 0 && self.reserved_bytes > 0 {
            let _ = unsafe { ffi::barbatos_vmm_free_va(self.va, self.reserved_bytes) };
        }
    }
}

#[cfg(all(test, feature = "cpu-stub"))]
mod cpu_stub_tests {
    use super::*;

    #[test]
    fn cpu_stub_reports_no_devices_and_returns_errors_without_panicking() {
        assert_eq!(device_count().unwrap(), 0);
        assert!(init_device(0).is_err());
        assert!(mem_info(0).is_err());
        assert!(CudaStream::new().is_err());
        assert!(CudaEvent::new().is_err());
        assert!(CudaEvent::new_notiming().is_err());
        assert!(DeviceBuf::alloc(64).is_err());
        assert!(PinnedBuf::alloc(64).is_err());
        assert!(VmmBuf::granularity(0).is_err());
    }
}
