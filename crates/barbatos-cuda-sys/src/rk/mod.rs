//! Rust GPU kernels (`rust-kernels/`), loaded from an embedded cubin and launched through the
//! CUDA driver API.
//!
//! Function names, arguments and return codes match the C ABI in [`crate::ffi`], so a call site
//! switches implementation by changing its path. The CUDA runtime and driver APIs share the
//! primary context, streams and graph capture, so both versions can run in one stream.

pub mod glimmer;
pub mod glimmer_cublaslt;
pub mod glimmer_dflash2;
pub mod glimmer_fa2;
pub mod switch;

use std::ffi::{c_char, c_int, c_uint, c_void, CString};
use std::sync::OnceLock;

static CUBIN: &[u8] = include_bytes!(env!("BARBATOS_RK_CUBIN"));

const PROGRAMMATIC_STREAM_SERIALIZATION: c_uint = 6;

/// `CUlaunchAttribute`: the value is a 64-byte, 8-aligned union.
#[repr(C)]
struct LaunchAttribute {
    id: c_uint,
    _pad: c_uint,
    value: [u64; 8],
}

/// `CUlaunchConfig`
#[repr(C)]
struct LaunchConfig {
    grid: [c_uint; 3],
    block: [c_uint; 3],
    shared_mem_bytes: c_uint,
    stream: *mut c_void,
    attrs: *mut LaunchAttribute,
    num_attrs: c_uint,
}

#[link(name = "cuda")]
extern "C" {
    fn cuModuleLoadData(module: *mut *mut c_void, image: *const c_void) -> c_int;
    fn cuModuleGetFunction(f: *mut *mut c_void, module: *mut c_void, name: *const c_char) -> c_int;
    fn cuLaunchKernelEx(
        config: *const LaunchConfig,
        f: *mut c_void,
        params: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> c_int;
}

/// A resolved kernel handle.
#[derive(Clone, Copy)]
struct Function(*mut c_void);
// SAFETY: CUfunction handles are immutable and usable from any thread bound to the context.
unsafe impl Send for Function {}
unsafe impl Sync for Function {}

struct Module(*mut c_void);
// SAFETY: as above. The module is never unloaded.
unsafe impl Send for Module {}
unsafe impl Sync for Module {}

fn module() -> Result<&'static Module, i32> {
    static MODULE: OnceLock<Result<Module, i32>> = OnceLock::new();
    MODULE
        .get_or_init(|| {
            let mut m = std::ptr::null_mut();
            // SAFETY: CUBIN is a complete ELF image; the driver copies what it needs.
            match unsafe { cuModuleLoadData(&mut m, CUBIN.as_ptr().cast()) } {
                0 => Ok(Module(m)),
                e => Err(e),
            }
        })
        .as_ref()
        .map_err(|e| *e)
}

/// One kernel in the embedded module, resolved on first use.
pub(crate) struct Kernel {
    name: &'static str,
    early_start: bool,
    f: OnceLock<Result<Function, i32>>,
}

impl Kernel {
    /// A kernel its C++ version launches through `barbatos_launch_pdl`: it may start while its
    /// producer drains, and calls `pdl_wait` before touching dependent memory.
    pub(crate) const fn new(name: &'static str) -> Self {
        Self {
            name,
            early_start: true,
            f: OnceLock::new(),
        }
    }

    /// A kernel its C++ version launches with `<<<>>>`, strictly after its producer. These load
    /// inputs through the non-coherent cache, which is only safe if nothing is still being written
    /// when the kernel starts. `pdl_wait` alone does not make that safe.
    pub(crate) const fn serial(name: &'static str) -> Self {
        Self {
            name,
            early_start: false,
            f: OnceLock::new(),
        }
    }

    fn resolve(&self) -> Result<Function, i32> {
        *self.f.get_or_init(|| {
            let m = module()?;
            let name = CString::new(self.name).expect("kernel names contain no NUL");
            let mut f = std::ptr::null_mut();
            // SAFETY: `m` is a live module and `name` is NUL-terminated.
            match unsafe { cuModuleGetFunction(&mut f, m.0, name.as_ptr()) } {
                0 => Ok(Function(f)),
                e => Err(e),
            }
        })
    }

    /// Launches the kernel. `BARBATOS_DISABLE_PDL` turns every launch into a serial one.
    ///
    /// # Safety
    /// `params` must point to values matching the kernel signature in order, size and type, and
    /// every device pointer among them must satisfy the kernel's contract.
    pub(crate) unsafe fn launch(
        &self,
        grid: [u32; 3],
        block: u32,
        shared_mem_bytes: usize,
        stream: *mut c_void,
        params: &mut [*mut c_void],
    ) -> i32 {
        let f = match self.resolve() {
            Ok(f) => f,
            Err(e) => return e,
        };
        let mut attr = LaunchAttribute {
            id: PROGRAMMATIC_STREAM_SERIALIZATION,
            _pad: 0,
            value: [1, 0, 0, 0, 0, 0, 0, 0],
        };
        let config = LaunchConfig {
            grid,
            block: [block, 1, 1],
            shared_mem_bytes: shared_mem_bytes as c_uint,
            stream,
            attrs: &mut attr,
            num_attrs: (self.early_start && pdl_enabled()) as c_uint,
        };
        unsafe { cuLaunchKernelEx(&config, f.0, params.as_mut_ptr(), std::ptr::null_mut()) }
    }
}

fn pdl_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !std::env::var("BARBATOS_DISABLE_PDL").is_ok_and(|v| !v.is_empty() && !v.starts_with('0'))
    })
}

/// Launches a [`Kernel`] with each argument passed by address.
macro_rules! launch {
    ($kernel:ident, $grid:expr, $block:expr, $smem:expr, $stream:expr, $($arg:expr),+ $(,)?) => {
        launch!(@bind $kernel, $grid, $block, $smem, $stream, [] $($arg,)+)
    };
    (@bind $kernel:ident, $grid:expr, $block:expr, $smem:expr, $stream:expr, [$($b:ident)*]
     $head:expr, $($tail:expr,)*) => {{
        let mut p = $head;
        launch!(@bind $kernel, $grid, $block, $smem, $stream, [$($b)* p] $($tail,)*)
    }};
    (@bind $kernel:ident, $grid:expr, $block:expr, $smem:expr, $stream:expr, [$($b:ident)*]) => {
        $kernel.launch($grid, $block, $smem, $stream, &mut [$((&raw mut $b).cast::<c_void>()),*])
    };
}
pub(crate) use launch;

/// Loads the module and resolves every kernel. Call once after device init and before any graph
/// capture, so a bad cubin fails at startup.
pub fn preload() -> Result<usize, (&'static str, i32)> {
    let direct = [glimmer::ALL, glimmer_cublaslt::ALL, glimmer_dflash2::ALL].concat();
    for k in &direct {
        k.resolve().map_err(|e| (k.name, e))?;
    }
    Ok(direct.len() + glimmer_fa2::preload()?)
}
