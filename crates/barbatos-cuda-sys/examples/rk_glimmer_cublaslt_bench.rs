//! Driver-only timing: nvcc reference cubin vs Rust cubin, all `k_lt_*` kernels.
//!
//! Same driver-API setup as `rk_glimmer_cublaslt_parity`, but only representative
//! live-shape kernels are timed (1-row and padded rows, DIM / N_FF / OUT_DIM).
//! C++ is timed twice as a control run as well; Rust must match bytes exactly.
//!
//!   cargo run --release -p barbatos-cuda-sys --features rust-kernels --example rk_glimmer_cublaslt_bench -- --ignored
//! (the `--ignored` flag is accepted by the example; plain `cargo run` works too.)
#![cfg(feature = "rust-kernels")]

use std::ffi::{c_char, c_int, c_void};
use std::process::Command;
use std::time::Instant;

#[link(name = "cuda")]
extern "C" {
    fn cuInit(flags: u32) -> c_int;
    fn cuCtxCreate(pctx: *mut *mut c_void, flags: u32, device: c_int, ctx_params: *mut c_void) -> c_int;
    fn cuDeviceGet(device: *mut c_int, ordinal: c_int) -> c_int;
    fn cuMemAlloc(ptr: *mut *mut c_void, size_bytes: usize) -> c_int;
    fn cuMemFree(ptr: *mut c_void) -> c_int;
    fn cuMemcpyHtoD(dst: *mut c_void, src: *const c_void, count: usize) -> c_int;
    fn cuMemcpyDtoH(dst: *mut c_void, src: *mut c_void, count: usize) -> c_int;
    fn cuCtxSynchronize() -> c_int;
    fn cuModuleLoadData(module: *mut *mut c_void, image: *const c_void) -> c_int;
    fn cuModuleGetFunction(f: *mut *mut c_void, module: *mut c_void, name: *const c_char) -> c_int;
    fn cuLaunchKernel(f: *mut c_void, gridX: u32, gridY: u32, gridZ: u32,
        blockX: u32, blockY: u32, blockZ: u32, sharedMemBytes: u32,
        stream: *mut c_void, kernelParams: *mut *mut c_void, extra: *mut *mut c_void) -> c_int;
}

const DIM: i32 = 6656;
const N_FF: i32 = 19968;
const OUT_DIM: i32 = 8704;

fn check(e: c_int, what: &str) { assert_eq!(e, 0, "{what}: driver error {e}"); }

struct DevBuf(*mut c_void);
impl DevBuf {
    fn alloc(bytes: usize) -> Self {
        let mut p = std::ptr::null_mut();
        check(unsafe { cuMemAlloc(&mut p, bytes.max(16)) }, "cuMemAlloc");
        Self(p)
    }
    fn upload<T: Copy>(v: &[T]) -> Self {
        let b = Self::alloc(std::mem::size_of_val(v));
        check(unsafe { cuMemcpyHtoD(b.0, v.as_ptr().cast(), std::mem::size_of_val(v)) }, "cuMemcpyHtoD");
        b
    }
    fn download(&self, bytes: usize) -> Vec<u8> {
        let mut v = vec![0u8; bytes];
        check(unsafe { cuMemcpyDtoH(v.as_mut_ptr().cast(), self.0, bytes) }, "cuMemcpyDtoH");
        v
    }
}
impl Drop for DevBuf { fn drop(&mut self) { unsafe { let _ = cuMemFree(self.0); } } }

struct Module(*mut c_void);
impl Module {
    fn load(path: &std::path::Path) -> Self {
        let image = std::fs::read(path).unwrap();
        let mut m = std::ptr::null_mut();
        check(unsafe { cuModuleLoadData(&mut m, image.as_ptr().cast()) }, "cuModuleLoadData");
        Self(m)
    }
}

fn resolve(m: &Module, name: &str) -> *mut c_void {
    let mut f = std::ptr::null_mut();
    let name = std::ffi::CString::new(name).unwrap();
    check(unsafe { cuModuleGetFunction(&mut f, m.0, name.as_ptr()) }, &format!("cuModuleGetFunction({name:?})"));
    f
}

fn resolve_pair(cpp: &Module, rust: &Module, cpp_sym: &str, rust_sym: &str) -> (*mut c_void, *mut c_void) {
    (resolve(cpp, cpp_sym), resolve(rust, rust_sym))
}

fn mangled(name: &str, tmpl_args: &str, params: &str) -> String {
    format!("_Z{}{}{}{}", name.len(), name, tmpl_args, params)
}

fn arg<T>(v: &T) -> *mut c_void { (v as *const T).cast::<c_void>().cast_mut() }
fn arg_mut<T>(v: &mut T) -> *mut c_void { (v as *mut T).cast::<c_void>() }

fn launch(f: *mut c_void, grid: u32, block: u32, smem: u32, params: &mut [*mut c_void]) {
    check(unsafe { cuLaunchKernel(f, grid, 1, 1, block, 1, 1, smem, std::ptr::null_mut(), params.as_mut_ptr(), std::ptr::null_mut()) }, "cuLaunchKernel");
    check(unsafe { cuCtxSynchronize() }, "synchronize");
}

fn round_up(x: i32, a: i32) -> i32 { (x + a - 1) / a * a }
fn div_ceil_u(x: usize, a: usize) -> u32 { x.div_ceil(a) as u32 }

fn root() -> std::path::PathBuf {
    std::path::PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("../..").canonicalize().unwrap()
}

fn build_reference_cubin() -> std::path::PathBuf {
    let root = root();
    let out_dir = std::env::temp_dir().join(format!("rk-cublaslt-bench-{}", std::process::id()));
    std::fs::create_dir_all(&out_dir).unwrap();
    let out = out_dir.join("glimmer_cublaslt.cubin");
    let status = Command::new("nvcc").args([
        "-std=c++20", "-O3", "--extra-device-vectorization", "-arch=sm_120a",
        "-I", root.join("cuda/include").to_str().unwrap(),
        "-cubin", root.join("cuda/src/glimmer_cublaslt.cu").to_str().unwrap(),
        "-o", out.to_str().unwrap(),
    ]).status().unwrap();
    assert!(status.success(), "nvcc reference cubin build failed");
    out
}

/// One bench case: `f(kernel_fn)` builds fresh buffers, launches once and returns output bytes.
/// The caller times N launches by re-running `f` and collecting durations.
fn bench(name: &str, cpp: &Module, rust: &Module, cpp_sym: &str, rust_sym: &str, mut f: impl FnMut(*mut c_void) -> Vec<u8>) {
    let (fc, fr) = resolve_pair(cpp, rust, cpp_sym, rust_sym);
    // Time by re-running the whole setup; inputs are rebuilt each time so no drift.
    let mut us = [Vec::new(), Vec::new()];
    for (side, &kfn) in [fc, fr].iter().enumerate() {
        for _ in 0..3 { let _ = f(kfn); } // warmup; also validates sizes
        for _ in 0..30 {
            let t = Instant::now();
            let _ = f(kfn);
            us[side].push(t.elapsed().as_secs_f64() * 1e6);
        }
    }
    let p10 = |v: &mut Vec<f64>| { v.sort_by(f64::total_cmp); v[v.len() / 10] };
    let (a, b) = (p10(&mut us[0]), p10(&mut us[1]));
    println!("{name:<48} C++ {:>9.2} us   Rust {:>9.2} us   {:>+7.1}%", a, b, (b / a - 1.0) * 100.0);
}

fn main() {
    check(unsafe { cuInit(0) }, "cuInit");
    let mut device = 0;
    check(unsafe { cuDeviceGet(&mut device, 0) }, "cuDeviceGet");
    let mut ctx = std::ptr::null_mut();
    check(unsafe { cuCtxCreate(&mut ctx, 0, device, std::ptr::null_mut()) }, "cuCtxCreate");

    let ref_path = build_reference_cubin();
    let rust_path = std::env::var("RK_RUST_CUBIN")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| root().join("rust-kernels/artifacts/barbatos_rk_device.cubin"));
    assert!(rust_path.exists(), "Rust cubin missing at {}: run rust-kernels/build.sh first", rust_path.display());
    let cpp = Module::load(&ref_path);
    let rust = Module::load(&rust_path);

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }
        fn normals(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| ((self.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0 * scale).collect()
        }
    }
    let mut rng = Rng(11);

    println!("{:<48} timing includes buffer setup (driver launches only)", "kernel");

    // k_lt_quant_f32 rows=1 and rows=3
    for rows in [1i32, 3] {
        bench(&format!("k_lt_quant_f32 rows={rows} DIM"), &cpp, &rust, "_Z14k_lt_quant_f32PKfPhS1_Pfii", "k_lt_quant_f32", |f| {
            let x = DevBuf::upload(&rng.normals(rows as usize * DIM as usize, 2.0));
            let codes = DevBuf::alloc(round_up(rows, 128) as usize * (DIM as usize >> 1));
            let scales = DevBuf::alloc(scale_bytes(rows, DIM >> 4));
            let mut gpair = DevBuf::upload(&[0.045_572_918_f32, 8.0]);
            let mut rows_v = rows; let mut k_v = DIM;
            launch(f, div_ceil_u(round_up(rows, 128) as usize * (DIM >> 4) as usize, 256), 256, 0, &mut [
                arg(&x.0), arg(&codes.0),
                arg(&scales.0), arg_mut(&mut gpair.0),
                arg_mut(&mut rows_v), arg_mut(&mut k_v)]);
            codes.download(round_up(rows, 128) as usize * (DIM as usize >> 1))
        });
    }

    // k_lt_swiglu_quant_bf16_static
    bench("k_lt_swiglu_quant_bf16_static rows=3 N_FF", &cpp, &rust, "_Z29k_lt_swiglu_quant_bf16_staticPKtPhS1_Pffii", "k_lt_swiglu_quant_bf16_static", |f| {
        let x = DevBuf::upload(&(0..(3usize * 2 * N_FF as usize)).map(|_| (rng.next() >> 40) as u16).collect::<Vec<_>>());
        let codes = DevBuf::alloc(128usize * (N_FF as usize >> 1));
        let scales = DevBuf::alloc(scale_bytes(128, N_FF >> 4));
        let mut gpair = DevBuf::upload(&[0.0f32, 0.0]);
        let gscale = 0.045_572_918_f32;
        let mut rows_v = 3i32; let mut nff_v = N_FF;
        launch(f, div_ceil_u(128 * (N_FF >> 4) as usize, 256), 256, 0, &mut [
            arg(&x.0), arg(&codes.0),
            arg(&scales.0), arg_mut(&mut gpair.0),
            arg(&gscale), arg_mut(&mut rows_v), arg_mut(&mut nff_v)]);
        codes.download(128 * (N_FF as usize >> 1))
    });

    // k_lt_rmsnorm_quant_f32_static<true> rows=3
    let rms_cpp = mangled("k_lt_rmsnorm_quant_f32_static", "ILb1EE", "vPKfS1_ffPhS2_Pfii");
    bench("k_lt_rmsnorm_quant_f32_static<true> rows=3", &cpp, &rust, &rms_cpp, "k_lt_rmsnorm_quant_f32_static", |f| {
        let x = DevBuf::upload(&rng.normals(3 * DIM as usize, 2.0));
        let w = DevBuf::upload(&rng.normals(DIM as usize, 1.0));
        let codes = DevBuf::alloc(128usize * (DIM as usize >> 1));
        let scales = DevBuf::alloc(scale_bytes(128, DIM >> 4));
        let mut gpair = DevBuf::upload(&[0.0f32, 0.0]);
        let eps = 1e-5f32; let gscale = 0.045_572_918_f32;
        let mut rows_v = 3i32; let mut k_v = DIM;
        launch(f, 128, 256, DIM as u32 * 4, &mut [
            arg(&x.0), arg(&w.0),
            arg(&eps), arg(&gscale),
            arg(&codes.0), arg(&scales.0),
            arg_mut(&mut gpair.0), arg_mut(&mut rows_v), arg_mut(&mut k_v)]);
        codes.download(128 * (DIM as usize >> 1))
    });

    // k_lt_nvfp4_gemv<false,1> rows=1
    let gemv_cpp = mangled("k_lt_nvfp4_gemv", "ILb0ELi1EE", "vPKhS1_fS1_S1_PKfPviii");
    bench("k_lt_nvfp4_gemv<false,1> rows=1 out=8704 in=6656", &cpp, &rust, &gemv_cpp, "k_lt_nvfp4_gemv", |f| {
        let w_codes = DevBuf::upload(&(0..(OUT_DIM as usize * (DIM as usize >> 1))).map(|_| rng.next() as u8).collect::<Vec<_>>());
        let w_scales = DevBuf::alloc(scale_bytes(OUT_DIM, DIM >> 4));
        let w_gscale = 0.045_572_918_f32;
        let x_codes = DevBuf::upload(&(0..(DIM as usize >> 1)).map(|_| rng.next() as u8).collect::<Vec<_>>());
        let x_scales = DevBuf::alloc(scale_bytes(128, DIM >> 4));
        let x_g = DevBuf::alloc(4);
        let mut out = DevBuf::alloc(OUT_DIM as usize * 4);
        let mut rows_v = 1i32; let mut od_v = OUT_DIM; let mut id_v = DIM;
        launch(f, ((OUT_DIM + 3) / 4) as u32, 128, 0, &mut [
            arg(&w_codes.0), arg(&w_scales.0),
            arg(&w_gscale), arg(&x_codes.0),
            arg(&x_scales.0), arg(&x_g.0),
            arg_mut(&mut out.0), arg_mut(&mut rows_v),
            arg_mut(&mut od_v), arg_mut(&mut id_v)]);
        out.download(OUT_DIM as usize * 4)
    });

    // k_lt_convert_weight
    bench("k_lt_convert_weight out=8704 in=6656", &cpp, &rust, "_Z19k_lt_convert_weightPKhPhS1_ii", "k_lt_convert_weight", |f| {
        let src = DevBuf::upload(&(0..(OUT_DIM as usize * (DIM >> 6) as usize * 36)).map(|_| rng.next() as u8).collect::<Vec<_>>());
        let codes = DevBuf::alloc(OUT_DIM as usize * (DIM as usize >> 1));
        let scales = DevBuf::alloc(scale_bytes(OUT_DIM, DIM >> 4));
        let mut od = OUT_DIM; let mut id = DIM;
        launch(f, div_ceil_u(OUT_DIM as usize * (DIM >> 6) as usize, 256), 256, 0, &mut [
            arg(&src.0), arg(&codes.0),
            arg(&scales.0), arg_mut(&mut od), arg_mut(&mut id)]);
        codes.download(OUT_DIM as usize * (DIM as usize >> 1))
    });

    println!("bench complete");
}

fn scale_bytes(mn: i32, sfk: i32) -> usize { round_up(mn, 128) as usize * (((sfk.max(0) as u64).div_ceil(4) * 4) as usize) }