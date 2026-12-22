//! C++ Glimmer DFlash-2 entry points at live shapes, as replayed CUDA graphs
//! (how the engine runs them), on the non-cuBLASLt paths only.
//!   cargo run --release -p barbatos-cuda-sys --example rk_glimmer_dflash2_bench
//!
//! `lt = 0, lt_ctx = null` forces `gemm_any`/`gemm_any_bf16` down their
//! `gemm_dense` fallback (scalar `nvfp4_linear_kernel` when `fast = 0`,
//! `qwen4_nvfp4_dense_gemm_f32` when `fast = 1`) and `bf16_linear_any` down to
//! `bf16_linear_kernel`. No `barbatos_glimmer_lt_*` call is reachable, so this
//! times exactly the kernels a Rust port must cover. Every
//! `barbatos_glimmer_df2_*` extern is exercised at least once.
//!
//! Budget: the synthetic descriptor stays under 2 GiB. `embedding` and
//! `head` are the only two `V x H` NVFP4 matrices and are never live at the
//! same time (embedding is read before any layer runs; head is read last),
//! so they share one device buffer.

use barbatos_cuda_sys::{check, init_device, CudaGraphExec, CudaStream, DeviceBuf};
use std::ffi::{c_int, c_void};
use std::time::Instant;

const H: i32 = 6656;
const I: i32 = 19968;
const Q: i32 = 4096;
const D: i32 = 1024;
const V: i32 = 202_048;
const LAYERS: usize = 5;
const BLOCK: i32 = 16;
const RING_CAP: i32 = 4096;
const ROUNDS: usize = 81;
const LAUNCHES: usize = 16;

// cuda/include/barbatos_glimmer_dflash2.h, mirrored field-for-field.
#[repr(C)]
#[derive(Clone, Copy)]
struct GdfMatrix {
    data: *const u8,
    scale: f32,
}
#[repr(C)]
struct GdfLtMatrix {
    codes: *const u8,
    scales: *const u8,
}
#[repr(C)]
struct GdfLayer {
    q: GdfMatrix,
    k: GdfMatrix,
    v: GdfMatrix,
    o: GdfMatrix,
    gate: GdfMatrix,
    up: GdfMatrix,
    down: GdfMatrix,
    _lt: [GdfLtMatrix; 7],
    input_norm: *const f32,
    post_norm: *const f32,
    qn: *const f32,
    kn: *const f32,
    base: [*const f32; 2],
    projection: [*const u16; 2],
    keys: *mut u16,
    values: *mut u16,
}
#[repr(C)]
struct GdfDescriptor {
    fc: GdfMatrix,
    embedding: GdfMatrix,
    head: GdfMatrix,
    fc_lt: GdfLtMatrix,
    head_lt: GdfLtMatrix,
    lt_ctx: *mut c_void,
    lt: c_int,
    hidden_norm: *const f32,
    norm: *const f32,
    layers: [GdfLayer; LAYERS],
    selector: *const u16,
    pred: *const u16,
    succ: *const u16,
    anchors: *const c_int,
    positions: *const c_int,
    slot_ids: *const c_int,
    ids: *mut c_int,
    workspace: *mut f32,
    fast: c_int,
    ring_cap: c_int,
}

unsafe extern "C" {
    fn barbatos_glimmer_df2_workspace_bytes(batch: c_int) -> usize;
    fn barbatos_glimmer_df2_commit(d: *const GdfDescriptor, n: c_int, taps: *const f32,
        pairs: *const c_int, stream: *mut c_void) -> c_int;
    fn barbatos_glimmer_df2_commit_strided(d: *const GdfDescriptor, n: c_int, taps: *const f32,
        token_stride: c_int, tap_stride: c_int, pairs: *const c_int, stream: *mut c_void) -> c_int;
    fn barbatos_glimmer_df2_commit_slot(d: *const GdfDescriptor, n: c_int, taps: *const f32,
        token_stride: c_int, tap_stride: c_int, slot: c_int, pos0: c_int, stream: *mut c_void) -> c_int;
    fn barbatos_glimmer_df2_commit_indexed(d: *const GdfDescriptor, n: c_int, taps: *const f32,
        token_stride: c_int, tap_stride: c_int, src_rows: *const c_int, pairs: *const c_int,
        stream: *mut c_void) -> c_int;
    fn barbatos_glimmer_df2_forward(d: *const GdfDescriptor, b: c_int, k: c_int,
        stream: *mut c_void) -> c_int;
    fn barbatos_glimmer_df2_clear_cells(d: *const GdfDescriptor, slot: c_int, lo_pos: c_int,
        hi_pos: c_int, stream: *mut c_void) -> c_int;
}

fn noise(n: usize, scale: f32) -> Vec<f32> {
    let mut z = 0x1234_5678u32;
    (0..n)
        .map(|_| {
            z ^= z << 13; z ^= z >> 17; z ^= z << 5;
            (z as f32 / u32::MAX as f32 - 0.5) * 2.0 * scale
        })
        .collect()
}

fn up(s: &CudaStream, bytes: &[u8]) -> DeviceBuf {
    let mut b = DeviceBuf::alloc(bytes.len().max(16)).unwrap();
    b.copy_from_host_async(bytes, s).unwrap();
    s.sync().unwrap();
    b
}
fn up_f32(s: &CudaStream, v: &[f32]) -> DeviceBuf {
    // SAFETY: plain numeric data.
    up(s, unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) })
}
fn up_u16(s: &CudaStream, v: &[u16]) -> DeviceBuf {
    // SAFETY: plain numeric data.
    up(s, unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 2) })
}
fn up_i32(s: &CudaStream, v: &[i32]) -> DeviceBuf {
    // SAFETY: plain numeric data.
    up(s, unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) })
}
fn zero(s: &CudaStream, nbytes: usize) -> DeviceBuf {
    let mut b = DeviceBuf::alloc(nbytes.max(16)).unwrap();
    b.zero_async(s).unwrap();
    s.sync().unwrap();
    b
}

fn nvfp4_bytes(out_dim: i32, in_dim: i32) -> usize {
    (out_dim as usize) * ((in_dim / 64) as usize) * 36
}

/// Owns every allocation the descriptor points at; pointers stay valid while
/// this lives.
struct Fixture {
    bufs: Vec<DeviceBuf>,
    desc: GdfDescriptor,
    taps: DeviceBuf,
    /// Tap-major staging: `[5][n][H]`, for `commit_strided`.
    taps_tap_major: DeviceBuf,
    pairs: DeviceBuf,
    src_rows: DeviceBuf,
    ids: DeviceBuf,
}

fn push_buf(bufs: &mut Vec<DeviceBuf>, b: DeviceBuf) -> *mut c_void {
    bufs.push(b);
    bufs.last_mut().unwrap().as_mut_ptr()
}

fn build(s: &CudaStream) -> Fixture {
    // The descriptor is built field-by-field with `let mut` because Rust
    // cannot move out of an array while filling it.
    let mut fx = Fixture {
        bufs: vec![],
        desc: unsafe { std::mem::zeroed() },
        taps: zero(s, 1),
        taps_tap_major: zero(s, 1),
        pairs: zero(s, 1),
        src_rows: zero(s, 1),
        ids: zero(s, 1),
    };
    let m = |bufs: &mut Vec<DeviceBuf>, out_dim: i32, in_dim: i32| -> GdfMatrix {
        let p = push_buf(bufs, zero(s, nvfp4_bytes(out_dim, in_dim)));
        GdfMatrix { data: p.cast(), scale: 1.0 }
    };
    let bf16 = |bufs: &mut Vec<DeviceBuf>, n: usize| -> *const u16 {
        let vals: Vec<u16> = noise(n, 1.0).iter().map(|x| x.to_bits() as u16).collect();
        push_buf(bufs, up_u16(s, &vals)).cast()
    };
    let f32p = |bufs: &mut Vec<DeviceBuf>, n: usize| -> *const f32 {
        push_buf(bufs, up_f32(s, &noise(n, 1.0))).cast()
    };

    // One V x H buffer serves both embedding and head.
    let vh_ptr = push_buf(&mut fx.bufs, zero(s, nvfp4_bytes(V, H)));
    fx.desc.embedding = GdfMatrix { data: vh_ptr.cast(), scale: 1.0 };
    fx.desc.head = fx.desc.embedding;

    fx.desc.fc = m(&mut fx.bufs, H, 5 * H);
    fx.desc.hidden_norm = f32p(&mut fx.bufs, H as usize);
    fx.desc.norm = f32p(&mut fx.bufs, H as usize);
    for layer in fx.desc.layers.iter_mut() {
        layer.q = m(&mut fx.bufs, Q, H);
        layer.k = m(&mut fx.bufs, D, H);
        layer.v = m(&mut fx.bufs, D, H);
        layer.o = m(&mut fx.bufs, H, Q);
        layer.gate = m(&mut fx.bufs, I, H);
        layer.up = m(&mut fx.bufs, I, H);
        layer.down = m(&mut fx.bufs, H, I);
        layer.input_norm = f32p(&mut fx.bufs, H as usize);
        layer.post_norm = f32p(&mut fx.bufs, H as usize);
        layer.qn = f32p(&mut fx.bufs, 128);
        layer.kn = f32p(&mut fx.bufs, 128);
        layer.base[0] = f32p(&mut fx.bufs, 2 * H as usize);
        layer.base[1] = f32p(&mut fx.bufs, 2 * H as usize);
        layer.projection[0] = bf16(&mut fx.bufs, 4 * 416 * H as usize);
        layer.projection[1] = bf16(&mut fx.bufs, 4 * 416 * H as usize);
        // One ring slot per layer in this bench.
        layer.keys = push_buf(&mut fx.bufs, zero(s, (RING_CAP * D) as usize * 2)).cast();
        layer.values = push_buf(&mut fx.bufs, zero(s, (RING_CAP * D) as usize * 2)).cast();
    }
    // selector [256][H], pred/succ [V][256] BF16.
    fx.desc.selector = bf16(&mut fx.bufs, 256 * H as usize);
    fx.desc.pred = bf16(&mut fx.bufs, V as usize * 256);
    fx.desc.succ = bf16(&mut fx.bufs, V as usize * 256);

    // B=1, k=15 forward needs one anchor/position; commit uses 8 taps rows.
    let anchors = push_buf(&mut fx.bufs, up_i32(s, &[0])).cast();
    let positions = push_buf(&mut fx.bufs, up_i32(s, &[0])).cast();
    let slot_ids = push_buf(&mut fx.bufs, up_i32(s, &[0])).cast();
    // ids owned directly so its bytes can be read back for determinism.
    fx.ids = zero(s, BLOCK as usize * 4);
    let ids = fx.ids.as_mut_ptr().cast::<c_int>();
    // Contiguous taps: [n][5][H] (token_stride = 5*H, tap_stride = H).
    let taps = up_f32(s, &noise(8 * 5 * H as usize, 1.0));
    // Tap-major staging for commit_strided: [5][n][H] (token_stride = H,
    // tap_stride = n*H). Same noise sequence, so values match row-for-row
    // under a permuted layout rather than a second random draw.
    let mm = up_f32(s, &noise(8 * 5 * H as usize, 1.0));
    let mut pairs_host: Vec<i32> = (0..8).flat_map(|i| [0, i]).collect();
    let _ = &mut pairs_host;
    let pairs = up_i32(s, &pairs_host);
    let src_rows = up_i32(s, &(0..8).collect::<Vec<_>>());
    let ws_bytes = unsafe { barbatos_glimmer_df2_workspace_bytes(1) };
    assert!(ws_bytes > 0);
    let workspace = push_buf(&mut fx.bufs, DeviceBuf::alloc(ws_bytes).unwrap()).cast::<f32>();

    fx.desc.anchors = anchors;
    fx.desc.positions = positions;
    fx.desc.slot_ids = slot_ids;
    fx.desc.ids = ids.cast();
    fx.desc.workspace = workspace;
    fx.desc.lt_ctx = std::ptr::null_mut();
    fx.desc.lt = 0;
    fx.desc.fast = 0;
    fx.desc.ring_cap = RING_CAP;
    fx.taps = taps;
    fx.taps_tap_major = mm;
    fx.pairs = pairs;
    fx.src_rows = src_rows;
    fx
}

fn capture(s: &CudaStream, f: &dyn Fn() -> c_int) -> CudaGraphExec {
    CudaGraphExec::begin_capture(s).unwrap();
    for _ in 0..LAUNCHES {
        check(f()).unwrap();
    }
    CudaGraphExec::end_capture(s).unwrap()
}

/// Single-variant bench: graph-capture once, warm up, then p10 us/launch.
/// The graph is launched twice first so a second run of the same idempotent
/// launch can be byte-compared against the first.
fn bench1(s: &CudaStream, name: &str, f: &dyn Fn() -> c_int) {
    let g = capture(s, f);
    for _ in 0..4 {
        g.launch(s).unwrap();
    }
    let mut us = Vec::with_capacity(ROUNDS);
    for _ in 0..ROUNDS {
        let t = Instant::now();
        g.launch(s).unwrap();
        s.sync().unwrap();
        us.push(t.elapsed().as_secs_f64() * 1e6 / LAUNCHES as f64);
    }
    us.sort_by(f64::total_cmp);
    println!("{name:<34} {:>9.2} us/launch (p10)", us[us.len() / 10]);
}

fn main() {
    init_device(0).unwrap();
    let s = CudaStream::new().unwrap();
    println!("kernel (us/launch, p10, non-cuBLASLt)");
    let mut fx = build(&s);

    bench1(&s, "clear_cells", &|| unsafe {
        barbatos_glimmer_df2_clear_cells(&fx.desc, 0, 0, RING_CAP, s.raw())
    });
    bench1(&s, "commit (contiguous)", &|| unsafe {
        barbatos_glimmer_df2_commit(
            &fx.desc, 8, fx.taps.as_ptr().cast(), fx.pairs.as_ptr().cast(), s.raw())
    });
    bench1(&s, "commit_strided (tap-major)", &|| unsafe {
        barbatos_glimmer_df2_commit_strided(
            &fx.desc, 8, fx.taps_tap_major.as_ptr().cast(), H, 8 * H,
            fx.pairs.as_ptr().cast(), s.raw())
    });
    bench1(&s, "commit_slot", &|| unsafe {
        barbatos_glimmer_df2_commit_slot(
            &fx.desc, 8, fx.taps.as_ptr().cast(), 5 * H, H, 0, 0, s.raw())
    });
    bench1(&s, "commit_indexed", &|| unsafe {
        barbatos_glimmer_df2_commit_indexed(
            &fx.desc, 8, fx.taps.as_ptr().cast(), 5 * H, H,
            fx.src_rows.as_ptr().cast(), fx.pairs.as_ptr().cast(), s.raw())
    });

    // Forward in both non-cuBLASLt GEMM modes. B=1 (16 rows), k=15.
    for fast in [0i32, 1] {
        fx.desc.fast = fast;
        bench1(&s, &format!("forward b=1 k=15 fast={fast}"), &|| unsafe {
            barbatos_glimmer_df2_forward(&fx.desc, 1, 15, s.raw())
        });
        // Determinism: re-run forward twice and require identical `ids`.
        let run = |s: &CudaStream, fx: &mut Fixture| -> Vec<i32> {
            unsafe { check(barbatos_glimmer_df2_forward(&fx.desc, 1, 15, s.raw())) }
                .unwrap();
            s.sync().unwrap();
            let mut out = vec![0i32; BLOCK as usize];
            // SAFETY: plain numeric data.
            fx.ids
                .copy_to_host_async(unsafe {
                    std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), out.len() * 4)
                }, s)
                .unwrap();
            s.sync().unwrap();
            out
        };
        assert_eq!(run(&s, &mut fx), run(&s, &mut fx), "forward ids not deterministic");
    }
}
