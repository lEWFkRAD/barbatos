//! Standalone Blackwell CUDA parity, CUDA Graph replay, error-check, and µs benchmark
//! suite for scaling Qwen4 continuous batching from B=64 to B=96 / B=128.
//!
//! Run with:
//!   LD_LIBRARY_PATH=/usr/local/cuda-13.0/lib64 \
//!   cargo test -p barbatos-cuda-sys --test verify_scale_128 -- --test-threads=1 --nocapture
#![cfg(target_os = "linux")]

mod common;

use barbatos_cuda_sys::*;
use std::ffi::c_void;

const BENCH_BATCHES: [usize; 3] = [64, 96, 128];
const INVALID_BATCH_ROWS: [i32; 2] = [24, 129];
const Q8_1_BLOCK_BYTES: usize = 48; // SmemQ8_1: int32_t qs[8] + float d + float _pad[3]
const QSA_ROW_SCRATCH: usize = 1536 * 1024;
const TAIL_BYTES: usize = 256;
const POISON: u8 = 0xff;

fn has_cuda_gpu() -> bool {
    device_count().unwrap_or(0) > 0
}

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn next_f32(&mut self, scale: f32) -> f32 {
        let u = (self.next_u32() >> 8) as f32 / (1u32 << 24) as f32;
        (u * 2.0 - 1.0) * scale
    }
    fn vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.next_f32(scale)).collect()
    }
}

fn f32_to_bf16_bits(f: f32) -> u16 {
    let b = f.to_bits();
    let lsb = (b >> 16) & 1;
    (b.wrapping_add(0x7fff + lsb) >> 16) as u16
}

fn build_q8_soa(out_dim: usize, in_dim: usize, seed: u64) -> Vec<u8> {
    assert_eq!(in_dim % 32, 0);
    let nb = in_dim / 32;
    let mut rng = Rng::new(seed);
    let mut buf = vec![0u8; out_dim * (in_dim + nb * 2)];
    for b in buf[..out_dim * in_dim].iter_mut() {
        *b = ((rng.next_u32() >> 24) as i8 / 3) as u8;
    }
    let scales: [u16; 4] = [0x2400, 0x2600, 0x2800, 0x2A00];
    let d_off = out_dim * in_dim;
    for i in 0..(out_dim * nb) {
        let sc = scales[i & 3].to_le_bytes();
        buf[d_off + i * 2] = sc[0];
        buf[d_off + i * 2 + 1] = sc[1];
    }
    buf
}

fn build_bf16(out_dim: usize, in_dim: usize, seed: u64) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    let mut bytes = Vec::with_capacity(out_dim * in_dim * 2);
    for _ in 0..(out_dim * in_dim) {
        let b = f32_to_bf16_bits(rng.next_f32(0.4));
        bytes.extend_from_slice(&b.to_le_bytes());
    }
    bytes
}

fn upload(bytes: &[u8], stream: &CudaStream) -> DeviceBuf {
    let mut d = DeviceBuf::alloc(bytes.len()).unwrap();
    d.copy_from_host_async(bytes, stream).unwrap();
    stream.sync().unwrap();
    d
}

fn upload_f32(vals: &[f32], stream: &CudaStream) -> DeviceBuf {
    upload(common::f32_as_bytes(vals), stream)
}

fn read_bytes(buf: &DeviceBuf, n: usize, stream: &CudaStream) -> Vec<u8> {
    let mut b = vec![0u8; n];
    buf.copy_to_host_async(&mut b, stream).unwrap();
    stream.sync().unwrap();
    b
}

fn read_f32(buf: &DeviceBuf, n: usize, stream: &CudaStream) -> Vec<f32> {
    common::bytes_as_f32(&read_bytes(buf, n * 4, stream))
}

fn poison_buf(buf: &mut DeviceBuf, stream: &CudaStream) {
    let p = vec![POISON; buf.bytes()];
    buf.copy_from_host_async(&p, stream).unwrap();
    stream.sync().unwrap();
}

fn check_tail(label: &str, buf: &DeviceBuf, used_bytes: usize, stream: &CudaStream) {
    let all = read_bytes(buf, buf.bytes(), stream);
    if let Some(pos) = all[used_bytes..].iter().position(|&b| b != POISON) {
        let at = used_bytes + pos;
        panic!(
            "{label}: tail canary corrupted at byte {at} (0x{:02x})",
            all[at]
        );
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> (f32, f32) {
    assert_eq!(a.len(), b.len());
    let mut max_err = 0.0f32;
    let mut ref_max = 0.0f32;
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        assert!(
            x.is_finite() && y.is_finite(),
            "non-finite at {i}: got={x} ref={y}"
        );
        max_err = max_err.max((x - y).abs());
        ref_max = ref_max.max(y.abs());
    }
    (max_err, ref_max)
}

fn dequant_q8_1(raw: &[u8]) -> Vec<f32> {
    assert_eq!(raw.len() % Q8_1_BLOCK_BYTES, 0);
    let nb = raw.len() / Q8_1_BLOCK_BYTES;
    let mut out = Vec::with_capacity(nb * 32);
    for b in 0..nb {
        let base = b * Q8_1_BLOCK_BYTES;
        let d = f32::from_le_bytes([
            raw[base + 32],
            raw[base + 33],
            raw[base + 34],
            raw[base + 35],
        ]);
        for i in 0..32 {
            out.push((raw[base + i] as i8) as f32 * d);
        }
    }
    out
}

fn bench_gpu_us<F>(stream: &CudaStream, warmup: usize, iters: usize, mut f: F) -> f64
where
    F: FnMut(),
{
    for _ in 0..warmup {
        f();
    }
    stream.sync().unwrap();
    let ev0 = CudaEvent::new().unwrap();
    let ev1 = CudaEvent::new().unwrap();
    ev0.record(stream).unwrap();
    for _ in 0..iters {
        f();
    }
    ev1.record(stream).unwrap();
    stream.sync().unwrap();
    let ms = ev0.elapsed_ms(&ev1).unwrap() as f64;
    (ms * 1000.0) / (iters as f64)
}

fn capture_and_replay_once<F>(stream: &CudaStream, mut record: F) -> CudaGraphExec
where
    F: FnMut(),
{
    let guard = StreamCaptureGuard::begin(stream).unwrap();
    record();
    let exec = guard.finish().unwrap();
    exec.launch(stream).unwrap();
    stream.sync().unwrap();
    exec
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QsaBatchSlot {
    k_cache: u64,
    v_cache: u64,
    idx_k_raw_cache: u64,
    idx_k_blk_cache: u64,
    max_ctx: i32,
    pad: i32,
    k_scl: u64,
    v_scl: u64,
}

// ============================================================================
// 1. HC batch64 -> 128 (`barbatos_qwen4_hc_batch64_f32`)
// ============================================================================
#[test]
fn scale_128_hc_batch64_parity_graph_and_bench() {
    if !has_cuda_gpu() {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    const MAX_R: usize = 128;
    const HC_DIM: usize = 8192;
    const H_DIM: usize = 2048;
    const LR: usize = 256;

    let mut rng = Rng::new(0x1280_0001);
    let h_in = rng.vec(MAX_R * HC_DIM, 0.45);
    let norm_w: Vec<f32> = (0..H_DIM).map(|i| 0.8 + ((i & 7) as f32) * 0.05).collect();

    let d_h_in = upload_f32(&h_in, &stream);
    let d_norm_w = upload_f32(&norm_w, &stream);
    let d_down = upload(&build_q8_soa(LR, HC_DIM, 0x1280_0002), &stream);
    let d_up = upload(&build_q8_soa(HC_DIM, LR, 0x1280_0003), &stream);
    let d_inject = upload(&build_bf16(4, HC_DIM, 0x1280_0004), &stream);

    let mut d_h_norm = DeviceBuf::alloc(MAX_R * HC_DIM * 4).unwrap();
    let mut d_acts_orig = DeviceBuf::alloc(MAX_R * (HC_DIM / 32) * Q8_1_BLOCK_BYTES).unwrap();
    check(unsafe {
        ffi::barbatos_qwen4_hc_group_rmsnorm_q8_multi_f32(
            d_h_in.as_ptr() as *const f32,
            d_norm_w.as_ptr() as *const f32,
            d_h_norm.as_mut_ptr() as *mut f32,
            d_acts_orig.as_mut_ptr(),
            MAX_R as i32,
            H_DIM as i32,
            4,
            1e-6,
            stream.raw(),
        )
    })
    .unwrap();
    stream.sync().unwrap();
    let acts_orig_host = read_bytes(&d_acts_orig, d_acts_orig.bytes(), &stream);

    // 1-row legacy reference across all 128 rows.
    let mut ref_z = vec![0.0f32; MAX_R * LR];
    let mut ref_inj = vec![0.0f32; MAX_R * 4];
    let mut ref_mixed = vec![0.0f32; MAX_R * H_DIM];
    let mut ref_q8 = vec![0u8; MAX_R * (H_DIM / 32) * Q8_1_BLOCK_BYTES];
    let mut d_z1 = DeviceBuf::alloc(LR * 4).unwrap();
    let mut d_inj1 = DeviceBuf::alloc(4 * 4).unwrap();
    let mut d_mix1 = DeviceBuf::alloc(H_DIM * 4).unwrap();
    let mut d_q8_1 = DeviceBuf::alloc((H_DIM / 32) * Q8_1_BLOCK_BYTES).unwrap();
    for r in 0..MAX_R {
        let a_ptr = unsafe {
            d_acts_orig
                .as_ptr()
                .cast::<u8>()
                .add(r * (HC_DIM / 32) * Q8_1_BLOCK_BYTES) as *const c_void
        };
        let n_ptr = unsafe { (d_h_norm.as_ptr() as *const f32).add(r * HC_DIM) };
        check(unsafe {
            ffi::barbatos_qwen4_hc_down_q8_silu_inject_multi_f32(
                d_down.as_ptr(),
                d_inject.as_ptr() as *const u16,
                a_ptr,
                n_ptr,
                d_z1.as_mut_ptr() as *mut f32,
                d_inj1.as_mut_ptr() as *mut f32,
                1,
                LR as i32,
                HC_DIM as i32,
                4,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_hc_up_q8_mix_q8_multi_f32(
                d_up.as_ptr(),
                d_z1.as_ptr() as *const f32,
                n_ptr,
                d_mix1.as_mut_ptr() as *mut f32,
                d_q8_1.as_mut_ptr(),
                1,
                H_DIM as i32,
                LR as i32,
                stream.raw(),
            )
        })
        .unwrap();
        stream.sync().unwrap();
        ref_z[r * LR..(r + 1) * LR].copy_from_slice(&read_f32(&d_z1, LR, &stream));
        ref_inj[r * 4..(r + 1) * 4].copy_from_slice(&read_f32(&d_inj1, 4, &stream));
        ref_mixed[r * H_DIM..(r + 1) * H_DIM].copy_from_slice(&read_f32(&d_mix1, H_DIM, &stream));
        let q8_row = (H_DIM / 32) * Q8_1_BLOCK_BYTES;
        ref_q8[r * q8_row..(r + 1) * q8_row].copy_from_slice(&read_bytes(&d_q8_1, q8_row, &stream));
    }

    let mut d_acts = DeviceBuf::alloc(d_acts_orig.bytes() + TAIL_BYTES).unwrap();
    let mut d_z = DeviceBuf::alloc(MAX_R * LR * 4 + TAIL_BYTES).unwrap();
    let mut d_inj = DeviceBuf::alloc(MAX_R * 4 * 4 + TAIL_BYTES).unwrap();
    let mut d_mix = DeviceBuf::alloc(MAX_R * H_DIM * 4 + TAIL_BYTES).unwrap();

    // Invalid row guards: 24 and 129 must be rejected.
    for &bad in &INVALID_BATCH_ROWS {
        let rc = unsafe {
            ffi::barbatos_qwen4_hc_batch64_f32(
                d_down.as_ptr(),
                d_up.as_ptr(),
                d_inject.as_ptr() as *const u16,
                d_h_norm.as_ptr() as *const f32,
                d_acts.as_mut_ptr(),
                d_z.as_mut_ptr() as *mut f32,
                d_inj.as_mut_ptr() as *mut f32,
                d_mix.as_mut_ptr() as *mut f32,
                bad,
                stream.raw(),
            )
        };
        assert_ne!(rc, 0, "hc_batch64 must reject rows={bad}");
    }

    for &rows in &BENCH_BATCHES {
        poison_buf(&mut d_z, &stream);
        poison_buf(&mut d_inj, &stream);
        poison_buf(&mut d_mix, &stream);
        let in_bytes = rows * (HC_DIM / 32) * Q8_1_BLOCK_BYTES;
        d_acts
            .copy_from_host_async(&acts_orig_host[..in_bytes], &stream)
            .unwrap();
        stream.sync().unwrap();

        check(unsafe {
            ffi::barbatos_qwen4_hc_batch64_f32(
                d_down.as_ptr(),
                d_up.as_ptr(),
                d_inject.as_ptr() as *const u16,
                d_h_norm.as_ptr() as *const f32,
                d_acts.as_mut_ptr(),
                d_z.as_mut_ptr() as *mut f32,
                d_inj.as_mut_ptr() as *mut f32,
                d_mix.as_mut_ptr() as *mut f32,
                rows as i32,
                stream.raw(),
            )
        })
        .unwrap();
        stream.sync().unwrap();

        let got_z = read_f32(&d_z, rows * LR, &stream);
        let got_inj = read_f32(&d_inj, rows * 4, &stream);
        let got_mix = read_f32(&d_mix, rows * H_DIM, &stream);
        let out_q8_bytes = rows * (H_DIM / 32) * Q8_1_BLOCK_BYTES;
        let got_q8_raw = read_bytes(&d_acts, out_q8_bytes, &stream);

        let (ez, rz) = max_abs_diff(&got_z, &ref_z[..rows * LR]);
        let (ei, ri) = max_abs_diff(&got_inj, &ref_inj[..rows * 4]);
        let (em, rm) = max_abs_diff(&got_mix, &ref_mixed[..rows * H_DIM]);
        let (eq, rq) = max_abs_diff(
            &dequant_q8_1(&got_q8_raw),
            &dequant_q8_1(&ref_q8[..out_q8_bytes]),
        );
        assert!(ez < 2e-2 * rz.max(1.0), "hc z rows={rows} err={ez}");
        assert!(ei < 2e-2 * ri.max(1.0), "hc inj rows={rows} err={ei}");
        assert!(em < 2e-2 * rm.max(1.0), "hc mix rows={rows} err={em}");
        assert!(eq < 5e-2 * rq.max(1.0), "hc q8 rows={rows} err={eq}");
        check_tail("hc z", &d_z, rows * LR * 4, &stream);
        check_tail("hc inj", &d_inj, rows * 4 * 4, &stream);
        check_tail("hc mix", &d_mix, rows * H_DIM * 4, &stream);

        // CUDA Graph capture & replay: exact 0.0e0 diff against eager.
        d_acts
            .copy_from_host_async(&acts_orig_host[..in_bytes], &stream)
            .unwrap();
        poison_buf(&mut d_mix, &stream);
        let graph = capture_and_replay_once(&stream, || {
            check(unsafe {
                ffi::barbatos_qwen4_hc_batch64_f32(
                    d_down.as_ptr(),
                    d_up.as_ptr(),
                    d_inject.as_ptr() as *const u16,
                    d_h_norm.as_ptr() as *const f32,
                    d_acts.as_mut_ptr(),
                    d_z.as_mut_ptr() as *mut f32,
                    d_inj.as_mut_ptr() as *mut f32,
                    d_mix.as_mut_ptr() as *mut f32,
                    rows as i32,
                    stream.raw(),
                )
            })
            .unwrap();
        });
        let graph_mix = read_f32(&d_mix, rows * H_DIM, &stream);
        let (gdiff, _) = max_abs_diff(&graph_mix, &got_mix);
        assert_eq!(gdiff, 0.0, "hc CUDA graph diff rows={rows}: {gdiff:e}");

        let us = bench_gpu_us(&stream, 5, 30, || {
            graph.launch(&stream).unwrap();
        });
        println!(
            "[scale128][hc_batch64] B={rows:3} us={us:6.1} | z_err={ez:.2e} inj_err={ei:.2e} mix_err={em:.2e} graph_diff={gdiff:.1e}"
        );
    }
}

// ============================================================================
// 2. dense_gemv batch64 -> 128 (`shexp`, `gemm_preq`, `gemm_q6`, `bf16_gemm_64`)
// ============================================================================
#[test]
fn scale_128_dense_gemv_batch64_parity_graph_and_bench() {
    if !has_cuda_gpu() {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    const MAX_R: usize = 128;
    const IN_DIM: usize = 2048;
    const N_FF: usize = 512;
    const WIDE_OUT: usize = 16384; // >= 4096 exercises nosmem<4> LM-head path (~34 MiB)

    let mut rng = Rng::new(0x1280_0100);
    let x_host = rng.vec(MAX_R * IN_DIM, 0.5);
    let d_x = upload_f32(&x_host, &stream);
    let mut d_x_q8 = DeviceBuf::alloc(MAX_R * (IN_DIM / 32) * Q8_1_BLOCK_BYTES).unwrap();
    check(unsafe {
        ffi::barbatos_quantize_q8_1_f32(
            d_x.as_ptr() as *const f32,
            d_x_q8.as_mut_ptr(),
            MAX_R as i32,
            IN_DIM as i32,
            stream.raw(),
        )
    })
    .unwrap();
    stream.sync().unwrap();

    // ---- 2a. Shared Expert (`barbatos_qwen4_shexp_batch64_f32`) ----
    {
        let d_gate = upload(&build_q8_soa(N_FF, IN_DIM, 0x1280_0101), &stream);
        let d_up = upload(&build_q8_soa(N_FF, IN_DIM, 0x1280_0102), &stream);
        let d_down = upload(&build_q8_soa(IN_DIM, N_FF, 0x1280_0103), &stream);
        let d_ginp = upload(&build_bf16(1, IN_DIM, 0x1280_0104), &stream);
        let mut d_h = DeviceBuf::alloc(MAX_R * N_FF * 4 + TAIL_BYTES).unwrap();
        let mut d_sig = DeviceBuf::alloc(MAX_R * 4 + TAIL_BYTES).unwrap();
        let mut d_out = DeviceBuf::alloc(MAX_R * IN_DIM * 4 + TAIL_BYTES).unwrap();

        for &bad in &INVALID_BATCH_ROWS {
            let rc = unsafe {
                ffi::barbatos_qwen4_shexp_batch64_f32(
                    d_gate.as_ptr(),
                    d_up.as_ptr(),
                    d_down.as_ptr(),
                    d_ginp.as_ptr() as *const u16,
                    d_x_q8.as_ptr(),
                    d_x.as_ptr() as *const f32,
                    d_h.as_mut_ptr() as *mut f32,
                    d_sig.as_mut_ptr() as *mut f32,
                    d_out.as_mut_ptr() as *mut f32,
                    bad,
                    IN_DIM as i32,
                    N_FF as i32,
                    IN_DIM as i32,
                    stream.raw(),
                )
            };
            assert_ne!(rc, 0, "shexp_batch64 must reject rows={bad}");
        }

        // 1-row reference for all 128 rows.
        let mut ref_out = vec![0.0f32; MAX_R * IN_DIM];
        let mut d_h1 = DeviceBuf::alloc(N_FF * 4).unwrap();
        let mut d_s1 = DeviceBuf::alloc(4).unwrap();
        let mut d_o1 = DeviceBuf::alloc(IN_DIM * 4).unwrap();
        for r in 0..MAX_R {
            d_o1.zero_async(&stream).unwrap();
            let x_ptr = unsafe { (d_x.as_ptr() as *const f32).add(r * IN_DIM) };
            check(unsafe {
                ffi::barbatos_q8_0_soa_shexp_fused_1row_f32(
                    d_gate.as_ptr(),
                    d_up.as_ptr(),
                    d_down.as_ptr(),
                    d_ginp.as_ptr() as *const u16,
                    x_ptr,
                    d_h1.as_mut_ptr() as *mut f32,
                    d_s1.as_mut_ptr() as *mut f32,
                    d_o1.as_mut_ptr() as *mut f32,
                    IN_DIM as i32,
                    N_FF as i32,
                    IN_DIM as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            stream.sync().unwrap();
            ref_out[r * IN_DIM..(r + 1) * IN_DIM]
                .copy_from_slice(&read_f32(&d_o1, IN_DIM, &stream));
        }

        for &rows in &BENCH_BATCHES {
            poison_buf(&mut d_h, &stream);
            poison_buf(&mut d_sig, &stream);
            poison_buf(&mut d_out, &stream);
            let zero = vec![0u8; rows * IN_DIM * 4];
            d_out.copy_from_host_async(&zero, &stream).unwrap();
            stream.sync().unwrap();

            check(unsafe {
                ffi::barbatos_qwen4_shexp_batch64_f32(
                    d_gate.as_ptr(),
                    d_up.as_ptr(),
                    d_down.as_ptr(),
                    d_ginp.as_ptr() as *const u16,
                    d_x_q8.as_ptr(),
                    d_x.as_ptr() as *const f32,
                    d_h.as_mut_ptr() as *mut f32,
                    d_sig.as_mut_ptr() as *mut f32,
                    d_out.as_mut_ptr() as *mut f32,
                    rows as i32,
                    IN_DIM as i32,
                    N_FF as i32,
                    IN_DIM as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            stream.sync().unwrap();

            let got = read_f32(&d_out, rows * IN_DIM, &stream);
            let (err, rmax) = max_abs_diff(&got, &ref_out[..rows * IN_DIM]);
            assert!(
                err < 3e-2 * rmax.max(1.0),
                "shexp rows={rows} err={err} rmax={rmax}"
            );
            check_tail("shexp out", &d_out, rows * IN_DIM * 4, &stream);

            d_out.copy_from_host_async(&zero, &stream).unwrap();
            stream.sync().unwrap();
            let graph = capture_and_replay_once(&stream, || {
                check(unsafe {
                    ffi::barbatos_qwen4_shexp_batch64_f32(
                        d_gate.as_ptr(),
                        d_up.as_ptr(),
                        d_down.as_ptr(),
                        d_ginp.as_ptr() as *const u16,
                        d_x_q8.as_ptr(),
                        d_x.as_ptr() as *const f32,
                        d_h.as_mut_ptr() as *mut f32,
                        d_sig.as_mut_ptr() as *mut f32,
                        d_out.as_mut_ptr() as *mut f32,
                        rows as i32,
                        IN_DIM as i32,
                        N_FF as i32,
                        IN_DIM as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            });
            let g_out = read_f32(&d_out, rows * IN_DIM, &stream);
            let (gdiff, _) = max_abs_diff(&g_out, &got);
            assert_eq!(gdiff, 0.0, "shexp graph diff rows={rows}");

            let us = bench_gpu_us(&stream, 5, 30, || {
                graph.launch(&stream).unwrap();
            });
            println!(
                "[scale128][shexp_batch64] B={rows:3} us={us:6.1} | err={err:.2e} graph_diff={gdiff:.1e}"
            );
        }
    }

    // ---- 2b. Wide + Narrow Q8_0 preq GEMM (`barbatos_qwen4_gemm_preq_batch64_f32`) ----
    for &(label, out_dim) in &[("gemm_preq_2048", 2048usize), ("gemm_preq_16384", WIDE_OUT)] {
        let d_w = upload(
            &build_q8_soa(out_dim, IN_DIM, 0x1280_0200 + out_dim as u64),
            &stream,
        );
        let mut d_out = DeviceBuf::alloc(MAX_R * out_dim * 4 + TAIL_BYTES).unwrap();
        let mut d_ref = DeviceBuf::alloc(MAX_R * out_dim * 4).unwrap();

        for &bad in &INVALID_BATCH_ROWS {
            let rc = unsafe {
                ffi::barbatos_qwen4_gemm_preq_batch64_f32(
                    d_w.as_ptr(),
                    d_x_q8.as_ptr(),
                    d_out.as_mut_ptr() as *mut f32,
                    bad,
                    out_dim as i32,
                    IN_DIM as i32,
                    stream.raw(),
                )
            };
            assert_ne!(rc, 0, "{label} must reject rows={bad}");
        }

        // Reference via generic barbatos_q8_0_soa_gemm_preq_f32 (1 row at a time).
        for r in 0..MAX_R {
            let xq = unsafe {
                d_x_q8
                    .as_ptr()
                    .cast::<u8>()
                    .add(r * (IN_DIM / 32) * Q8_1_BLOCK_BYTES) as *const c_void
            };
            let dst = unsafe { (d_ref.as_mut_ptr() as *mut f32).add(r * out_dim) };
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    d_w.as_ptr(),
                    xq,
                    dst,
                    1,
                    out_dim as i32,
                    IN_DIM as i32,
                    stream.raw(),
                )
            })
            .unwrap();
        }
        stream.sync().unwrap();
        let ref_out = read_f32(&d_ref, MAX_R * out_dim, &stream);

        for &rows in &BENCH_BATCHES {
            poison_buf(&mut d_out, &stream);
            check(unsafe {
                ffi::barbatos_qwen4_gemm_preq_batch64_f32(
                    d_w.as_ptr(),
                    d_x_q8.as_ptr(),
                    d_out.as_mut_ptr() as *mut f32,
                    rows as i32,
                    out_dim as i32,
                    IN_DIM as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            stream.sync().unwrap();
            let got = read_f32(&d_out, rows * out_dim, &stream);
            let (err, rmax) = max_abs_diff(&got, &ref_out[..rows * out_dim]);
            assert!(err < 1e-3 * rmax.max(1.0), "{label} rows={rows} err={err}");
            check_tail(label, &d_out, rows * out_dim * 4, &stream);

            poison_buf(&mut d_out, &stream);
            let graph = capture_and_replay_once(&stream, || {
                check(unsafe {
                    ffi::barbatos_qwen4_gemm_preq_batch64_f32(
                        d_w.as_ptr(),
                        d_x_q8.as_ptr(),
                        d_out.as_mut_ptr() as *mut f32,
                        rows as i32,
                        out_dim as i32,
                        IN_DIM as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            });
            let g_out = read_f32(&d_out, rows * out_dim, &stream);
            let (gdiff, _) = max_abs_diff(&g_out, &got);
            assert_eq!(gdiff, 0.0, "{label} graph diff rows={rows}");

            let us = bench_gpu_us(&stream, 5, 30, || {
                graph.launch(&stream).unwrap();
            });
            println!(
                "[scale128][{label}] B={rows:3} us={us:6.1} | err={err:.2e} graph_diff={gdiff:.1e}"
            );
        }
    }

    // ---- 2c. Six-way Q6 GEMM (`barbatos_qwen4_gemm_q6_batch64_f32`) ----
    {
        // Qwen4 QSA 6-way shape: q_proj=8192, k=512, v=512, idx_q=512, idx_k=128, unused=0 (total 9856 -> 616 tiles >= 200)
        let dims = [8192usize, 512, 512, 512, 128, 0];
        let ws: Vec<DeviceBuf> = dims
            .iter()
            .enumerate()
            .map(|(i, &d)| {
                if d > 0 {
                    upload(&build_q8_soa(d, IN_DIM, 0x1280_0300 + i as u64), &stream)
                } else {
                    DeviceBuf::alloc(16).unwrap()
                }
            })
            .collect();
        let mut outs: Vec<DeviceBuf> = dims
            .iter()
            .map(|&d| DeviceBuf::alloc((MAX_R * d * 4).max(16) + TAIL_BYTES).unwrap())
            .collect();
        let mut refs: Vec<DeviceBuf> = dims
            .iter()
            .map(|&d| DeviceBuf::alloc((MAX_R * d * 4).max(16)).unwrap())
            .collect();

        for &bad in &INVALID_BATCH_ROWS {
            let rc = unsafe {
                ffi::barbatos_qwen4_gemm_q6_batch64_f32(
                    ws[0].as_ptr(),
                    outs[0].as_mut_ptr() as *mut f32,
                    dims[0] as i32,
                    ws[1].as_ptr(),
                    outs[1].as_mut_ptr() as *mut f32,
                    dims[1] as i32,
                    ws[2].as_ptr(),
                    outs[2].as_mut_ptr() as *mut f32,
                    dims[2] as i32,
                    ws[3].as_ptr(),
                    outs[3].as_mut_ptr() as *mut f32,
                    dims[3] as i32,
                    ws[4].as_ptr(),
                    outs[4].as_mut_ptr() as *mut f32,
                    dims[4] as i32,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    d_x_q8.as_ptr(),
                    bad,
                    IN_DIM as i32,
                    stream.raw(),
                )
            };
            assert_ne!(rc, 0, "gemm_q6_batch64 must reject rows={bad}");
        }

        for i in 0..5 {
            for r in 0..MAX_R {
                let xq = unsafe {
                    d_x_q8
                        .as_ptr()
                        .cast::<u8>()
                        .add(r * (IN_DIM / 32) * Q8_1_BLOCK_BYTES)
                        as *const c_void
                };
                let dst = unsafe { (refs[i].as_mut_ptr() as *mut f32).add(r * dims[i]) };
                check(unsafe {
                    ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        ws[i].as_ptr(),
                        xq,
                        dst,
                        1,
                        dims[i] as i32,
                        IN_DIM as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
        }
        stream.sync().unwrap();
        let ref_hosts: Vec<Vec<f32>> = (0..5)
            .map(|i| read_f32(&refs[i], MAX_R * dims[i], &stream))
            .collect();

        for &rows in &BENCH_BATCHES {
            for o in outs.iter_mut().take(5) {
                poison_buf(o, &stream);
            }
            check(unsafe {
                ffi::barbatos_qwen4_gemm_q6_batch64_f32(
                    ws[0].as_ptr(),
                    outs[0].as_mut_ptr() as *mut f32,
                    dims[0] as i32,
                    ws[1].as_ptr(),
                    outs[1].as_mut_ptr() as *mut f32,
                    dims[1] as i32,
                    ws[2].as_ptr(),
                    outs[2].as_mut_ptr() as *mut f32,
                    dims[2] as i32,
                    ws[3].as_ptr(),
                    outs[3].as_mut_ptr() as *mut f32,
                    dims[3] as i32,
                    ws[4].as_ptr(),
                    outs[4].as_mut_ptr() as *mut f32,
                    dims[4] as i32,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    d_x_q8.as_ptr(),
                    rows as i32,
                    IN_DIM as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            stream.sync().unwrap();

            let mut worst_err = 0.0f32;
            let mut got0 = Vec::new();
            for i in 0..5 {
                let got = read_f32(&outs[i], rows * dims[i], &stream);
                let (e, rm) = max_abs_diff(&got, &ref_hosts[i][..rows * dims[i]]);
                assert!(e < 1e-3 * rm.max(1.0), "gemm_q6[{i}] rows={rows} err={e}");
                check_tail("gemm_q6", &outs[i], rows * dims[i] * 4, &stream);
                worst_err = worst_err.max(e);
                if i == 0 {
                    got0 = got;
                }
            }

            poison_buf(&mut outs[0], &stream);
            let graph = capture_and_replay_once(&stream, || {
                check(unsafe {
                    ffi::barbatos_qwen4_gemm_q6_batch64_f32(
                        ws[0].as_ptr(),
                        outs[0].as_mut_ptr() as *mut f32,
                        dims[0] as i32,
                        ws[1].as_ptr(),
                        outs[1].as_mut_ptr() as *mut f32,
                        dims[1] as i32,
                        ws[2].as_ptr(),
                        outs[2].as_mut_ptr() as *mut f32,
                        dims[2] as i32,
                        ws[3].as_ptr(),
                        outs[3].as_mut_ptr() as *mut f32,
                        dims[3] as i32,
                        ws[4].as_ptr(),
                        outs[4].as_mut_ptr() as *mut f32,
                        dims[4] as i32,
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        0,
                        d_x_q8.as_ptr(),
                        rows as i32,
                        IN_DIM as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            });
            let g0 = read_f32(&outs[0], rows * dims[0], &stream);
            let (gdiff, _) = max_abs_diff(&g0, &got0);
            assert_eq!(gdiff, 0.0, "gemm_q6 graph diff rows={rows}");

            let us = bench_gpu_us(&stream, 5, 30, || {
                graph.launch(&stream).unwrap();
            });
            println!(
                "[scale128][gemm_q6_batch64] B={rows:3} us={us:6.1} | max_err={worst_err:.2e} graph_diff={gdiff:.1e}"
            );
        }
    }

    // ---- 2d. BF16 GEMM (`barbatos_bf16_gemm_64_f32`: router 256 & PLE key 8192) ----
    for &(label, out_dim) in &[("bf16_gemm_256", 256usize), ("bf16_gemm_8192", 8192usize)] {
        let d_w = upload(
            &build_bf16(out_dim, IN_DIM, 0x1280_0400 + out_dim as u64),
            &stream,
        );
        let mut d_out = DeviceBuf::alloc(MAX_R * out_dim * 4 + TAIL_BYTES).unwrap();
        let mut d_ref = DeviceBuf::alloc(MAX_R * out_dim * 4).unwrap();

        for &bad in &INVALID_BATCH_ROWS {
            let rc = unsafe {
                ffi::barbatos_bf16_gemm_64_f32(
                    d_w.as_ptr() as *const u16,
                    d_x.as_ptr() as *const f32,
                    d_out.as_mut_ptr() as *mut f32,
                    bad,
                    out_dim as i32,
                    IN_DIM as i32,
                    stream.raw(),
                )
            };
            assert_ne!(rc, 0, "{label} must reject rows={bad}");
        }

        for r in 0..MAX_R {
            let xp = unsafe { (d_x.as_ptr() as *const f32).add(r * IN_DIM) };
            let yp = unsafe { (d_ref.as_mut_ptr() as *mut f32).add(r * out_dim) };
            check(unsafe {
                ffi::barbatos_bf16_gemm_f32(
                    d_w.as_ptr() as *const u16,
                    xp,
                    yp,
                    1,
                    out_dim as i32,
                    IN_DIM as i32,
                    stream.raw(),
                )
            })
            .unwrap();
        }
        stream.sync().unwrap();
        let ref_out = read_f32(&d_ref, MAX_R * out_dim, &stream);

        for &rows in &BENCH_BATCHES {
            poison_buf(&mut d_out, &stream);
            check(unsafe {
                ffi::barbatos_bf16_gemm_64_f32(
                    d_w.as_ptr() as *const u16,
                    d_x.as_ptr() as *const f32,
                    d_out.as_mut_ptr() as *mut f32,
                    rows as i32,
                    out_dim as i32,
                    IN_DIM as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            stream.sync().unwrap();
            let got = read_f32(&d_out, rows * out_dim, &stream);
            let (err, rmax) = max_abs_diff(&got, &ref_out[..rows * out_dim]);
            assert!(
                err < 1.5e-2 * rmax.max(1.0),
                "{label} rows={rows} err={err}"
            );
            check_tail(label, &d_out, rows * out_dim * 4, &stream);

            poison_buf(&mut d_out, &stream);
            let graph = capture_and_replay_once(&stream, || {
                check(unsafe {
                    ffi::barbatos_bf16_gemm_64_f32(
                        d_w.as_ptr() as *const u16,
                        d_x.as_ptr() as *const f32,
                        d_out.as_mut_ptr() as *mut f32,
                        rows as i32,
                        out_dim as i32,
                        IN_DIM as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            });
            let g_out = read_f32(&d_out, rows * out_dim, &stream);
            let (gdiff, _) = max_abs_diff(&g_out, &got);
            assert_eq!(gdiff, 0.0, "{label} graph diff rows={rows}");

            let us = bench_gpu_us(&stream, 5, 30, || {
                graph.launch(&stream).unwrap();
            });
            println!(
                "[scale128][{label}] B={rows:3} us={us:6.1} | err={err:.2e} graph_diff={gdiff:.1e}"
            );
        }
    }
}

// ============================================================================
// 3. QSA batch prep + radix split-K attention (`b_len = 64, 96, 128`, FP8 + NVFP4)
//    Also benchmarks split_k=4 vs split_k=8 at B=64, 96, 128!
// ============================================================================
#[test]
fn scale_128_qsa_batch_prep_and_radix_splitk_fp8_nvfp4() {
    if !has_cuda_gpu() {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    const MAX_B: usize = 128;
    const N_POOLS: usize = 4; // 32 lanes per pool spaced by 8 tokens -> zero KV write conflicts, tiny VRAM!
    const MAX_CTX: usize = 2560; // > budget=2048 so every lane exercises full sparse radix selection!
    const BUDGET: i32 = 2048;
    const N_HEAD: usize = 16;
    const N_HEAD_KV: usize = 2;
    const HEAD_DIM: usize = 256;
    const Q_DIM: usize = N_HEAD * HEAD_DIM; // 4096
    const KV_DIM: usize = N_HEAD_KV * HEAD_DIM; // 512
    const META_PER_TH: usize = (HEAD_DIM / 16) * 2; // 32
    const Q8_ROW_BYTES: usize = (Q_DIM / 32) * Q8_1_BLOCK_BYTES;

    let mut rng = Rng::new(0x1280_0500);
    let q_proj_h = rng.vec(MAX_B * Q_DIM * 2, 0.5);
    let k_proj_h = rng.vec(MAX_B * KV_DIM, 0.5);
    let v_proj_h = rng.vec(MAX_B * KV_DIM, 0.5);
    let q_norm_h: Vec<f32> = (0..HEAD_DIM).map(|i| 0.9 + (i & 3) as f32 * 0.05).collect();
    let k_norm_h: Vec<f32> = (0..HEAD_DIM)
        .map(|i| 0.95 + (i & 3) as f32 * 0.03)
        .collect();
    let idx_q_in_h = rng.vec(MAX_B * 512, 0.4);
    let idx_k_in_h = rng.vec(MAX_B * 128, 0.4);
    let idx_q_norm_h: Vec<f32> = (0..128).map(|i| 1.0 + (i & 3) as f32 * 0.02).collect();
    let idx_k_norm_h: Vec<f32> = (0..128).map(|i| 1.0 + (i & 3) as f32 * 0.02).collect();

    let d_q_proj = upload_f32(&q_proj_h, &stream);
    let d_k_proj = upload_f32(&k_proj_h, &stream);
    let d_v_proj = upload_f32(&v_proj_h, &stream);
    let d_q_norm = upload_f32(&q_norm_h, &stream);
    let d_k_norm = upload_f32(&k_norm_h, &stream);
    let d_idx_q_in = upload_f32(&idx_q_in_h, &stream);
    let d_idx_k_in = upload_f32(&idx_k_in_h, &stream);
    let d_idx_q_norm = upload_f32(&idx_q_norm_h, &stream);
    let d_idx_k_norm = upload_f32(&idx_k_norm_h, &stream);

    // Positions spaced by 8 in [2100..2356) per pool -> every lane is in sparse regime (> 2048)
    // and writes disjoint KV positions & disjoint 4-token indexer blocks.
    let pos_h: Vec<i32> = (0..MAX_B)
        .map(|b| 2100 + ((b / N_POOLS) as i32) * 8 + ((b & 1) as i32) * 3)
        .collect();
    let d_pos = upload(
        unsafe { std::slice::from_raw_parts(pos_h.as_ptr() as *const u8, MAX_B * 4) },
        &stream,
    );

    // Deterministic non-zero FP8 + NVFP4 KV cache pools + indexer blocks.
    let fp8_bytes = MAX_CTX * KV_DIM;
    let nv4_bytes = MAX_CTX * KV_DIM / 2;
    let scl_bytes = MAX_CTX * N_HEAD_KV * META_PER_TH;
    let blk_bytes = (MAX_CTX / 4) * 128;
    let raw_bytes = 32 * 128 * 4;

    let mut d_split = DeviceBuf::alloc(MAX_B * QSA_ROW_SCRATCH).unwrap();
    let mut d_q_out = DeviceBuf::alloc(MAX_B * Q_DIM * 4).unwrap();
    let mut d_gate = DeviceBuf::alloc(MAX_B * Q_DIM * 4).unwrap();
    let mut d_idx_q_out = DeviceBuf::alloc(MAX_B * 512 * 4).unwrap();
    let mut d_out_q8 = DeviceBuf::alloc(MAX_B * Q8_ROW_BYTES).unwrap();
    let mut d_out_ref = DeviceBuf::alloc(Q8_ROW_BYTES).unwrap();

    // Per-lane idx_k_raw ring buffers (128 * 16 KiB = 2 MiB total).
    let d_raw_all = DeviceBuf::alloc(MAX_B * raw_bytes).unwrap();
    let mut d_raw_all = d_raw_all;
    d_raw_all.zero_async(&stream).unwrap();

    for &nvfp4 in &[false, true] {
        let mode = if nvfp4 { "nvfp4" } else { "fp8" };
        let mut k_pools = Vec::with_capacity(N_POOLS);
        let mut v_pools = Vec::with_capacity(N_POOLS);
        let mut kscl_pools = Vec::with_capacity(N_POOLS);
        let mut vscl_pools = Vec::with_capacity(N_POOLS);
        let mut blk_pools = Vec::with_capacity(N_POOLS);

        for p in 0..N_POOLS {
            let mut prng = Rng::new(0x1280_0600 + (p as u64) * 17 + (nvfp4 as u64) * 1000);
            let k_len = if nvfp4 { nv4_bytes } else { fp8_bytes };
            let kv_k: Vec<u8> = (0..k_len)
                .map(|_| {
                    let v = (prng.next_u32() & 0x3f) as u8;
                    if nvfp4 {
                        v | (v << 4)
                    } else {
                        0x20 + (v & 0x1f)
                    }
                })
                .collect();
            let kv_v: Vec<u8> = (0..k_len)
                .map(|_| {
                    let v = (prng.next_u32() & 0x3f) as u8;
                    if nvfp4 {
                        v | (v << 4)
                    } else {
                        0x20 + (v & 0x1f)
                    }
                })
                .collect();
            let blk_h: Vec<u8> = (0..blk_bytes)
                .map(|_| 0x24 + ((prng.next_u32() & 0x1f) as u8))
                .collect();
            k_pools.push(upload(&kv_k, &stream));
            v_pools.push(upload(&kv_v, &stream));
            blk_pools.push(upload(&blk_h, &stream));
            if nvfp4 {
                // Valid UE4M3-ish small non-zero min/scale bytes.
                let scl_h: Vec<u8> = (0..scl_bytes)
                    .map(|i| if (i & 1) == 0 { 0x20 } else { 0x30 })
                    .collect();
                kscl_pools.push(upload(&scl_h, &stream));
                vscl_pools.push(upload(&scl_h, &stream));
            }
        }

        let slots_h: Vec<QsaBatchSlot> = (0..MAX_B)
            .map(|b| {
                let p = b % N_POOLS;
                QsaBatchSlot {
                    k_cache: k_pools[p].as_ptr() as u64,
                    v_cache: v_pools[p].as_ptr() as u64,
                    idx_k_raw_cache: unsafe { d_raw_all.as_ptr().cast::<u8>().add(b * raw_bytes) }
                        as u64,
                    idx_k_blk_cache: blk_pools[p].as_ptr() as u64,
                    max_ctx: MAX_CTX as i32,
                    pad: 0,
                    k_scl: if nvfp4 {
                        kscl_pools[p].as_ptr() as u64
                    } else {
                        0
                    },
                    v_scl: if nvfp4 {
                        vscl_pools[p].as_ptr() as u64
                    } else {
                        0
                    },
                }
            })
            .collect();
        let d_slots = upload(
            unsafe {
                std::slice::from_raw_parts(
                    slots_h.as_ptr() as *const u8,
                    MAX_B * std::mem::size_of::<QsaBatchSlot>(),
                )
            },
            &stream,
        );

        // Invalid b_len = 129 must fail cleanly across prep, sparse_select, and attn.
        let rc_prep = unsafe {
            if nvfp4 {
                ffi::barbatos_qwen4_qsa_prep_all_batch_nvfp4_f32(
                    d_q_proj.as_ptr() as *const f32,
                    d_k_proj.as_ptr() as *const f32,
                    d_v_proj.as_ptr() as *const f32,
                    d_q_norm.as_ptr() as *const f32,
                    d_k_norm.as_ptr() as *const f32,
                    d_idx_q_in.as_ptr() as *const f32,
                    d_idx_k_in.as_ptr() as *const f32,
                    d_idx_q_norm.as_ptr() as *const f32,
                    d_idx_k_norm.as_ptr() as *const f32,
                    d_q_out.as_mut_ptr() as *mut f32,
                    d_gate.as_mut_ptr() as *mut f32,
                    d_idx_q_out.as_mut_ptr() as *mut f32,
                    d_slots.as_ptr(),
                    d_pos.as_ptr() as *const i32,
                    129,
                    N_HEAD as i32,
                    N_HEAD_KV as i32,
                    HEAD_DIM as i32,
                    64,
                    1e7,
                    1e-6,
                    stream.raw(),
                )
            } else {
                ffi::barbatos_qwen4_qsa_prep_all_batch_f32(
                    d_q_proj.as_ptr() as *const f32,
                    d_k_proj.as_ptr() as *const f32,
                    d_v_proj.as_ptr() as *const f32,
                    d_q_norm.as_ptr() as *const f32,
                    d_k_norm.as_ptr() as *const f32,
                    d_idx_q_in.as_ptr() as *const f32,
                    d_idx_k_in.as_ptr() as *const f32,
                    d_idx_q_norm.as_ptr() as *const f32,
                    d_idx_k_norm.as_ptr() as *const f32,
                    d_q_out.as_mut_ptr() as *mut f32,
                    d_gate.as_mut_ptr() as *mut f32,
                    d_idx_q_out.as_mut_ptr() as *mut f32,
                    d_slots.as_ptr(),
                    d_pos.as_ptr() as *const i32,
                    129,
                    N_HEAD as i32,
                    N_HEAD_KV as i32,
                    HEAD_DIM as i32,
                    64,
                    1e7,
                    1e-6,
                    stream.raw(),
                )
            }
        };
        assert_ne!(
            rc_prep, 0,
            "qsa prep_all_batch ({mode}) must reject b_len=129"
        );

        let rc_sel = unsafe {
            ffi::barbatos_qwen4_qsa_sparse_select_batch_f32(
                d_idx_q_out.as_ptr() as *const f32,
                d_slots.as_ptr(),
                d_split.as_mut_ptr(),
                d_pos.as_ptr() as *const i32,
                129,
                1,
                BUDGET,
                stream.raw(),
            )
        };
        assert_ne!(
            rc_sel, 0,
            "qsa sparse_select_batch must reject total_rows=129"
        );

        let rc_attn = unsafe {
            if nvfp4 {
                ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_nvfp4_f32(
                    d_q_out.as_ptr() as *const f32,
                    d_gate.as_ptr() as *const f32,
                    d_idx_q_out.as_ptr() as *const f32,
                    d_slots.as_ptr(),
                    d_out_q8.as_mut_ptr(),
                    d_split.as_mut_ptr(),
                    d_pos.as_ptr() as *const i32,
                    129,
                    N_HEAD as i32,
                    N_HEAD_KV as i32,
                    BUDGET,
                    stream.raw(),
                )
            } else {
                ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_f32(
                    d_q_out.as_ptr() as *const f32,
                    d_gate.as_ptr() as *const f32,
                    d_idx_q_out.as_ptr() as *const f32,
                    d_slots.as_ptr(),
                    d_out_q8.as_mut_ptr(),
                    d_split.as_mut_ptr(),
                    d_pos.as_ptr() as *const i32,
                    129,
                    N_HEAD as i32,
                    N_HEAD_KV as i32,
                    BUDGET,
                    stream.raw(),
                )
            }
        };
        assert_ne!(rc_attn, 0, "qsa attn_batch ({mode}) must reject b_len=129");

        // Run prep_all_batch for all 128 lanes once so caches & q/gate/idx_q are populated.
        check(unsafe {
            if nvfp4 {
                ffi::barbatos_qwen4_qsa_prep_all_batch_nvfp4_f32(
                    d_q_proj.as_ptr() as *const f32,
                    d_k_proj.as_ptr() as *const f32,
                    d_v_proj.as_ptr() as *const f32,
                    d_q_norm.as_ptr() as *const f32,
                    d_k_norm.as_ptr() as *const f32,
                    d_idx_q_in.as_ptr() as *const f32,
                    d_idx_k_in.as_ptr() as *const f32,
                    d_idx_q_norm.as_ptr() as *const f32,
                    d_idx_k_norm.as_ptr() as *const f32,
                    d_q_out.as_mut_ptr() as *mut f32,
                    d_gate.as_mut_ptr() as *mut f32,
                    d_idx_q_out.as_mut_ptr() as *mut f32,
                    d_slots.as_ptr(),
                    d_pos.as_ptr() as *const i32,
                    MAX_B as i32,
                    N_HEAD as i32,
                    N_HEAD_KV as i32,
                    HEAD_DIM as i32,
                    64,
                    1e7,
                    1e-6,
                    stream.raw(),
                )
            } else {
                ffi::barbatos_qwen4_qsa_prep_all_batch_f32(
                    d_q_proj.as_ptr() as *const f32,
                    d_k_proj.as_ptr() as *const f32,
                    d_v_proj.as_ptr() as *const f32,
                    d_q_norm.as_ptr() as *const f32,
                    d_k_norm.as_ptr() as *const f32,
                    d_idx_q_in.as_ptr() as *const f32,
                    d_idx_k_in.as_ptr() as *const f32,
                    d_idx_q_norm.as_ptr() as *const f32,
                    d_idx_k_norm.as_ptr() as *const f32,
                    d_q_out.as_mut_ptr() as *mut f32,
                    d_gate.as_mut_ptr() as *mut f32,
                    d_idx_q_out.as_mut_ptr() as *mut f32,
                    d_slots.as_ptr(),
                    d_pos.as_ptr() as *const i32,
                    MAX_B as i32,
                    N_HEAD as i32,
                    N_HEAD_KV as i32,
                    HEAD_DIM as i32,
                    64,
                    1e7,
                    1e-6,
                    stream.raw(),
                )
            }
        })
        .unwrap();
        stream.sync().unwrap();

        // Single-slot 1-row reference for sample lanes spanning [0, 63, 64, 95, 96, 127].
        let check_lanes = [0usize, 31, 63, 64, 95, 96, 126, 127];
        set_qsa_split_k(0);
        let mut ref_lanes: Vec<(usize, Vec<f32>)> = Vec::new();
        for &lane in &check_lanes {
            let p = lane % N_POOLS;
            let qp = unsafe { (d_q_out.as_ptr() as *const f32).add(lane * Q_DIM) };
            let gp = unsafe { (d_gate.as_ptr() as *const f32).add(lane * Q_DIM) };
            let ip = unsafe { (d_idx_q_out.as_ptr() as *const f32).add(lane * 512) };
            let pos_lane_ptr = unsafe { (d_pos.as_ptr() as *const i32).add(lane) };
            check(unsafe {
                if nvfp4 {
                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_dpos_nvfp4_f32(
                        qp,
                        gp,
                        k_pools[p].as_ptr() as *const u8,
                        v_pools[p].as_ptr() as *const u8,
                        kscl_pools[p].as_ptr() as *const u8,
                        vscl_pools[p].as_ptr() as *const u8,
                        ip,
                        blk_pools[p].as_ptr() as *const u8,
                        d_out_ref.as_mut_ptr(),
                        d_split.as_mut_ptr(),
                        1,
                        pos_lane_ptr,
                        N_HEAD as i32,
                        N_HEAD_KV as i32,
                        BUDGET,
                        stream.raw(),
                    )
                } else {
                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_dpos_f32(
                        qp,
                        gp,
                        k_pools[p].as_ptr() as *const u8,
                        v_pools[p].as_ptr() as *const u8,
                        ip,
                        blk_pools[p].as_ptr() as *const u8,
                        d_out_ref.as_mut_ptr(),
                        d_split.as_mut_ptr(),
                        1,
                        pos_lane_ptr,
                        N_HEAD as i32,
                        N_HEAD_KV as i32,
                        BUDGET,
                        stream.raw(),
                    )
                }
            })
            .unwrap();
            stream.sync().unwrap();
            ref_lanes.push((
                lane,
                dequant_q8_1(&read_bytes(&d_out_ref, Q8_ROW_BYTES, &stream)),
            ));
        }

        for &b_len in &BENCH_BATCHES {
            // Verify auto mode + benchmark split_k = 4 vs 8!
            set_qsa_split_k(0);
            d_out_q8.zero_async(&stream).unwrap();
            check(unsafe {
                if nvfp4 {
                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_nvfp4_f32(
                        d_q_out.as_ptr() as *const f32,
                        d_gate.as_ptr() as *const f32,
                        d_idx_q_out.as_ptr() as *const f32,
                        d_slots.as_ptr(),
                        d_out_q8.as_mut_ptr(),
                        d_split.as_mut_ptr(),
                        d_pos.as_ptr() as *const i32,
                        b_len as i32,
                        N_HEAD as i32,
                        N_HEAD_KV as i32,
                        BUDGET,
                        stream.raw(),
                    )
                } else {
                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_f32(
                        d_q_out.as_ptr() as *const f32,
                        d_gate.as_ptr() as *const f32,
                        d_idx_q_out.as_ptr() as *const f32,
                        d_slots.as_ptr(),
                        d_out_q8.as_mut_ptr(),
                        d_split.as_mut_ptr(),
                        d_pos.as_ptr() as *const i32,
                        b_len as i32,
                        N_HEAD as i32,
                        N_HEAD_KV as i32,
                        BUDGET,
                        stream.raw(),
                    )
                }
            })
            .unwrap();
            stream.sync().unwrap();
            let eager_raw = read_bytes(&d_out_q8, b_len * Q8_ROW_BYTES, &stream);
            let eager_f32 = dequant_q8_1(&eager_raw);

            let mut max_err = 0.0f32;
            for (lane, ref_v) in &ref_lanes {
                if *lane < b_len {
                    let got_v = &eager_f32[lane * Q_DIM..(lane + 1) * Q_DIM];
                    let (e, rm) = max_abs_diff(got_v, ref_v);
                    assert!(
                        e < 2.5e-2 * rm.max(1.0),
                        "qsa ({mode}) B={b_len} lane={lane} err={e} rmax={rm}"
                    );
                    max_err = max_err.max(e);
                }
            }

            // CUDA Graph capture & replay: exact 0.0e0 diff against eager!
            d_out_q8.zero_async(&stream).unwrap();
            stream.sync().unwrap();
            let graph_auto = capture_and_replay_once(&stream, || {
                check(unsafe {
                    if nvfp4 {
                        ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_nvfp4_f32(
                            d_q_out.as_ptr() as *const f32,
                            d_gate.as_ptr() as *const f32,
                            d_idx_q_out.as_ptr() as *const f32,
                            d_slots.as_ptr(),
                            d_out_q8.as_mut_ptr(),
                            d_split.as_mut_ptr(),
                            d_pos.as_ptr() as *const i32,
                            b_len as i32,
                            N_HEAD as i32,
                            N_HEAD_KV as i32,
                            BUDGET,
                            stream.raw(),
                        )
                    } else {
                        ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_f32(
                            d_q_out.as_ptr() as *const f32,
                            d_gate.as_ptr() as *const f32,
                            d_idx_q_out.as_ptr() as *const f32,
                            d_slots.as_ptr(),
                            d_out_q8.as_mut_ptr(),
                            d_split.as_mut_ptr(),
                            d_pos.as_ptr() as *const i32,
                            b_len as i32,
                            N_HEAD as i32,
                            N_HEAD_KV as i32,
                            BUDGET,
                            stream.raw(),
                        )
                    }
                })
                .unwrap();
            });
            let graph_raw = read_bytes(&d_out_q8, b_len * Q8_ROW_BYTES, &stream);
            let (gdiff, _) = max_abs_diff(&dequant_q8_1(&graph_raw), &eager_f32);
            assert_eq!(gdiff, 0.0, "qsa ({mode}) graph diff B={b_len}");

            let us_auto = bench_gpu_us(&stream, 5, 25, || {
                graph_auto.launch(&stream).unwrap();
            });

            // A/B benchmark split_k = 4 vs split_k = 8 at this B.
            set_qsa_split_k(4);
            let g_sk4 = capture_and_replay_once(&stream, || {
                check(unsafe {
                    if nvfp4 {
                        ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_nvfp4_f32(
                            d_q_out.as_ptr() as *const f32,
                            d_gate.as_ptr() as *const f32,
                            d_idx_q_out.as_ptr() as *const f32,
                            d_slots.as_ptr(),
                            d_out_q8.as_mut_ptr(),
                            d_split.as_mut_ptr(),
                            d_pos.as_ptr() as *const i32,
                            b_len as i32,
                            N_HEAD as i32,
                            N_HEAD_KV as i32,
                            BUDGET,
                            stream.raw(),
                        )
                    } else {
                        ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_f32(
                            d_q_out.as_ptr() as *const f32,
                            d_gate.as_ptr() as *const f32,
                            d_idx_q_out.as_ptr() as *const f32,
                            d_slots.as_ptr(),
                            d_out_q8.as_mut_ptr(),
                            d_split.as_mut_ptr(),
                            d_pos.as_ptr() as *const i32,
                            b_len as i32,
                            N_HEAD as i32,
                            N_HEAD_KV as i32,
                            BUDGET,
                            stream.raw(),
                        )
                    }
                })
                .unwrap();
            });
            let us_sk4 = bench_gpu_us(&stream, 5, 25, || {
                g_sk4.launch(&stream).unwrap();
            });

            set_qsa_split_k(8);
            let g_sk8 = capture_and_replay_once(&stream, || {
                check(unsafe {
                    if nvfp4 {
                        ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_nvfp4_f32(
                            d_q_out.as_ptr() as *const f32,
                            d_gate.as_ptr() as *const f32,
                            d_idx_q_out.as_ptr() as *const f32,
                            d_slots.as_ptr(),
                            d_out_q8.as_mut_ptr(),
                            d_split.as_mut_ptr(),
                            d_pos.as_ptr() as *const i32,
                            b_len as i32,
                            N_HEAD as i32,
                            N_HEAD_KV as i32,
                            BUDGET,
                            stream.raw(),
                        )
                    } else {
                        ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_f32(
                            d_q_out.as_ptr() as *const f32,
                            d_gate.as_ptr() as *const f32,
                            d_idx_q_out.as_ptr() as *const f32,
                            d_slots.as_ptr(),
                            d_out_q8.as_mut_ptr(),
                            d_split.as_mut_ptr(),
                            d_pos.as_ptr() as *const i32,
                            b_len as i32,
                            N_HEAD as i32,
                            N_HEAD_KV as i32,
                            BUDGET,
                            stream.raw(),
                        )
                    }
                })
                .unwrap();
            });
            let us_sk8 = bench_gpu_us(&stream, 5, 25, || {
                g_sk8.launch(&stream).unwrap();
            });
            set_qsa_split_k(0);

            // Also time prep_all_batch at this B.
            let g_prep = capture_and_replay_once(&stream, || {
                check(unsafe {
                    if nvfp4 {
                        ffi::barbatos_qwen4_qsa_prep_all_batch_nvfp4_f32(
                            d_q_proj.as_ptr() as *const f32,
                            d_k_proj.as_ptr() as *const f32,
                            d_v_proj.as_ptr() as *const f32,
                            d_q_norm.as_ptr() as *const f32,
                            d_k_norm.as_ptr() as *const f32,
                            d_idx_q_in.as_ptr() as *const f32,
                            d_idx_k_in.as_ptr() as *const f32,
                            d_idx_q_norm.as_ptr() as *const f32,
                            d_idx_k_norm.as_ptr() as *const f32,
                            d_q_out.as_mut_ptr() as *mut f32,
                            d_gate.as_mut_ptr() as *mut f32,
                            d_idx_q_out.as_mut_ptr() as *mut f32,
                            d_slots.as_ptr(),
                            d_pos.as_ptr() as *const i32,
                            b_len as i32,
                            N_HEAD as i32,
                            N_HEAD_KV as i32,
                            HEAD_DIM as i32,
                            64,
                            1e7,
                            1e-6,
                            stream.raw(),
                        )
                    } else {
                        ffi::barbatos_qwen4_qsa_prep_all_batch_f32(
                            d_q_proj.as_ptr() as *const f32,
                            d_k_proj.as_ptr() as *const f32,
                            d_v_proj.as_ptr() as *const f32,
                            d_q_norm.as_ptr() as *const f32,
                            d_k_norm.as_ptr() as *const f32,
                            d_idx_q_in.as_ptr() as *const f32,
                            d_idx_k_in.as_ptr() as *const f32,
                            d_idx_q_norm.as_ptr() as *const f32,
                            d_idx_k_norm.as_ptr() as *const f32,
                            d_q_out.as_mut_ptr() as *mut f32,
                            d_gate.as_mut_ptr() as *mut f32,
                            d_idx_q_out.as_mut_ptr() as *mut f32,
                            d_slots.as_ptr(),
                            d_pos.as_ptr() as *const i32,
                            b_len as i32,
                            N_HEAD as i32,
                            N_HEAD_KV as i32,
                            HEAD_DIM as i32,
                            64,
                            1e7,
                            1e-6,
                            stream.raw(),
                        )
                    }
                })
                .unwrap();
            });
            let us_prep = bench_gpu_us(&stream, 5, 25, || {
                g_prep.launch(&stream).unwrap();
            });

            println!(
                "[scale128][qsa_{mode}] B={b_len:3} prep={us_prep:5.1}us attn_auto={us_auto:6.1}us (sk4={us_sk4:6.1}us vs sk8={us_sk8:6.1}us) | err={max_err:.2e} graph_diff={gdiff:.1e}"
            );
        }
    }
}

// ============================================================================
// 4. GDN fused conv1d + recurrence INT16 state (`batch = 64, 96, 128`)
// ============================================================================
#[test]
fn scale_128_gdn_fused_conv_recurrence_int16_parity_graph_and_bench() {
    if !has_cuda_gpu() {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    const MAX_B: usize = 128;
    const NK: usize = 16;
    const NV: usize = 32;
    const D: usize = 128;
    const CONV_DIM: usize = (NK * 2 + NV) * D; // 8192
    const CONV_ELEMS: usize = CONV_DIM * 3;
    // Scaled INT16 state layout per head: 128*128*2 (int16) + 128*8*4 (scales) = 36,864 B
    const SSM_SLOT_BYTES: usize = NV * (D * D * 2 + D * (D / 16) * 4);
    const Q8_ROW_BYTES: usize = (NV * D / 32) * Q8_1_BLOCK_BYTES;

    let mut rng = Rng::new(0x1280_0700);
    let qkv_raw_h = rng.vec(MAX_B * CONV_DIM, 0.5);
    let conv_w_h = rng.vec(CONV_DIM * 4, 0.3);
    let alpha_h = rng.vec(MAX_B * NV, 0.4);
    let beta_h = rng.vec(MAX_B * NV, 0.5);
    let ssm_a_h: Vec<f32> = (0..NV).map(|i| -0.05 - (i as f32) * 0.005).collect();
    let dt_bias_h = rng.vec(NV, 0.2);
    let z_gate_h = rng.vec(MAX_B * NV * D, 0.5);
    let norm_w_h: Vec<f32> = (0..D).map(|i| 0.9 + (i & 7) as f32 * 0.03).collect();

    let d_qkv_raw = upload_f32(&qkv_raw_h, &stream);
    let d_conv_w = upload_f32(&conv_w_h, &stream);
    let d_alpha = upload_f32(&alpha_h, &stream);
    let d_beta = upload_f32(&beta_h, &stream);
    let d_ssm_a = upload_f32(&ssm_a_h, &stream);
    let d_dt = upload_f32(&dt_bias_h, &stream);
    let d_z = upload_f32(&z_gate_h, &stream);
    let d_nw = upload_f32(&norm_w_h, &stream);

    // Reuse a single contiguous conv slab (12 MiB) and INT16 SSM slab (144 MiB) across
    // unfused reference and fused runs to keep peak GPU VRAM compact (~165 MiB).
    let conv_init_h = rng.vec(CONV_ELEMS, 0.2);
    let mut all_conv_init = vec![0.0f32; MAX_B * CONV_ELEMS];
    for b in 0..MAX_B {
        let shift = (b as f32) * 0.002;
        let dst = &mut all_conv_init[b * CONV_ELEMS..(b + 1) * CONV_ELEMS];
        for (i, &v) in conv_init_h.iter().enumerate() {
            dst[i] = v + shift;
        }
    }
    let conv_init_bytes = common::f32_as_bytes(&all_conv_init);

    let mut d_conv_slab = DeviceBuf::alloc(MAX_B * CONV_ELEMS * 4).unwrap();
    let mut d_ssm_slab = DeviceBuf::alloc(MAX_B * SSM_SLOT_BYTES).unwrap();

    let conv_ptrs: Vec<u64> = (0..MAX_B)
        .map(|b| unsafe { d_conv_slab.as_ptr().cast::<u8>().add(b * CONV_ELEMS * 4) } as u64)
        .collect();
    let ssm_ptrs: Vec<u64> = (0..MAX_B)
        .map(|b| unsafe { d_ssm_slab.as_ptr().cast::<u8>().add(b * SSM_SLOT_BYTES) } as u64)
        .collect();

    let d_conv_ptrs = upload(
        unsafe { std::slice::from_raw_parts(conv_ptrs.as_ptr() as *const u8, MAX_B * 8) },
        &stream,
    );
    let d_ssm_ptrs = upload(
        unsafe { std::slice::from_raw_parts(ssm_ptrs.as_ptr() as *const u8, MAX_B * 8) },
        &stream,
    );

    let mut d_qkv_silu = DeviceBuf::alloc(MAX_B * CONV_DIM * 4).unwrap();
    let mut d_q8_ref = DeviceBuf::alloc(MAX_B * Q8_ROW_BYTES).unwrap();
    let mut d_q8_fused = DeviceBuf::alloc(MAX_B * Q8_ROW_BYTES).unwrap();

    // Invalid shape guard: batch * num_k_heads > GDN_CONV_QK_MAX_SLOTS (4096) -> 257 * 16 = 4112 must fail!
    let rc_bad = unsafe {
        ffi::barbatos_qwen4_gdn_conv_recurrence_norm_gate_q8_batch_fp16state_f32(
            d_qkv_raw.as_ptr() as *const f32,
            d_conv_w.as_ptr() as *const f32,
            d_conv_ptrs.as_ptr() as *const u64,
            d_alpha.as_ptr() as *const f32,
            d_beta.as_ptr() as *const f32,
            d_ssm_a.as_ptr() as *const f32,
            d_dt.as_ptr() as *const f32,
            d_ssm_ptrs.as_ptr() as *const u64,
            d_z.as_ptr() as *const f32,
            d_nw.as_ptr() as *const f32,
            d_q8_fused.as_mut_ptr(),
            1e-6,
            257,
            NK as i32,
            NV as i32,
            D as i32,
            stream.raw(),
        )
    };
    assert_ne!(rc_bad, 0, "gdn fused must reject batch*nk > 4096");

    for &batch in &BENCH_BATCHES {
        let conv_bytes = batch * CONV_ELEMS * 4;

        // Pass 1: unfused reference for 2 consecutive steps (so step 2 reads non-zero INT16 state).
        d_conv_slab
            .copy_from_host_async(&conv_init_bytes[..conv_bytes], &stream)
            .unwrap();
        d_ssm_slab.zero_async(&stream).unwrap();
        stream.sync().unwrap();
        for _step in 0..2 {
            check(unsafe {
                ffi::barbatos_qwen4_gdn_conv1d_silu_batch_f32(
                    d_qkv_raw.as_ptr() as *const f32,
                    d_conv_w.as_ptr() as *const f32,
                    d_conv_ptrs.as_ptr() as *const u64,
                    d_qkv_silu.as_mut_ptr() as *mut f32,
                    batch as i32,
                    CONV_DIM as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_qwen4_gdn_recurrence_norm_gate_q8_batch_fp16state_f32(
                    d_qkv_silu.as_ptr() as *const f32,
                    d_alpha.as_ptr() as *const f32,
                    d_beta.as_ptr() as *const f32,
                    d_ssm_a.as_ptr() as *const f32,
                    d_dt.as_ptr() as *const f32,
                    d_ssm_ptrs.as_ptr() as *const u64,
                    d_z.as_ptr() as *const f32,
                    d_nw.as_ptr() as *const f32,
                    d_q8_ref.as_mut_ptr(),
                    1e-6,
                    batch as i32,
                    NK as i32,
                    NV as i32,
                    D as i32,
                    stream.raw(),
                )
            })
            .unwrap();
        }
        stream.sync().unwrap();
        let ref_out = dequant_q8_1(&read_bytes(&d_q8_ref, batch * Q8_ROW_BYTES, &stream));
        let conv_ref_after = read_f32(&d_conv_slab, batch * CONV_ELEMS, &stream);

        // Pass 2: fused conv+recurrence for 2 consecutive steps from identical initial state.
        d_conv_slab
            .copy_from_host_async(&conv_init_bytes[..conv_bytes], &stream)
            .unwrap();
        d_ssm_slab.zero_async(&stream).unwrap();
        stream.sync().unwrap();
        for _step in 0..2 {
            check(unsafe {
                ffi::barbatos_qwen4_gdn_conv_recurrence_norm_gate_q8_batch_fp16state_f32(
                    d_qkv_raw.as_ptr() as *const f32,
                    d_conv_w.as_ptr() as *const f32,
                    d_conv_ptrs.as_ptr() as *const u64,
                    d_alpha.as_ptr() as *const f32,
                    d_beta.as_ptr() as *const f32,
                    d_ssm_a.as_ptr() as *const f32,
                    d_dt.as_ptr() as *const f32,
                    d_ssm_ptrs.as_ptr() as *const u64,
                    d_z.as_ptr() as *const f32,
                    d_nw.as_ptr() as *const f32,
                    d_q8_fused.as_mut_ptr(),
                    1e-6,
                    batch as i32,
                    NK as i32,
                    NV as i32,
                    D as i32,
                    stream.raw(),
                )
            })
            .unwrap();
        }
        stream.sync().unwrap();

        let fused_out = dequant_q8_1(&read_bytes(&d_q8_fused, batch * Q8_ROW_BYTES, &stream));
        let (err, rmax) = max_abs_diff(&fused_out, &ref_out);
        assert!(
            err < 1.5e-2 * rmax.max(1.0),
            "gdn fused B={batch} err={err}"
        );

        // Verify conv state writeback matches unfused exactly across all B lanes!
        let conv_fused_after = read_f32(&d_conv_slab, batch * CONV_ELEMS, &stream);
        let (cerr, _) = max_abs_diff(&conv_fused_after, &conv_ref_after);
        assert!(cerr < 1e-6, "gdn fused conv state diff B={batch}: {cerr:e}");

        // CUDA Graph capture & replay from identical initial state -> exact 0.0e0 diff!
        d_conv_slab
            .copy_from_host_async(&conv_init_bytes[..conv_bytes], &stream)
            .unwrap();
        d_ssm_slab.zero_async(&stream).unwrap();
        stream.sync().unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_gdn_conv_recurrence_norm_gate_q8_batch_fp16state_f32(
                d_qkv_raw.as_ptr() as *const f32,
                d_conv_w.as_ptr() as *const f32,
                d_conv_ptrs.as_ptr() as *const u64,
                d_alpha.as_ptr() as *const f32,
                d_beta.as_ptr() as *const f32,
                d_ssm_a.as_ptr() as *const f32,
                d_dt.as_ptr() as *const f32,
                d_ssm_ptrs.as_ptr() as *const u64,
                d_z.as_ptr() as *const f32,
                d_nw.as_ptr() as *const f32,
                d_q8_fused.as_mut_ptr(),
                1e-6,
                batch as i32,
                NK as i32,
                NV as i32,
                D as i32,
                stream.raw(),
            )
        })
        .unwrap();
        stream.sync().unwrap();
        let eager_step1 = dequant_q8_1(&read_bytes(&d_q8_fused, batch * Q8_ROW_BYTES, &stream));

        d_conv_slab
            .copy_from_host_async(&conv_init_bytes[..conv_bytes], &stream)
            .unwrap();
        d_ssm_slab.zero_async(&stream).unwrap();
        stream.sync().unwrap();
        let graph = capture_and_replay_once(&stream, || {
            check(unsafe {
                ffi::barbatos_qwen4_gdn_conv_recurrence_norm_gate_q8_batch_fp16state_f32(
                    d_qkv_raw.as_ptr() as *const f32,
                    d_conv_w.as_ptr() as *const f32,
                    d_conv_ptrs.as_ptr() as *const u64,
                    d_alpha.as_ptr() as *const f32,
                    d_beta.as_ptr() as *const f32,
                    d_ssm_a.as_ptr() as *const f32,
                    d_dt.as_ptr() as *const f32,
                    d_ssm_ptrs.as_ptr() as *const u64,
                    d_z.as_ptr() as *const f32,
                    d_nw.as_ptr() as *const f32,
                    d_q8_fused.as_mut_ptr(),
                    1e-6,
                    batch as i32,
                    NK as i32,
                    NV as i32,
                    D as i32,
                    stream.raw(),
                )
            })
            .unwrap();
        });
        let graph_step1 = dequant_q8_1(&read_bytes(&d_q8_fused, batch * Q8_ROW_BYTES, &stream));
        let (gdiff, _) = max_abs_diff(&graph_step1, &eager_step1);
        assert_eq!(gdiff, 0.0, "gdn fused graph diff B={batch}");

        let us = bench_gpu_us(&stream, 5, 30, || {
            graph.launch(&stream).unwrap();
        });
        println!(
            "[scale128][gdn_fused_int16] B={batch:3} us={us:6.1} | err={err:.2e} conv_err={cerr:.1e} graph_diff={gdiff:.1e}"
        );
    }
}

// ============================================================================
// 5. device.cu `sample_topkp` (`kSplitMaxRows = 128`, `rows = 64, 96, 128`)
// ============================================================================
#[test]
fn scale_128_sample_topkp_parity_graph_and_bench() {
    if !has_cuda_gpu() {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    const MAX_R: usize = 128;
    const VOCAB: usize = 32768; // >= kSplitMinVocab (8192) -> exercises kSplitMaxRows=128 split path!

    let mut rng = Rng::new(0x1280_0900);
    let mut logits_h = rng.vec(MAX_R * VOCAB, 1.5);
    // Inject distinct dominant peaks per row so both greedy and top-k/top-p sampling are well-defined.
    let mut expected_argmax = vec![0i32; MAX_R];
    for r in 0..MAX_R {
        let peak = (r * 251 + 17) % VOCAB;
        logits_h[r * VOCAB + peak] = 12.0 + (r as f32) * 0.01;
        // Add a few strong runner-ups for top-k/top-p stochastic rows.
        for k in 1..6 {
            let alt = (peak + k * 97) % VOCAB;
            logits_h[r * VOCAB + alt] = 10.5 - (k as f32) * 0.2;
        }
        expected_argmax[r] = peak as i32;
    }

    let d_logits = upload_f32(&logits_h, &stream);
    let mut d_out = DeviceBuf::alloc(MAX_R * 4 + TAIL_BYTES).unwrap();
    let mut d_ref_one = DeviceBuf::alloc(4).unwrap();

    // Mix greedy rows (even) and top-k=20/top-p=0.9/min-p=0.05 rows (odd) with deterministic per-row seeds.
    let params_h: Vec<BarbatosTopKpParams> = (0..MAX_R)
        .map(|r| {
            if (r & 1) == 0 {
                BarbatosTopKpParams {
                    inv_temp: 0.0,
                    min_p: 0.0,
                    top_p: 1.0,
                    top_k: 1,
                    seed: 0x5555_0000 + r as u64,
                    per_row: 1,
                    pad: 0,
                }
            } else {
                BarbatosTopKpParams {
                    inv_temp: 1.0 / 0.7,
                    min_p: 0.05,
                    top_p: 0.9,
                    top_k: 20,
                    seed: 0xAAAA_0000 + r as u64,
                    per_row: 1,
                    pad: 0,
                }
            }
        })
        .collect();
    let d_params = upload(
        unsafe {
            std::slice::from_raw_parts(
                params_h.as_ptr() as *const u8,
                MAX_R * std::mem::size_of::<BarbatosTopKpParams>(),
            )
        },
        &stream,
    );

    // 1-row reference for all 128 rows.
    // Note: device.cu mixes `((uint64_t)(r + 1) * 0x9e3779b97f4a7c15ULL)` into `p_row->seed`,
    // so for 1-row (`r = 0`) parity against batch row `r`, pre-adjust the 1-row seed identically.
    let mut ref_ids = vec![0i32; MAX_R];
    let mut d_param_one = DeviceBuf::alloc(std::mem::size_of::<BarbatosTopKpParams>()).unwrap();
    for r in 0..MAX_R {
        let lp = unsafe { (d_logits.as_ptr() as *const f32).add(r * VOCAB) };
        let mut p1 = params_h[r];
        p1.seed =
            p1.seed ^ ((r as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15)) ^ 0x9e37_79b9_7f4a_7c15;
        d_param_one
            .copy_from_host_async(
                unsafe {
                    std::slice::from_raw_parts(
                        (&p1 as *const BarbatosTopKpParams) as *const u8,
                        std::mem::size_of::<BarbatosTopKpParams>(),
                    )
                },
                &stream,
            )
            .unwrap();
        check(unsafe {
            ffi::barbatos_sample_topkp_f32(
                lp,
                d_ref_one.as_mut_ptr() as *mut i32,
                1,
                VOCAB as i32,
                d_param_one.as_ptr(),
                stream.raw(),
            )
        })
        .unwrap();
        stream.sync().unwrap();
        ref_ids[r] = common::bytes_as_i32(&read_bytes(&d_ref_one, 4, &stream))[0];
        if (r & 1) == 0 {
            assert_eq!(ref_ids[r], expected_argmax[r], "greedy ref row={r}");
        }
    }

    for &rows in &BENCH_BATCHES {
        poison_buf(&mut d_out, &stream);
        check(unsafe {
            ffi::barbatos_sample_topkp_f32(
                d_logits.as_ptr() as *const f32,
                d_out.as_mut_ptr() as *mut i32,
                rows as i32,
                VOCAB as i32,
                d_params.as_ptr(),
                stream.raw(),
            )
        })
        .unwrap();
        stream.sync().unwrap();
        let got = common::bytes_as_i32(&read_bytes(&d_out, rows * 4, &stream));
        assert_eq!(
            &got[..],
            &ref_ids[..rows],
            "sample_topkp mismatch at rows={rows}"
        );
        check_tail("sample_topkp", &d_out, rows * 4, &stream);

        // CUDA Graph capture & replay: bit-exact match against eager!
        poison_buf(&mut d_out, &stream);
        let graph = capture_and_replay_once(&stream, || {
            check(unsafe {
                ffi::barbatos_sample_topkp_f32(
                    d_logits.as_ptr() as *const f32,
                    d_out.as_mut_ptr() as *mut i32,
                    rows as i32,
                    VOCAB as i32,
                    d_params.as_ptr(),
                    stream.raw(),
                )
            })
            .unwrap();
        });
        let graph_ids = common::bytes_as_i32(&read_bytes(&d_out, rows * 4, &stream));
        assert_eq!(graph_ids, got, "sample_topkp graph diff at rows={rows}");

        let us = bench_gpu_us(&stream, 5, 40, || {
            graph.launch(&stream).unwrap();
        });
        println!(
            "[scale128][sample_topkp_32k] B={rows:3} us={us:6.1} | exact_matches={rows}/{rows} graph_diff=0.0e0"
        );
    }
}

// ============================================================================
// 6. moe_overlay.cu NVFP4 W4A16 (`rows = 64, 96, 128`, default MOE_FP4_DECODE=0)
// ============================================================================
#[test]
fn scale_128_moe_overlay_nvfp4_parity_graph_and_bench() {
    if !has_cuda_gpu() {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    const MAX_R: usize = 128;
    const N_EMBD: usize = 2048;
    const N_FF: usize = 512;
    const K: usize = 8;
    const N_EXPERTS: usize = 256;
    const UNIQUE_BLOBS: usize = 8;

    let mut rng = Rng::new(0x1280_0A00);
    let x_h = rng.vec(MAX_R * N_EMBD, 0.35);
    let mut ids_h = Vec::with_capacity(MAX_R * K);
    let mut ws_h = Vec::with_capacity(MAX_R * K);
    for r in 0..MAX_R {
        for j in 0..K {
            // Spread across all 256 experts with realistic Zipf-ish reuse across lanes.
            let exp = ((r * 7 + j * 31 + (r / 4) * 3) % N_EXPERTS) as i32;
            ids_h.push(exp);
            ws_h.push(0.125f32 + ((j as f32) - 3.5) * 0.01);
        }
    }

    let nv_gu_row = (N_EMBD / 64) * 36;
    let nv_d_row = (N_FF / 64) * 36;
    let nv_blob_bytes = 2 * N_FF * nv_gu_row + N_EMBD * nv_d_row + 16;
    let mut nv_slab_h = vec![0u8; UNIQUE_BLOBS * nv_blob_bytes];
    let e4m3_scales: [u8; 4] = [0x28, 0x2C, 0x30, 0x34];
    for e in 0..UNIQUE_BLOBS {
        let base = e * nv_blob_bytes;
        let body = nv_blob_bytes - 16;
        for blk in 0..(body / 36) {
            let off = base + blk * 36;
            for s in 0..4 {
                nv_slab_h[off + s] = e4m3_scales[(e + blk + s) & 3];
            }
            for q in 0..32 {
                let lo = ((e * 3 + blk * 5 + q * 7) & 0x0F) as u8;
                let hi = ((e * 11 + blk * 3 + q * 13 + 1) & 0x0F) as u8;
                nv_slab_h[off + 4 + q] = (hi << 4) | lo;
            }
        }
        let tail = [0.25f32, 0.3f32, 0.2f32, 0.0f32];
        for (ti, tv) in tail.iter().enumerate() {
            nv_slab_h[base + body + ti * 4..base + body + (ti + 1) * 4]
                .copy_from_slice(&tv.to_le_bytes());
        }
    }

    let d_x = upload_f32(&x_h, &stream);
    let ids_bytes: Vec<u8> = ids_h.iter().flat_map(|v| v.to_le_bytes()).collect();
    let d_ids = upload(&ids_bytes, &stream);
    let d_ws = upload_f32(&ws_h, &stream);
    let d_slab = upload(&nv_slab_h, &stream);
    let ptrs_h: Vec<u64> = (0..N_EXPERTS)
        .map(|i| d_slab.device_addr() + ((i % UNIQUE_BLOBS) * nv_blob_bytes) as u64)
        .collect();
    let ptrs_bytes: Vec<u8> = ptrs_h.iter().flat_map(|v| v.to_le_bytes()).collect();
    let d_ptrs = upload(&ptrs_bytes, &stream);

    let mut d_gu = DeviceBuf::alloc(MAX_R * K * N_FF * 4).unwrap();
    let mut d_out_ref = DeviceBuf::alloc(MAX_R * N_EMBD * 4).unwrap();
    let mut d_out = DeviceBuf::alloc(MAX_R * N_EMBD * 4 + TAIL_BYTES).unwrap();
    let mut d_aux = DeviceBuf::alloc(16 * 1024 * 1024).unwrap();

    for &rows in &BENCH_BATCHES {
        // Unbucketed scalar reference (`scratch_q8_1 == null`).
        check(unsafe {
            ffi::barbatos_moe_forward_overlay(
                d_x.as_ptr() as *const f32,
                d_ids.as_ptr() as *const i32,
                d_ws.as_ptr() as *const f32,
                d_ptrs.as_ptr() as *const u64,
                d_gu.as_mut_ptr() as *mut f32,
                d_out_ref.as_mut_ptr() as *mut f32,
                std::ptr::null_mut(),
                rows as i32,
                N_EMBD as i32,
                N_FF as i32,
                K as i32,
                40,
                0.0,
                0.0,
                stream.raw(),
            )
        })
        .unwrap();
        stream.sync().unwrap();
        let ref_out = read_f32(&d_out_ref, rows * N_EMBD, &stream);

        poison_buf(&mut d_out, &stream);
        check(unsafe {
            ffi::barbatos_moe_forward_overlay(
                d_x.as_ptr() as *const f32,
                d_ids.as_ptr() as *const i32,
                d_ws.as_ptr() as *const f32,
                d_ptrs.as_ptr() as *const u64,
                d_gu.as_mut_ptr() as *mut f32,
                d_out.as_mut_ptr() as *mut f32,
                d_aux.as_mut_ptr(),
                rows as i32,
                N_EMBD as i32,
                N_FF as i32,
                K as i32,
                40,
                0.0,
                0.0,
                stream.raw(),
            )
        })
        .unwrap();
        stream.sync().unwrap();
        let got = read_f32(&d_out, rows * N_EMBD, &stream);
        let (err, rmax) = max_abs_diff(&got, &ref_out);
        assert!(
            err < 2.5e-2 * rmax.max(1.0),
            "moe_overlay nvfp4 rows={rows} err={err} rmax={rmax}"
        );
        check_tail("moe_overlay nvfp4", &d_out, rows * N_EMBD * 4, &stream);

        poison_buf(&mut d_out, &stream);
        let graph = capture_and_replay_once(&stream, || {
            check(unsafe {
                ffi::barbatos_moe_forward_overlay(
                    d_x.as_ptr() as *const f32,
                    d_ids.as_ptr() as *const i32,
                    d_ws.as_ptr() as *const f32,
                    d_ptrs.as_ptr() as *const u64,
                    d_gu.as_mut_ptr() as *mut f32,
                    d_out.as_mut_ptr() as *mut f32,
                    d_aux.as_mut_ptr(),
                    rows as i32,
                    N_EMBD as i32,
                    N_FF as i32,
                    K as i32,
                    40,
                    0.0,
                    0.0,
                    stream.raw(),
                )
            })
            .unwrap();
        });
        let g_out = read_f32(&d_out, rows * N_EMBD, &stream);
        let (gdiff, _) = max_abs_diff(&g_out, &got);
        assert!(
            gdiff <= 1e-4,
            "moe_overlay nvfp4 graph diff rows={rows}: {gdiff:e}"
        );

        let us = bench_gpu_us(&stream, 5, 25, || {
            graph.launch(&stream).unwrap();
        });
        println!(
            "[scale128][moe_nvfp4_w4a16] B={rows:3} us={us:6.1} | err={err:.2e} graph_diff={gdiff:.1e}"
        );
    }
}
