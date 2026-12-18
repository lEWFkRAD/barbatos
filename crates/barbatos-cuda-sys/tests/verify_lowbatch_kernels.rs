//! Parity, CUDA Graph replay, invalid-shape error checks, and micro-benchmarks for
//! Track D low-batch Blackwell SM-bound kernel optimizations:
//!   1. Lean vectorized NVFP4 grouped MoE (`rows = 2..=31`, `BARBATOS_QWEN4_MOE_LEAN_SMALL`)
//!   2. Q8_0 Dense, HC Down/Up, and Shared-Expert (`rows = 4` MMA gate & `rows = 9..=16` `N_TILES=2`, `BARBATOS_QWEN4_Q8_LOWBATCH_OPT`)
//!   3. GDN v-column split across 188 SMs (`BARBATOS_QWEN4_GDN_VSPLIT`, FP32 + scaled INT16, recurrence/log/commit/packed)

#![cfg(not(target_os = "macos"))]

mod common;

use barbatos_cuda_sys::{
    check, device_count, ffi, init_device, CudaStream, DeviceBuf, StreamCaptureGuard,
};
use common::{bytes_as_f32, f32_as_bytes};

/// Captures `n_unroll` launches into a single CUDA Graph and measures the minimum
/// per-launch time across `n_trials` replays. Using a captured graph eliminates
/// host launch overhead, and taking the minimum across short replays rejects
/// sporadic interference from live prod requests sharing the GPU.
fn bench_graph_us<F: FnMut(&CudaStream)>(
    stream: &CudaStream,
    n_unroll: usize,
    n_trials: usize,
    mut launch: F,
) -> f64 {
    let guard = StreamCaptureGuard::begin(stream).unwrap();
    for _ in 0..n_unroll {
        launch(stream);
    }
    let graph = guard.finish().unwrap();
    for _ in 0..3 {
        graph.launch(stream).unwrap();
    }
    stream.sync().unwrap();
    let mut best_us = f64::INFINITY;
    for trial in 0..n_trials {
        if trial > 0 {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        let t0 = std::time::Instant::now();
        graph.launch(stream).unwrap();
        stream.sync().unwrap();
        let us = t0.elapsed().as_secs_f64() * 1e6 / n_unroll as f64;
        if us < best_us {
            best_us = us;
        }
    }
    best_us
}

fn lcg_next(state: &mut u64) -> u32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 32) as u32
}

fn lcg_f32(state: &mut u64, scale: f32) -> f32 {
    let u = lcg_next(state);
    (((u as f64) / (u32::MAX as f64)) as f32 * 2.0 - 1.0) * scale
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7fffff;
    if exp == 255 {
        return sign | 0x7c00 | if mant != 0 { 1 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        return sign;
    }
    let r = mant + 0x1000;
    if r >= 0x800000 {
        sign | (((e + 1) as u16) << 10)
    } else {
        sign | ((e as u16) << 10) | ((r >> 13) as u16)
    }
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as i32;
    let mant = (h & 0x03ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        return f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f800000 | (mant << 13));
    }
    f32::from_bits(sign | (((exp - 15 + 127) as u32) << 23) | (mant << 13))
}

fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

fn build_q8_0_soa(out_dim: usize, in_dim: usize, seed: u64) -> (Vec<u8>, Vec<i8>, Vec<f32>) {
    let mut rng = seed;
    let n_blocks = in_dim / 32;
    let qs_bytes = out_dim * in_dim;
    let ds_bytes = out_dim * n_blocks * 2;
    let mut blob = vec![0u8; qs_bytes + ds_bytes];
    let mut qs_host = vec![0i8; out_dim * in_dim];
    let mut ds_host = vec![0.0f32; out_dim * n_blocks];
    for r in 0..out_dim {
        for b in 0..n_blocks {
            let d = 0.0004 + ((lcg_next(&mut rng) & 15) as f32) * 0.00015;
            let h = f32_to_f16_bits(d);
            let doff = qs_bytes + (r * n_blocks + b) * 2;
            blob[doff..doff + 2].copy_from_slice(&h.to_le_bytes());
            ds_host[r * n_blocks + b] = f16_bits_to_f32(h);
            for j in 0..32 {
                let q = (((lcg_next(&mut rng) % 121) as i32) - 60) as i8;
                blob[r * in_dim + b * 32 + j] = q as u8;
                qs_host[r * in_dim + b * 32 + j] = q;
            }
        }
    }
    (blob, qs_host, ds_host)
}

fn unpack_q8_1_from_gpu(raw: &[u8], rows: usize, in_dim: usize) -> (Vec<i8>, Vec<f32>) {
    let n_blocks = in_dim / 32;
    let mut xq = vec![0i8; rows * in_dim];
    let mut xd = vec![0.0f32; rows * n_blocks];
    for r in 0..rows {
        for b in 0..n_blocks {
            let off = (r * n_blocks + b) * 48;
            for j in 0..32 {
                xq[r * in_dim + b * 32 + j] = raw[off + j] as i8;
            }
            xd[r * n_blocks + b] =
                f32::from_le_bytes([raw[off + 32], raw[off + 33], raw[off + 34], raw[off + 35]]);
        }
    }
    (xq, xd)
}

fn q8_gemm_cpu_ref(
    qs: &[i8],
    ds: &[f32],
    xq: &[i8],
    xd: &[f32],
    rows: usize,
    out_dim: usize,
    in_dim: usize,
) -> Vec<f32> {
    let n_blocks = in_dim / 32;
    let mut out = vec![0.0f32; rows * out_dim];
    for r in 0..rows {
        for m in 0..out_dim {
            let mut acc = 0.0f32;
            for b in 0..n_blocks {
                let mut dot = 0i32;
                let wbase = m * in_dim + b * 32;
                let xbase = r * in_dim + b * 32;
                for j in 0..32 {
                    dot += (qs[wbase + j] as i32) * (xq[xbase + j] as i32);
                }
                acc += ds[m * n_blocks + b] * xd[r * n_blocks + b] * (dot as f32);
            }
            out[r * out_dim + m] = acc;
        }
    }
    out
}

fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

#[allow(clippy::too_many_arguments)]
fn gdn_cpu_step(
    state: &mut [f32], // [num_v_heads, 128, 128]
    qkv: &[f32],       // [conv_dim]
    alpha: &[f32],     // [num_v_heads]
    beta_raw: &[f32],  // [num_v_heads]
    ssm_a: &[f32],     // [num_v_heads]
    dt_bias: &[f32],   // [num_v_heads]
    num_k_heads: usize,
    num_v_heads: usize,
    out_row: &mut [f32],
) {
    let q_scale = 1.0f32 / (128.0f32).sqrt();
    for hv in 0..num_v_heads {
        let hk = hv % num_k_heads;
        let q_off = hk * 128;
        let k_off = num_k_heads * 128 + hk * 128;
        let v_off = num_k_heads * 2 * 128 + hv * 128;

        let mut q_sq = 0.0f32;
        let mut k_sq = 0.0f32;
        for i in 0..128 {
            q_sq += qkv[q_off + i] * qkv[q_off + i];
            k_sq += qkv[k_off + i] * qkv[k_off + i];
        }
        let q_inv = (q_sq + 1e-6).sqrt().recip() * q_scale;
        let k_inv = (k_sq + 1e-6).sqrt().recip();

        let mut sq = [0.0f32; 128];
        let mut sk = [0.0f32; 128];
        for i in 0..128 {
            sq[i] = qkv[q_off + i] * q_inv;
            sk[i] = qkv[k_off + i] * k_inv;
        }
        let decay = (ssm_a[hv] * softplus_f32(alpha[hv] + dt_bias[hv])).exp();
        let beta = sigmoid_f32(beta_raw[hv]);
        let st = &mut state[hv * 128 * 128..(hv + 1) * 128 * 128];

        let mut kv_mem = [0.0f32; 128];
        for k in 0..128 {
            let s_k = sk[k];
            for v in 0..128 {
                let val = st[k * 128 + v] * decay;
                st[k * 128 + v] = val;
                kv_mem[v] += val * s_k;
            }
        }
        let mut delta = [0.0f32; 128];
        for v in 0..128 {
            delta[v] = (qkv[v_off + v] - kv_mem[v]) * beta;
        }
        let mut ov = [0.0f32; 128];
        for k in 0..128 {
            let s_k = sk[k];
            let s_q = sq[k];
            for v in 0..128 {
                let val = st[k * 128 + v] + s_k * delta[v];
                st[k * 128 + v] = val;
                ov[v] += val * s_q;
            }
        }
        out_row[hv * 128..(hv + 1) * 128].copy_from_slice(&ov);
    }
}

#[test]
fn track1_lean_nvfp4_moe_parity_graph_and_bench() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    const N_EMBD: usize = 2048;
    const N_FF: usize = 512;
    const K: usize = 8;
    const N_EXP: usize = 256;

    // Invalid shape error checks
    let rc_bad_embd = unsafe {
        ffi::barbatos_moe_forward_overlay(
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            4,
            63,
            512,
            8,
            40,
            0.0,
            0.0,
            stream.raw(),
        )
    };
    assert_ne!(rc_bad_embd, 0, "unaligned n_embd=63 must return error");
    let rc_bad_k = unsafe {
        ffi::barbatos_moe_forward_overlay(
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            4,
            2048,
            512,
            0,
            40,
            0.0,
            0.0,
            stream.raw(),
        )
    };
    assert_ne!(rc_bad_k, 0, "k=0 must return error");

    // Allocate 16 distinct NVFP4 expert blobs (~27 MiB VRAM total, prod-safe!) and map 256 experts -> 16 blobs
    let nv_gu_row = (N_EMBD / 64) * 36;
    let nv_d_row = (N_FF / 64) * 36;
    let body_bytes = 2 * N_FF * nv_gu_row + N_EMBD * nv_d_row;
    let nv_blob_bytes = (body_bytes + 16 + 255) & !255;
    let n_distinct = 16usize;
    let mut rng: u64 = 0x1122_3344_5566_7788;
    let e4m3_scales: [u8; 8] = [0x24, 0x28, 0x2C, 0x30, 0x32, 0x34, 0x36, 0x38];
    let mut slab_h = vec![0u8; n_distinct * nv_blob_bytes];
    for e in 0..n_distinct {
        let base = e * nv_blob_bytes;
        for blk in 0..(body_bytes / 36) {
            let off = base + blk * 36;
            for s in 0..4 {
                slab_h[off + s] = e4m3_scales[(lcg_next(&mut rng) as usize) & 7];
            }
            for q in 0..32 {
                slab_h[off + 4 + q] = (lcg_next(&mut rng) & 0xFF) as u8;
            }
        }
        for (ti, tv) in [0.15f32, 0.18, 0.12, 0.0].iter().enumerate() {
            slab_h[base + body_bytes + ti * 4..base + body_bytes + (ti + 1) * 4]
                .copy_from_slice(&tv.to_le_bytes());
        }
    }
    let mut d_slab = DeviceBuf::alloc(slab_h.len()).unwrap();
    d_slab.copy_from_host_async(&slab_h, &stream).unwrap();
    let slab_base = d_slab.as_ptr() as u64;
    let ptrs_h: Vec<u64> = (0..N_EXP)
        .map(|e| slab_base + ((e % n_distinct) * nv_blob_bytes) as u64)
        .collect();
    let mut d_ptrs = DeviceBuf::alloc(N_EXP * 8).unwrap();
    d_ptrs
        .copy_from_host_async(
            unsafe { std::slice::from_raw_parts(ptrs_h.as_ptr() as *const u8, ptrs_h.len() * 8) },
            &stream,
        )
        .unwrap();

    let mut d_scratch_gu = DeviceBuf::alloc(32 * K * N_FF * 4).unwrap();
    let mut d_aux = DeviceBuf::alloc(8 * 1024 * 1024).unwrap();

    // Parity across rows = 2, 4, 8, 12, 16, 18, 24, 31 (both sparse cnt=1..2 AND hot cnt=5..8!)
    for &(rows, skewed, softcap) in &[
        (2usize, false, 0.0f32),
        (4, false, 0.0),
        (4, false, 10.0),
        (8, false, 0.0),
        (12, false, 0.0),
        (12, true, 0.0),
        (16, true, 10.0),
        (18, true, 0.0),
        (24, false, 0.0),
        (31, true, 0.0),
    ] {
        let mut x_h = vec![0.0f32; rows * N_EMBD];
        for v in &mut x_h {
            *v = lcg_f32(&mut rng, 0.6);
        }
        let mut ids_h = vec![0i32; rows * K];
        let mut ws_h = vec![0.0f32; rows * K];
        for r in 0..rows {
            let mut used = std::collections::HashSet::new();
            for j in 0..K {
                let mut e = if skewed && j == 0 && r < 8 {
                    0 // forces cnt = min(8, rows)
                } else if skewed && j == 1 && r < 5 {
                    1 // forces cnt = min(5, rows)
                } else if skewed && j == 2 && r < 3 {
                    2 // forces cnt = 3
                } else {
                    (lcg_next(&mut rng) as usize) % N_EXP
                };
                while !used.insert(e) {
                    e = (e + 1) % N_EXP;
                }
                ids_h[r * K + j] = e as i32;
                ws_h[r * K + j] = 0.08 + 0.015 * (j as f32);
            }
        }

        let mut d_x = DeviceBuf::alloc(x_h.len() * 4).unwrap();
        let mut d_ids = DeviceBuf::alloc(ids_h.len() * 4).unwrap();
        let mut d_ws = DeviceBuf::alloc(ws_h.len() * 4).unwrap();
        let mut d_out_ref = DeviceBuf::alloc(rows * N_EMBD * 4).unwrap();
        let mut d_out_opt = DeviceBuf::alloc(rows * N_EMBD * 4).unwrap();
        let mut d_out_graph = DeviceBuf::alloc(rows * N_EMBD * 4).unwrap();

        d_x.copy_from_host_async(f32_as_bytes(&x_h), &stream)
            .unwrap();
        let ids_b: Vec<u8> = ids_h.iter().flat_map(|v| v.to_le_bytes()).collect();
        d_ids.copy_from_host_async(&ids_b, &stream).unwrap();
        d_ws.copy_from_host_async(f32_as_bytes(&ws_h), &stream)
            .unwrap();

        // Reference (scratch_q8_1 = null)
        check(unsafe {
            ffi::barbatos_moe_forward_overlay(
                d_x.as_ptr() as *const f32,
                d_ids.as_ptr() as *const i32,
                d_ws.as_ptr() as *const f32,
                d_ptrs.as_ptr() as *const u64,
                d_scratch_gu.as_mut_ptr() as *mut f32,
                d_out_ref.as_mut_ptr() as *mut f32,
                std::ptr::null_mut(),
                rows as i32,
                N_EMBD as i32,
                N_FF as i32,
                K as i32,
                40,
                softcap,
                softcap,
                stream.raw(),
            )
        })
        .unwrap();

        // Lean / optimized path
        check(unsafe {
            ffi::barbatos_moe_forward_overlay(
                d_x.as_ptr() as *const f32,
                d_ids.as_ptr() as *const i32,
                d_ws.as_ptr() as *const f32,
                d_ptrs.as_ptr() as *const u64,
                d_scratch_gu.as_mut_ptr() as *mut f32,
                d_out_opt.as_mut_ptr() as *mut f32,
                d_aux.as_mut_ptr(),
                rows as i32,
                N_EMBD as i32,
                N_FF as i32,
                K as i32,
                40,
                softcap,
                softcap,
                stream.raw(),
            )
        })
        .unwrap();

        let mut ref_b = vec![0u8; rows * N_EMBD * 4];
        let mut opt_b = vec![0u8; rows * N_EMBD * 4];
        d_out_ref.copy_to_host_async(&mut ref_b, &stream).unwrap();
        d_out_opt.copy_to_host_async(&mut opt_b, &stream).unwrap();
        stream.sync().unwrap();

        let rf = bytes_as_f32(&ref_b);
        let op = bytes_as_f32(&opt_b);
        let mut max_err = 0.0f32;
        let mut max_abs = 0.0f32;
        for i in 0..rf.len() {
            assert!(rf[i].is_finite() && op[i].is_finite());
            max_abs = max_abs.max(rf[i].abs());
            max_err = max_err.max((rf[i] - op[i]).abs());
        }
        assert!(max_abs > 1e-3, "rows={rows} ref unexpectedly near zero");
        assert!(
            max_err < 0.015 * max_abs.max(1.0),
            "NVFP4 MoE parity failed rows={rows} skewed={skewed} softcap={softcap}: max_err={max_err:.6} max_abs={max_abs:.4}"
        );

        // CUDA Graph capture + replay parity on rows=4 and rows=12
        if (rows == 4 && softcap == 0.0) || (rows == 12 && !skewed) {
            let guard = StreamCaptureGuard::begin(&stream).unwrap();
            check(unsafe {
                ffi::barbatos_moe_forward_overlay(
                    d_x.as_ptr() as *const f32,
                    d_ids.as_ptr() as *const i32,
                    d_ws.as_ptr() as *const f32,
                    d_ptrs.as_ptr() as *const u64,
                    d_scratch_gu.as_mut_ptr() as *mut f32,
                    d_out_graph.as_mut_ptr() as *mut f32,
                    d_aux.as_mut_ptr(),
                    rows as i32,
                    N_EMBD as i32,
                    N_FF as i32,
                    K as i32,
                    40,
                    softcap,
                    softcap,
                    stream.raw(),
                )
            })
            .unwrap();
            let graph = guard.finish().unwrap();
            graph.launch(&stream).unwrap();
            let mut gr_b = vec![0u8; rows * N_EMBD * 4];
            d_out_graph.copy_to_host_async(&mut gr_b, &stream).unwrap();
            stream.sync().unwrap();
            let gr = bytes_as_f32(&gr_b);
            let mut g_err = 0.0f32;
            for i in 0..op.len() {
                g_err = g_err.max((op[i] - gr[i]).abs());
            }
            assert!(
                g_err < 1e-4,
                "NVFP4 MoE CUDA Graph replay mismatch rows={rows}: g_err={g_err}"
            );
        }

        // Micro-benchmark at rows = 4, 8, 12, 16, 24 (non-skewed, softcap=0)
        if !skewed && softcap == 0.0 && matches!(rows, 4 | 8 | 12 | 16 | 24) {
            let us = bench_graph_us(&stream, 10, 15, |s| {
                check(unsafe {
                    ffi::barbatos_moe_forward_overlay(
                        d_x.as_ptr() as *const f32,
                        d_ids.as_ptr() as *const i32,
                        d_ws.as_ptr() as *const f32,
                        d_ptrs.as_ptr() as *const u64,
                        d_scratch_gu.as_mut_ptr() as *mut f32,
                        d_out_opt.as_mut_ptr() as *mut f32,
                        d_aux.as_mut_ptr(),
                        rows as i32,
                        N_EMBD as i32,
                        N_FF as i32,
                        K as i32,
                        40,
                        0.0,
                        0.0,
                        s.raw(),
                    )
                })
                .unwrap();
            });
            eprintln!(
                "BENCH NVFP4_MOE rows={rows:2}: {us:6.1} us/layer ({:.3} ms x 36L) | max_err={max_err:.5} max_abs={max_abs:.3}",
                us * 36.0 / 1000.0
            );
        }
    }
}

#[test]
fn track2_q8_dense_hc_shexp_parity_graph_and_bench() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();
    let mut rng: u64 = 0x2233_4455_6677_8899;

    // --- 2A: Dense Q8_0 GEMM (`ssm_out`/`attn_output` [2048, 4096] + [2048, 2048]) ---
    for &(out_dim, in_dim) in &[(2048usize, 4096usize), (2048, 2048)] {
        let (w_blob, w_qs, w_ds) = build_q8_0_soa(out_dim, in_dim, 0xAA00 + in_dim as u64);
        let mut d_w = DeviceBuf::alloc(w_blob.len()).unwrap();
        d_w.copy_from_host_async(&w_blob, &stream).unwrap();

        for &rows in &[4usize, 8, 12, 16, 18] {
            let mut x_h = vec![0.0f32; rows * in_dim];
            for v in &mut x_h {
                *v = lcg_f32(&mut rng, 0.8);
            }
            let mut d_x = DeviceBuf::alloc(x_h.len() * 4).unwrap();
            let mut d_q8 = DeviceBuf::alloc(rows * (in_dim / 32) * 48).unwrap();
            let mut d_out = DeviceBuf::alloc(rows * out_dim * 4).unwrap();
            let mut d_out_gr = DeviceBuf::alloc(rows * out_dim * 4).unwrap();
            d_x.copy_from_host_async(f32_as_bytes(&x_h), &stream)
                .unwrap();

            check(unsafe {
                ffi::barbatos_quantize_q8_1_f32(
                    d_x.as_ptr() as *const f32,
                    d_q8.as_mut_ptr(),
                    rows as i32,
                    in_dim as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    d_w.as_ptr(),
                    d_q8.as_ptr(),
                    d_out.as_mut_ptr() as *mut f32,
                    rows as i32,
                    out_dim as i32,
                    in_dim as i32,
                    stream.raw(),
                )
            })
            .unwrap();

            let mut q8_b = vec![0u8; rows * (in_dim / 32) * 48];
            let mut out_b = vec![0u8; rows * out_dim * 4];
            d_q8.copy_to_host_async(&mut q8_b, &stream).unwrap();
            d_out.copy_to_host_async(&mut out_b, &stream).unwrap();
            stream.sync().unwrap();
            let (xq, xd) = unpack_q8_1_from_gpu(&q8_b, rows, in_dim);
            let ref_out = q8_gemm_cpu_ref(&w_qs, &w_ds, &xq, &xd, rows, out_dim, in_dim);
            let got = bytes_as_f32(&out_b);
            let mut max_err = 0.0f32;
            for i in 0..ref_out.len() {
                max_err = max_err.max((ref_out[i] - got[i]).abs());
            }
            assert!(
                max_err < 1e-4,
                "Q8 dense [{out_dim}x{in_dim}] rows={rows} parity failed: max_err={max_err}"
            );

            // CUDA Graph capture/replay on rows=4 and rows=12
            if out_dim == 2048 && in_dim == 4096 && (rows == 4 || rows == 12) {
                let guard = StreamCaptureGuard::begin(&stream).unwrap();
                check(unsafe {
                    ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        d_w.as_ptr(),
                        d_q8.as_ptr(),
                        d_out_gr.as_mut_ptr() as *mut f32,
                        rows as i32,
                        out_dim as i32,
                        in_dim as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
                let graph = guard.finish().unwrap();
                graph.launch(&stream).unwrap();
                let mut gr_b = vec![0u8; rows * out_dim * 4];
                d_out_gr.copy_to_host_async(&mut gr_b, &stream).unwrap();
                stream.sync().unwrap();
                assert_eq!(out_b, gr_b, "Q8 dense graph replay not bit-identical");
            }

            if out_dim == 2048 && in_dim == 4096 && matches!(rows, 4 | 12 | 18) {
                let us = bench_graph_us(&stream, 20, 15, |s| {
                    check(unsafe {
                        ffi::barbatos_q8_0_soa_gemm_preq_f32(
                            d_w.as_ptr(),
                            d_q8.as_ptr(),
                            d_out.as_mut_ptr() as *mut f32,
                            rows as i32,
                            out_dim as i32,
                            in_dim as i32,
                            s.raw(),
                        )
                    })
                    .unwrap();
                });
                eprintln!(
                    "BENCH Q8_DENSE [2048x4096] rows={rows:2}: {us:5.1} us (max_err={max_err:.6})"
                );
            }
        }
    }

    // --- 2B: HC Down + HC Up (`lowrank=256, h_dim=2048, hc_count=4, hc_dim=8192`) ---
    const H_DIM: usize = 2048;
    const HC_COUNT: usize = 4;
    const HC_DIM: usize = H_DIM * HC_COUNT;
    const LOWRANK: usize = 256;

    let (down_blob, down_qs, down_ds) = build_q8_0_soa(LOWRANK, HC_DIM, 0xBB01);
    let (up_blob, up_qs, up_ds) = build_q8_0_soa(HC_DIM, LOWRANK, 0xBB02);
    let inj_bf16: Vec<u16> = (0..HC_COUNT * HC_DIM)
        .map(|_| f32_to_bf16_bits(lcg_f32(&mut rng, 0.05)))
        .collect();
    let mut d_down = DeviceBuf::alloc(down_blob.len()).unwrap();
    let mut d_up = DeviceBuf::alloc(up_blob.len()).unwrap();
    let mut d_inj = DeviceBuf::alloc(inj_bf16.len() * 2).unwrap();
    d_down.copy_from_host_async(&down_blob, &stream).unwrap();
    d_up.copy_from_host_async(&up_blob, &stream).unwrap();
    let inj_b: Vec<u8> = inj_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
    d_inj.copy_from_host_async(&inj_b, &stream).unwrap();

    for &rows in &[4usize, 8, 12, 16, 18] {
        let mut hnorm_h = vec![0.0f32; rows * HC_DIM];
        for v in &mut hnorm_h {
            *v = lcg_f32(&mut rng, 0.5);
        }
        let mut d_hnorm = DeviceBuf::alloc(hnorm_h.len() * 4).unwrap();
        let mut d_hq8 = DeviceBuf::alloc(rows * (HC_DIM / 32) * 48).unwrap();
        let mut d_z = DeviceBuf::alloc(rows * LOWRANK * 4).unwrap();
        let mut d_inj_out = DeviceBuf::alloc(rows * HC_COUNT * 4).unwrap();
        let mut d_mixed = DeviceBuf::alloc(rows * H_DIM * 4).unwrap();
        let mut d_mq8 = DeviceBuf::alloc(rows * (H_DIM / 32) * 48).unwrap();
        d_hnorm
            .copy_from_host_async(f32_as_bytes(&hnorm_h), &stream)
            .unwrap();

        check(unsafe {
            ffi::barbatos_quantize_q8_1_f32(
                d_hnorm.as_ptr() as *const f32,
                d_hq8.as_mut_ptr(),
                rows as i32,
                HC_DIM as i32,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_hc_down_q8_silu_inject_multi_f32(
                d_down.as_ptr(),
                d_inj.as_ptr() as *const u16,
                d_hq8.as_ptr(),
                d_hnorm.as_ptr() as *const f32,
                d_z.as_mut_ptr() as *mut f32,
                d_inj_out.as_mut_ptr() as *mut f32,
                rows as i32,
                LOWRANK as i32,
                HC_DIM as i32,
                HC_COUNT as i32,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_hc_up_q8_mix_q8_multi_f32(
                d_up.as_ptr(),
                d_z.as_ptr() as *const f32,
                d_hnorm.as_ptr() as *const f32,
                d_mixed.as_mut_ptr() as *mut f32,
                d_mq8.as_mut_ptr(),
                rows as i32,
                H_DIM as i32,
                LOWRANK as i32,
                stream.raw(),
            )
        })
        .unwrap();

        let mut hq8_b = vec![0u8; rows * (HC_DIM / 32) * 48];
        let mut z_b = vec![0u8; rows * LOWRANK * 4];
        let mut inj_ob = vec![0u8; rows * HC_COUNT * 4];
        let mut mix_b = vec![0u8; rows * H_DIM * 4];
        d_hq8.copy_to_host_async(&mut hq8_b, &stream).unwrap();
        d_z.copy_to_host_async(&mut z_b, &stream).unwrap();
        d_inj_out.copy_to_host_async(&mut inj_ob, &stream).unwrap();
        d_mixed.copy_to_host_async(&mut mix_b, &stream).unwrap();
        stream.sync().unwrap();

        let (hq, hd) = unpack_q8_1_from_gpu(&hq8_b, rows, HC_DIM);
        let z_raw = q8_gemm_cpu_ref(&down_qs, &down_ds, &hq, &hd, rows, LOWRANK, HC_DIM);
        let z_ref: Vec<f32> = z_raw
            .iter()
            .map(|&v| silu_f32(v / HC_COUNT as f32))
            .collect();
        let mut inj_ref = vec![0.0f32; rows * HC_COUNT];
        for r in 0..rows {
            for s in 0..HC_COUNT {
                let mut acc = 0.0f32;
                for i in 0..HC_DIM {
                    acc += bf16_bits_to_f32(inj_bf16[s * HC_DIM + i]) * hnorm_h[r * HC_DIM + i];
                }
                inj_ref[r * HC_COUNT + s] = acc;
            }
        }
        // Quantize z_ref on CPU matching HC up's strict IEEE quantization
        let n_zb = LOWRANK / 32;
        let mut zq = vec![0i8; rows * LOWRANK];
        let mut zd = vec![0.0f32; rows * n_zb];
        for r in 0..rows {
            for b in 0..n_zb {
                let base = r * LOWRANK + b * 32;
                let amax = z_ref[base..base + 32]
                    .iter()
                    .map(|v| v.abs())
                    .fold(0.0f32, f32::max);
                let d = if amax > 1e-30 { amax / 127.0 } else { 0.0 };
                let inv_d = if amax > 1e-30 { 127.0 / amax } else { 0.0 };
                zd[r * n_zb + b] = d;
                for j in 0..32 {
                    zq[base + j] = (z_ref[base + j] * inv_d)
                        .round_ties_even()
                        .clamp(-127.0, 127.0) as i8;
                }
            }
        }
        let up_logits = q8_gemm_cpu_ref(&up_qs, &up_ds, &zq, &zd, rows, HC_DIM, LOWRANK);
        let mut mixed_ref = vec![0.0f32; rows * H_DIM];
        for r in 0..rows {
            for c in 0..H_DIM {
                let mut m = 0.0f32;
                for s in 0..HC_COUNT {
                    m += sigmoid_f32(up_logits[r * HC_DIM + s * H_DIM + c])
                        * hnorm_h[r * HC_DIM + s * H_DIM + c];
                }
                mixed_ref[r * H_DIM + c] = m * 0.25;
            }
        }

        let z_got = bytes_as_f32(&z_b);
        let inj_got = bytes_as_f32(&inj_ob);
        let mix_got = bytes_as_f32(&mix_b);
        let z_err = z_ref
            .iter()
            .zip(&z_got)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let i_err = inj_ref
            .iter()
            .zip(&inj_got)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let m_err = mixed_ref
            .iter()
            .zip(&mix_got)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(z_err < 1e-4, "HC down rows={rows} z_err={z_err}");
        assert!(i_err < 1e-4, "HC down rows={rows} inj_err={i_err}");
        assert!(m_err < 1e-4, "HC up rows={rows} mix_err={m_err}");

        if rows == 4 || rows == 12 {
            let mut d_z_gr = DeviceBuf::alloc(rows * LOWRANK * 4).unwrap();
            let mut d_m_gr = DeviceBuf::alloc(rows * H_DIM * 4).unwrap();
            let guard = StreamCaptureGuard::begin(&stream).unwrap();
            check(unsafe {
                ffi::barbatos_qwen4_hc_down_q8_silu_inject_multi_f32(
                    d_down.as_ptr(),
                    d_inj.as_ptr() as *const u16,
                    d_hq8.as_ptr(),
                    d_hnorm.as_ptr() as *const f32,
                    d_z_gr.as_mut_ptr() as *mut f32,
                    d_inj_out.as_mut_ptr() as *mut f32,
                    rows as i32,
                    LOWRANK as i32,
                    HC_DIM as i32,
                    HC_COUNT as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_qwen4_hc_up_q8_mix_q8_multi_f32(
                    d_up.as_ptr(),
                    d_z_gr.as_ptr() as *const f32,
                    d_hnorm.as_ptr() as *const f32,
                    d_m_gr.as_mut_ptr() as *mut f32,
                    d_mq8.as_mut_ptr(),
                    rows as i32,
                    H_DIM as i32,
                    LOWRANK as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            let graph = guard.finish().unwrap();
            graph.launch(&stream).unwrap();
            let mut z_gr_b = vec![0u8; rows * LOWRANK * 4];
            let mut m_gr_b = vec![0u8; rows * H_DIM * 4];
            d_z_gr.copy_to_host_async(&mut z_gr_b, &stream).unwrap();
            d_m_gr.copy_to_host_async(&mut m_gr_b, &stream).unwrap();
            stream.sync().unwrap();
            assert_eq!(z_b, z_gr_b, "HC down graph replay mismatch");
            assert_eq!(mix_b, m_gr_b, "HC up graph replay mismatch");
        }

        if matches!(rows, 4 | 12 | 18) {
            let down_us = bench_graph_us(&stream, 20, 15, |s| {
                check(unsafe {
                    ffi::barbatos_qwen4_hc_down_q8_silu_inject_multi_f32(
                        d_down.as_ptr(),
                        d_inj.as_ptr() as *const u16,
                        d_hq8.as_ptr(),
                        d_hnorm.as_ptr() as *const f32,
                        d_z.as_mut_ptr() as *mut f32,
                        d_inj_out.as_mut_ptr() as *mut f32,
                        rows as i32,
                        LOWRANK as i32,
                        HC_DIM as i32,
                        HC_COUNT as i32,
                        s.raw(),
                    )
                })
                .unwrap();
            });
            let up_us = bench_graph_us(&stream, 20, 15, |s| {
                check(unsafe {
                    ffi::barbatos_qwen4_hc_up_q8_mix_q8_multi_f32(
                        d_up.as_ptr(),
                        d_z.as_ptr() as *const f32,
                        d_hnorm.as_ptr() as *const f32,
                        d_mixed.as_mut_ptr() as *mut f32,
                        d_mq8.as_mut_ptr(),
                        rows as i32,
                        H_DIM as i32,
                        LOWRANK as i32,
                        s.raw(),
                    )
                })
                .unwrap();
            });
            eprintln!(
                "BENCH HC rows={rows:2}: down={down_us:5.1} us, up={up_us:5.1} us (z_err={z_err:.2e}, m_err={m_err:.2e})"
            );
        }
    }

    // --- 2C: Shared-Expert Fused Multi (`out_dim=2048, n_ff=512, in_dim=2048`) ---
    const N_FF: usize = 512;
    let (wg_blob, wg_qs, wg_ds) = build_q8_0_soa(N_FF, H_DIM, 0xCC01);
    let (wu_blob, wu_qs, wu_ds) = build_q8_0_soa(N_FF, H_DIM, 0xCC02);
    let (wd_blob, wd_qs, wd_ds) = build_q8_0_soa(H_DIM, N_FF, 0xCC03);
    let gi_bf16: Vec<u16> = (0..H_DIM)
        .map(|_| f32_to_bf16_bits(lcg_f32(&mut rng, 0.1)))
        .collect();
    let mut d_wg = DeviceBuf::alloc(wg_blob.len()).unwrap();
    let mut d_wu = DeviceBuf::alloc(wu_blob.len()).unwrap();
    let mut d_wd = DeviceBuf::alloc(wd_blob.len()).unwrap();
    let mut d_gi = DeviceBuf::alloc(gi_bf16.len() * 2).unwrap();
    d_wg.copy_from_host_async(&wg_blob, &stream).unwrap();
    d_wu.copy_from_host_async(&wu_blob, &stream).unwrap();
    d_wd.copy_from_host_async(&wd_blob, &stream).unwrap();
    let gi_b: Vec<u8> = gi_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
    d_gi.copy_from_host_async(&gi_b, &stream).unwrap();

    for &rows in &[4usize, 8, 12, 16, 18] {
        let mut x_h = vec![0.0f32; rows * H_DIM];
        let mut base_out_h = vec![0.0f32; rows * H_DIM];
        for v in &mut x_h {
            *v = lcg_f32(&mut rng, 0.7);
        }
        for v in &mut base_out_h {
            *v = lcg_f32(&mut rng, 0.3);
        }
        let mut d_x = DeviceBuf::alloc(x_h.len() * 4).unwrap();
        let mut d_q8 = DeviceBuf::alloc(rows * (H_DIM / 32) * 48).unwrap();
        let mut d_sh = DeviceBuf::alloc(rows * N_FF * 4).unwrap();
        let mut d_sig = DeviceBuf::alloc(rows * 4).unwrap();
        let mut d_out = DeviceBuf::alloc(rows * H_DIM * 4).unwrap();
        d_x.copy_from_host_async(f32_as_bytes(&x_h), &stream)
            .unwrap();
        d_out
            .copy_from_host_async(f32_as_bytes(&base_out_h), &stream)
            .unwrap();
        check(unsafe {
            ffi::barbatos_quantize_q8_1_f32(
                d_x.as_ptr() as *const f32,
                d_q8.as_mut_ptr(),
                rows as i32,
                H_DIM as i32,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_q8_0_soa_shexp_fused_multi_f32(
                d_wg.as_ptr(),
                d_wu.as_ptr(),
                d_wd.as_ptr(),
                d_gi.as_ptr() as *const u16,
                d_q8.as_ptr(),
                d_x.as_ptr() as *const f32,
                d_sh.as_mut_ptr(),
                d_sig.as_mut_ptr() as *mut f32,
                d_out.as_mut_ptr() as *mut f32,
                rows as i32,
                H_DIM as i32,
                N_FF as i32,
                H_DIM as i32,
                stream.raw(),
            )
        })
        .unwrap();
        let mut q8_b = vec![0u8; rows * (H_DIM / 32) * 48];
        let mut out_b = vec![0u8; rows * H_DIM * 4];
        d_q8.copy_to_host_async(&mut q8_b, &stream).unwrap();
        d_out.copy_to_host_async(&mut out_b, &stream).unwrap();
        stream.sync().unwrap();
        let (xq, xd) = unpack_q8_1_from_gpu(&q8_b, rows, H_DIM);
        let g = q8_gemm_cpu_ref(&wg_qs, &wg_ds, &xq, &xd, rows, N_FF, H_DIM);
        let u = q8_gemm_cpu_ref(&wu_qs, &wu_ds, &xq, &xd, rows, N_FF, H_DIM);
        let h_f32: Vec<f32> = g
            .iter()
            .zip(&u)
            .map(|(&gv, &uv)| silu_f32(gv) * uv)
            .collect();
        let n_hb = N_FF / 32;
        let mut hq = vec![0i8; rows * N_FF];
        let mut hd = vec![0.0f32; rows * n_hb];
        for r in 0..rows {
            for b in 0..n_hb {
                let base = r * N_FF + b * 32;
                let amax = h_f32[base..base + 32]
                    .iter()
                    .map(|v| v.abs())
                    .fold(0.0f32, f32::max);
                let d = if amax > 1e-30 { amax / 127.0 } else { 0.0 };
                let inv_d = if amax > 1e-30 { 127.0 / amax } else { 0.0 };
                hd[r * n_hb + b] = d;
                for j in 0..32 {
                    hq[base + j] = (h_f32[base + j] * inv_d)
                        .round_ties_even()
                        .clamp(-127.0, 127.0) as i8;
                }
            }
        }
        let y_down = q8_gemm_cpu_ref(&wd_qs, &wd_ds, &hq, &hd, rows, H_DIM, N_FF);
        let mut ref_out = base_out_h.clone();
        for r in 0..rows {
            let mut dot = 0.0f32;
            for i in 0..H_DIM {
                dot += bf16_bits_to_f32(gi_bf16[i]) * x_h[r * H_DIM + i];
            }
            let sig = sigmoid_f32(dot);
            for c in 0..H_DIM {
                ref_out[r * H_DIM + c] += sig * y_down[r * H_DIM + c];
            }
        }
        let got = bytes_as_f32(&out_b);
        let max_err = ref_out
            .iter()
            .zip(&got)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_abs = ref_out.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        assert!(
            max_err < 2.5e-3 * max_abs.max(1.0),
            "shexp_fused_multi rows={rows} parity failed: max_err={max_err} max_abs={max_abs}"
        );

        if matches!(rows, 4 | 12 | 18) {
            let us = bench_graph_us(&stream, 20, 15, |s| {
                check(unsafe {
                    ffi::barbatos_q8_0_soa_shexp_fused_multi_f32(
                        d_wg.as_ptr(),
                        d_wu.as_ptr(),
                        d_wd.as_ptr(),
                        d_gi.as_ptr() as *const u16,
                        d_q8.as_ptr(),
                        d_x.as_ptr() as *const f32,
                        d_sh.as_mut_ptr(),
                        d_sig.as_mut_ptr() as *mut f32,
                        d_out.as_mut_ptr() as *mut f32,
                        rows as i32,
                        H_DIM as i32,
                        N_FF as i32,
                        H_DIM as i32,
                        s.raw(),
                    )
                })
                .unwrap();
            });
            eprintln!("BENCH SHEXP rows={rows:2}: {us:5.1} us (max_err={max_err:.6})");
        }
    }
}

#[test]
fn track3_gdn_vsplit_parity_graph_and_bench() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();
    let mut rng: u64 = 0x9988_7766_5544_3322;

    const NUM_K: usize = 16;
    const NUM_V: usize = 32;
    const HEAD_DIM: usize = 128;
    const CONV_DIM: usize = (NUM_K * 2 + NUM_V) * HEAD_DIM;
    const LOG_STRIDE: usize = NUM_K * HEAD_DIM + NUM_V * HEAD_DIM + 2 * NUM_V;

    // Invalid head_dim error check
    let rc_bad = unsafe {
        ffi::barbatos_qwen4_gdn_recurrence_log_f32(
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            4,
            16,
            32,
            64,
            stream.raw(),
        )
    };
    assert_ne!(rc_bad, 0, "head_dim=64 must fail");

    let ssm_a_h: Vec<f32> = (0..NUM_V)
        .map(|_| -0.15 - lcg_f32(&mut rng, 0.1).abs())
        .collect();
    let dt_bias_h: Vec<f32> = (0..NUM_V).map(|_| lcg_f32(&mut rng, 0.3)).collect();
    let mut d_ssm_a = DeviceBuf::alloc(NUM_V * 4).unwrap();
    let mut d_dt_bias = DeviceBuf::alloc(NUM_V * 4).unwrap();
    d_ssm_a
        .copy_from_host_async(f32_as_bytes(&ssm_a_h), &stream)
        .unwrap();
    d_dt_bias
        .copy_from_host_async(f32_as_bytes(&dt_bias_h), &stream)
        .unwrap();

    // Test B=1 (single log + commit, v_splits=4) and B=2, 3, 6 (batch_log + commit_batch_all, v_splits=2 & 1)
    for &batch in &[1usize, 2, 3, 6] {
        let k_steps = 4usize;
        let total_rows = batch * k_steps;
        let mut qkv_h = vec![0.0f32; total_rows * CONV_DIM];
        let mut alpha_h = vec![0.0f32; total_rows * NUM_V];
        let mut beta_h = vec![0.0f32; total_rows * NUM_V];
        for v in &mut qkv_h {
            *v = lcg_f32(&mut rng, 0.6);
        }
        for v in &mut alpha_h {
            *v = lcg_f32(&mut rng, 0.8);
        }
        for v in &mut beta_h {
            *v = lcg_f32(&mut rng, 1.0);
        }

        let state_elems = NUM_V * HEAD_DIM * HEAD_DIM;
        let mut init_states: Vec<Vec<f32>> = (0..batch)
            .map(|_| (0..state_elems).map(|_| lcg_f32(&mut rng, 0.15)).collect())
            .collect();

        // CPU reference
        let mut ref_out = vec![0.0f32; total_rows * NUM_V * HEAD_DIM];
        let mut ref_final_states = init_states.clone();
        let keep_lens_h: Vec<i32> = (0..batch).map(|b| (1 + (b % k_steps)) as i32).collect();
        let mut ref_commit_states = init_states.clone();
        for b in 0..batch {
            for r in 0..k_steps {
                let row = b * k_steps + r;
                gdn_cpu_step(
                    &mut ref_final_states[b],
                    &qkv_h[row * CONV_DIM..(row + 1) * CONV_DIM],
                    &alpha_h[row * NUM_V..(row + 1) * NUM_V],
                    &beta_h[row * NUM_V..(row + 1) * NUM_V],
                    &ssm_a_h,
                    &dt_bias_h,
                    NUM_K,
                    NUM_V,
                    &mut ref_out[row * NUM_V * HEAD_DIM..(row + 1) * NUM_V * HEAD_DIM],
                );
                if (r as i32) < keep_lens_h[b] {
                    let mut dummy = vec![0.0f32; NUM_V * HEAD_DIM];
                    gdn_cpu_step(
                        &mut ref_commit_states[b],
                        &qkv_h[row * CONV_DIM..(row + 1) * CONV_DIM],
                        &alpha_h[row * NUM_V..(row + 1) * NUM_V],
                        &beta_h[row * NUM_V..(row + 1) * NUM_V],
                        &ssm_a_h,
                        &dt_bias_h,
                        NUM_K,
                        NUM_V,
                        &mut dummy,
                    );
                }
            }
        }

        // Upload inputs + per-lane FP32 states
        let mut d_qkv = DeviceBuf::alloc(qkv_h.len() * 4).unwrap();
        let mut d_alpha = DeviceBuf::alloc(alpha_h.len() * 4).unwrap();
        let mut d_beta = DeviceBuf::alloc(beta_h.len() * 4).unwrap();
        let mut d_log = DeviceBuf::alloc(total_rows * LOG_STRIDE * 4).unwrap();
        let mut d_out = DeviceBuf::alloc(total_rows * NUM_V * HEAD_DIM * 4).unwrap();
        let mut d_out_gr = DeviceBuf::alloc(total_rows * NUM_V * HEAD_DIM * 4).unwrap();
        let mut d_keep = DeviceBuf::alloc(batch * 4).unwrap();
        d_qkv
            .copy_from_host_async(f32_as_bytes(&qkv_h), &stream)
            .unwrap();
        d_alpha
            .copy_from_host_async(f32_as_bytes(&alpha_h), &stream)
            .unwrap();
        d_beta
            .copy_from_host_async(f32_as_bytes(&beta_h), &stream)
            .unwrap();
        let keep_b: Vec<u8> = keep_lens_h.iter().flat_map(|v| v.to_le_bytes()).collect();
        d_keep.copy_from_host_async(&keep_b, &stream).unwrap();

        let mut d_states: Vec<DeviceBuf> = Vec::with_capacity(batch);
        let mut ptrs_h: Vec<u64> = Vec::with_capacity(batch);
        for st in &mut init_states {
            let mut db = DeviceBuf::alloc(state_elems * 4).unwrap();
            db.copy_from_host_async(f32_as_bytes(st), &stream).unwrap();
            ptrs_h.push(db.as_ptr() as u64);
            d_states.push(db);
        }
        let mut d_ptrs = DeviceBuf::alloc(batch * 8).unwrap();
        d_ptrs
            .copy_from_host_async(
                unsafe { std::slice::from_raw_parts(ptrs_h.as_ptr() as *const u8, batch * 8) },
                &stream,
            )
            .unwrap();

        // Run log recurrence
        if batch == 1 {
            check(unsafe {
                ffi::barbatos_qwen4_gdn_recurrence_log_f32(
                    d_qkv.as_ptr() as *const f32,
                    d_alpha.as_ptr() as *const f32,
                    d_beta.as_ptr() as *const f32,
                    d_ssm_a.as_ptr() as *const f32,
                    d_dt_bias.as_ptr() as *const f32,
                    d_states[0].as_ptr() as *const f32,
                    d_log.as_mut_ptr() as *mut f32,
                    d_out.as_mut_ptr() as *mut f32,
                    k_steps as i32,
                    NUM_K as i32,
                    NUM_V as i32,
                    HEAD_DIM as i32,
                    stream.raw(),
                )
            })
            .unwrap();
        } else {
            check(unsafe {
                ffi::barbatos_qwen4_gdn_recurrence_batch_log_f32(
                    d_qkv.as_ptr() as *const f32,
                    d_alpha.as_ptr() as *const f32,
                    d_beta.as_ptr() as *const f32,
                    d_ssm_a.as_ptr() as *const f32,
                    d_dt_bias.as_ptr() as *const f32,
                    d_ptrs.as_ptr() as *const u64,
                    d_log.as_mut_ptr() as *mut f32,
                    d_out.as_mut_ptr() as *mut f32,
                    batch as i32,
                    k_steps as i32,
                    NUM_K as i32,
                    NUM_V as i32,
                    HEAD_DIM as i32,
                    stream.raw(),
                )
            })
            .unwrap();
        }
        let mut out_b = vec![0u8; total_rows * NUM_V * HEAD_DIM * 4];
        d_out.copy_to_host_async(&mut out_b, &stream).unwrap();
        stream.sync().unwrap();
        let got = bytes_as_f32(&out_b);
        let out_err = ref_out
            .iter()
            .zip(&got)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            out_err < 1e-4,
            "GDN FP32 log batch={batch} parity failed: out_err={out_err}"
        );

        // CUDA Graph capture + replay parity (bit-exact!)
        if batch == 1 || batch == 3 {
            let guard = StreamCaptureGuard::begin(&stream).unwrap();
            if batch == 1 {
                check(unsafe {
                    ffi::barbatos_qwen4_gdn_recurrence_log_f32(
                        d_qkv.as_ptr() as *const f32,
                        d_alpha.as_ptr() as *const f32,
                        d_beta.as_ptr() as *const f32,
                        d_ssm_a.as_ptr() as *const f32,
                        d_dt_bias.as_ptr() as *const f32,
                        d_states[0].as_ptr() as *const f32,
                        d_log.as_mut_ptr() as *mut f32,
                        d_out_gr.as_mut_ptr() as *mut f32,
                        k_steps as i32,
                        NUM_K as i32,
                        NUM_V as i32,
                        HEAD_DIM as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            } else {
                check(unsafe {
                    ffi::barbatos_qwen4_gdn_recurrence_batch_log_f32(
                        d_qkv.as_ptr() as *const f32,
                        d_alpha.as_ptr() as *const f32,
                        d_beta.as_ptr() as *const f32,
                        d_ssm_a.as_ptr() as *const f32,
                        d_dt_bias.as_ptr() as *const f32,
                        d_ptrs.as_ptr() as *const u64,
                        d_log.as_mut_ptr() as *mut f32,
                        d_out_gr.as_mut_ptr() as *mut f32,
                        batch as i32,
                        k_steps as i32,
                        NUM_K as i32,
                        NUM_V as i32,
                        HEAD_DIM as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            let graph = guard.finish().unwrap();
            graph.launch(&stream).unwrap();
            let mut gr_b = vec![0u8; out_b.len()];
            d_out_gr.copy_to_host_async(&mut gr_b, &stream).unwrap();
            stream.sync().unwrap();
            assert_eq!(
                out_b, gr_b,
                "GDN batch={batch} graph replay not bit-identical"
            );

            // Micro-benchmark recurrence_log (FP32)
            let us = bench_graph_us(&stream, 20, 15, |s| {
                if batch == 1 {
                    check(unsafe {
                        ffi::barbatos_qwen4_gdn_recurrence_log_f32(
                            d_qkv.as_ptr() as *const f32,
                            d_alpha.as_ptr() as *const f32,
                            d_beta.as_ptr() as *const f32,
                            d_ssm_a.as_ptr() as *const f32,
                            d_dt_bias.as_ptr() as *const f32,
                            d_states[0].as_ptr() as *const f32,
                            d_log.as_mut_ptr() as *mut f32,
                            d_out_gr.as_mut_ptr() as *mut f32,
                            k_steps as i32,
                            NUM_K as i32,
                            NUM_V as i32,
                            HEAD_DIM as i32,
                            s.raw(),
                        )
                    })
                    .unwrap();
                } else {
                    check(unsafe {
                        ffi::barbatos_qwen4_gdn_recurrence_batch_log_f32(
                            d_qkv.as_ptr() as *const f32,
                            d_alpha.as_ptr() as *const f32,
                            d_beta.as_ptr() as *const f32,
                            d_ssm_a.as_ptr() as *const f32,
                            d_dt_bias.as_ptr() as *const f32,
                            d_ptrs.as_ptr() as *const u64,
                            d_log.as_mut_ptr() as *mut f32,
                            d_out_gr.as_mut_ptr() as *mut f32,
                            batch as i32,
                            k_steps as i32,
                            NUM_K as i32,
                            NUM_V as i32,
                            HEAD_DIM as i32,
                            s.raw(),
                        )
                    })
                    .unwrap();
                }
            });
            eprintln!(
                "BENCH GDN_FP32_LOG B={batch} k=4: {us:5.1} us/visit ({:.3} ms x 54L) | out_err={out_err:.2e}",
                us * 54.0 / 1000.0
            );
        }

        // Verify commit parity (commits keep_lens_h[b] steps into d_states)
        if batch == 1 {
            check(unsafe {
                ffi::barbatos_qwen4_gdn_commit_all_f32(
                    d_ptrs.as_ptr() as *const u64,
                    std::ptr::null_mut(),
                    d_log.as_ptr() as *const f32,
                    1,
                    k_steps as i32,
                    keep_lens_h[0],
                    0,
                    NUM_K as i32,
                    NUM_V as i32,
                    stream.raw(),
                )
            })
            .unwrap();
        } else {
            check(unsafe {
                ffi::barbatos_qwen4_gdn_commit_batch_all_f32(
                    d_ptrs.as_ptr() as *const u64,
                    d_log.as_ptr() as *const f32,
                    d_keep.as_ptr() as *const i32,
                    1,
                    batch as i32,
                    k_steps as i32,
                    NUM_K as i32,
                    NUM_V as i32,
                    stream.raw(),
                )
            })
            .unwrap();
        }
        stream.sync().unwrap();
        for b in 0..batch {
            let mut st_b = vec![0u8; state_elems * 4];
            d_states[b].copy_to_host_async(&mut st_b, &stream).unwrap();
            stream.sync().unwrap();
            let st_got = bytes_as_f32(&st_b);
            let st_err = ref_commit_states[b]
                .iter()
                .zip(&st_got)
                .map(|(a, c)| (a - c).abs())
                .fold(0.0f32, f32::max);
            assert!(
                st_err < 1e-4,
                "GDN commit batch={batch} lane={b} failed: st_err={st_err}"
            );
        }

        // Also benchmark STATE_FP16 (scaled INT16) log recurrence at B=1 and B=3!
        if batch == 1 || batch == 3 {
            let fp16_bytes = NUM_V * HEAD_DIM * HEAD_DIM * 2 + NUM_V * HEAD_DIM * 8 * 4;
            let mut d_fp16_states: Vec<DeviceBuf> = Vec::with_capacity(batch);
            let mut fp16_ptrs_h: Vec<u64> = Vec::with_capacity(batch);
            for _ in 0..batch {
                let mut db = DeviceBuf::alloc(fp16_bytes).unwrap();
                db.zero_async(&stream).unwrap();
                fp16_ptrs_h.push(db.as_ptr() as u64);
                d_fp16_states.push(db);
            }
            let mut d_fp16_ptrs = DeviceBuf::alloc(batch * 8).unwrap();
            d_fp16_ptrs
                .copy_from_host_async(
                    unsafe {
                        std::slice::from_raw_parts(fp16_ptrs_h.as_ptr() as *const u8, batch * 8)
                    },
                    &stream,
                )
                .unwrap();

            // Warmup & populate state via 1 commit so state is non-zero
            if batch == 1 {
                check(unsafe {
                    ffi::barbatos_qwen4_gdn_commit_all_fp16state_f32(
                        d_fp16_ptrs.as_ptr() as *const u64,
                        std::ptr::null_mut(),
                        d_log.as_ptr() as *const f32,
                        1,
                        k_steps as i32,
                        keep_lens_h[0],
                        0,
                        NUM_K as i32,
                        NUM_V as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            } else {
                check(unsafe {
                    ffi::barbatos_qwen4_gdn_commit_batch_all_fp16state_f32(
                        d_fp16_ptrs.as_ptr() as *const u64,
                        d_log.as_ptr() as *const f32,
                        d_keep.as_ptr() as *const i32,
                        1,
                        batch as i32,
                        k_steps as i32,
                        NUM_K as i32,
                        NUM_V as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            stream.sync().unwrap();

            let us = bench_graph_us(&stream, 20, 15, |s| {
                if batch == 1 {
                    check(unsafe {
                        ffi::barbatos_qwen4_gdn_recurrence_log_fp16state_f32(
                            d_qkv.as_ptr() as *const f32,
                            d_alpha.as_ptr() as *const f32,
                            d_beta.as_ptr() as *const f32,
                            d_ssm_a.as_ptr() as *const f32,
                            d_dt_bias.as_ptr() as *const f32,
                            d_fp16_states[0].as_ptr() as *const f32,
                            d_log.as_mut_ptr() as *mut f32,
                            d_out.as_mut_ptr() as *mut f32,
                            k_steps as i32,
                            NUM_K as i32,
                            NUM_V as i32,
                            HEAD_DIM as i32,
                            s.raw(),
                        )
                    })
                    .unwrap();
                } else {
                    check(unsafe {
                        ffi::barbatos_qwen4_gdn_recurrence_batch_log_fp16state_f32(
                            d_qkv.as_ptr() as *const f32,
                            d_alpha.as_ptr() as *const f32,
                            d_beta.as_ptr() as *const f32,
                            d_ssm_a.as_ptr() as *const f32,
                            d_dt_bias.as_ptr() as *const f32,
                            d_fp16_ptrs.as_ptr() as *const u64,
                            d_log.as_mut_ptr() as *mut f32,
                            d_out.as_mut_ptr() as *mut f32,
                            batch as i32,
                            k_steps as i32,
                            NUM_K as i32,
                            NUM_V as i32,
                            HEAD_DIM as i32,
                            s.raw(),
                        )
                    })
                    .unwrap();
                }
            });
            eprintln!(
                "BENCH GDN_I16_LOG  B={batch} k=4: {us:5.1} us/visit ({:.3} ms x 54L)",
                us * 54.0 / 1000.0
            );
        }
    }
}
