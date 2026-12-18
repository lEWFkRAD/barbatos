//! Standalone CUDA parity, CUDA Graph replay, invalid-arg, and microbenchmark test for
//! GPU-resident Qwen4 PLE gather kernels (`barbatos_qwen4_ple_gather_nvfp4_f32` and
//! `barbatos_qwen4_ple_gather_q8_0_f32`).
//!
//! Keeps total VRAM strictly < 110 MiB so it can safely run alongside live services.
//! Run with:
//!   LD_LIBRARY_PATH=/usr/local/cuda-13.0/lib64 \
//!   nice -n 10 cargo test -j 6 -p barbatos-cuda-sys --test verify_ple_nvfp4 -- --test-threads=1 --nocapture

use barbatos_cuda_sys::*;

const UE4M3_LUT: [f32; 127] = {
    let mut t = [0.0f32; 127];
    let mut b = 0usize;
    while b < 127 {
        let e = (b >> 3) & 15;
        let m = b & 7;
        t[b] = if e == 0 {
            (m as f32) * (1.0f32 / 512.0f32)
        } else {
            f32::from_bits(((e as u32 + 120u32) << 23) | ((m as u32) << 20))
        };
        b += 1;
    }
    t
};

const E2M1_MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
const NVFP4_CAND_OFFSETS: [i32; 8] = [0, 1, -1, 2, 3, 4, 5, -2];

fn ue4m3_to_f32(code: u8) -> f32 {
    let c = (code & 0x7f) as usize;
    if c >= UE4M3_LUT.len() {
        f32::NAN
    } else {
        UE4M3_LUT[c]
    }
}

fn e2m1_to_f32(nib: u8) -> f32 {
    let v = E2M1_MAG[(nib & 7) as usize];
    if nib & 8 != 0 {
        -v
    } else {
        v
    }
}

fn ue4m3_round(x: f32) -> u8 {
    let x = x.min(448.0);
    if x.is_nan() || x <= 0.0 {
        return 0;
    }
    let (mut lo, mut hi) = (0usize, 127usize);
    while lo < hi {
        let mid = (lo + hi) / 2;
        if UE4M3_LUT[mid] < x {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let i = lo.clamp(1, 126);
    let d_lo = x - UE4M3_LUT[i - 1];
    let d_hi = UE4M3_LUT[i] - x;
    if d_lo > d_hi || (d_lo == d_hi && i % 2 == 0) {
        i as u8
    } else {
        (i - 1) as u8
    }
}

fn e2m1_round(x: f32) -> u8 {
    let a = x.abs();
    let mut c = 0u8;
    if a > 0.25 {
        c += 1;
    }
    if a >= 0.75 {
        c += 1;
    }
    if a > 1.25 {
        c += 1;
    }
    if a >= 1.75 {
        c += 1;
    }
    if a > 2.5 {
        c += 1;
    }
    if a >= 3.5 {
        c += 1;
    }
    if a > 5.0 {
        c += 1;
    }
    if x < 0.0 && c > 0 {
        c |= 8;
    }
    c
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = (h >> 10) & 0x1f;
    let mant = h & 0x03ff;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant as u32;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | ((mant as u32) << 13)
    } else {
        sign | (((exp as u32) + 112) << 23) | ((mant as u32) << 13)
    };
    f32::from_bits(bits)
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (14 - e);
        return sign | ((m + 1) >> 1) as u16;
    }
    let m = (mant + 0x0000_1000) >> 13;
    if m >= 0x0400 {
        return sign | (((e + 1) as u16) << 10);
    }
    sign | ((e as u16) << 10) | (m as u16)
}

fn gen_gaussian_bf16(total_rows: usize, sigma: f32) -> Vec<f32> {
    let mut seed = 0xA5A5_1234_9E37_79B9u64;
    let mut next_u01 = || -> f32 {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((seed >> 40) as f32 + 0.5) / ((1u32 << 24) as f32)).clamp(1e-7, 1.0 - 1e-7)
    };
    let mut out = Vec::with_capacity(total_rows * 128);
    for _ in 0..(total_rows * 64) {
        let u1 = next_u01();
        let u2 = next_u01();
        let r = (-2.0 * u1.ln()).sqrt() * sigma;
        let th = 2.0 * std::f32::consts::PI * u2;
        for v in [r * th.cos(), r * th.sin()] {
            let bf_bits = (v.to_bits() >> 16) as u16;
            out.push(f32::from_bits((bf_bits as u32) << 16));
        }
    }
    out
}

fn encode_nvfp4_table(bf16_f32: &[f32], total_rows: usize) -> Vec<u8> {
    let mut out = vec![0u8; total_rows * 72];
    for r in 0..total_rows {
        let src = &bf16_f32[r * 128..(r + 1) * 128];
        let dst = &mut out[r * 72..(r + 1) * 72];
        for blk in 0..2usize {
            let db = &mut dst[blk * 36..(blk + 1) * 36];
            for sub in 0..4usize {
                let v = &src[blk * 64 + sub * 16..blk * 64 + sub * 16 + 16];
                let abmax = v.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
                if abmax.is_nan() || abmax <= 0.0 {
                    continue;
                }
                let c0 = ue4m3_round(abmax / 6.0) as i32;
                let mut best_err = f32::INFINITY;
                let mut best_code = c0.clamp(0, 126) as u8;
                for &delta in &NVFP4_CAND_OFFSETS {
                    let c = (c0 + delta).clamp(0, 126) as u8;
                    let sd = UE4M3_LUT[c as usize];
                    let inv = if sd > 0.0 { 1.0 / sd } else { 0.0 };
                    let mut err = 0.0f32;
                    for &x in v {
                        let q = e2m1_round(x * inv);
                        let rec = e2m1_to_f32(q) * sd;
                        let d = rec - x;
                        err += d * d;
                        if err >= best_err {
                            break;
                        }
                    }
                    if err < best_err {
                        best_err = err;
                        best_code = c;
                    }
                }
                db[sub] = best_code;
                let sd = UE4M3_LUT[best_code as usize];
                let inv = if sd > 0.0 { 1.0 / sd } else { 0.0 };
                let mut q = [0u8; 16];
                for j in 0..16 {
                    q[j] = e2m1_round(v[j] * inv);
                }
                for j in 0..8 {
                    db[4 + sub * 8 + j] = (q[j] & 0x0f) | ((q[j + 8] & 0x0f) << 4);
                }
            }
        }
    }
    out
}

fn encode_q8_0_table(bf16_f32: &[f32], total_rows: usize) -> Vec<u8> {
    let mut out = vec![0u8; total_rows * 136];
    for r in 0..total_rows {
        let src = &bf16_f32[r * 128..(r + 1) * 128];
        let dst = &mut out[r * 136..(r + 1) * 136];
        for blk in 0..4usize {
            let v = &src[blk * 32..(blk + 1) * 32];
            let amax = v.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            let d_bits = f32_to_f16_bits(amax / 127.0);
            let d_f16 = f16_to_f32(d_bits);
            let inv_d = if d_f16 > 0.0 { 1.0 / d_f16 } else { 0.0 };
            let db = &mut dst[blk * 34..(blk + 1) * 34];
            db[0..2].copy_from_slice(&d_bits.to_le_bytes());
            for j in 0..32 {
                db[2 + j] = ((v[j] * inv_d).round().clamp(-127.0, 127.0) as i8) as u8;
            }
        }
    }
    out
}

fn cpu_gather_nvfp4(table: &[u8], row_ids: &[u64], total_rows: u64) -> Vec<f32> {
    let mut out = vec![0.0f32; row_ids.len() * 128];
    for (r, &rid) in row_ids.iter().enumerate() {
        if rid >= total_rows {
            continue;
        }
        let row = &table[rid as usize * 72..(rid as usize + 1) * 72];
        let dst = &mut out[r * 128..(r + 1) * 128];
        for blk in 0..2usize {
            let b = &row[blk * 36..(blk + 1) * 36];
            for sub in 0..4usize {
                let sc = ue4m3_to_f32(b[sub] & 0x7f);
                let base = blk * 64 + sub * 16;
                for j in 0..8usize {
                    let byte = b[4 + sub * 8 + j];
                    dst[base + j] = e2m1_to_f32(byte & 0x0f) * sc;
                    dst[base + j + 8] = e2m1_to_f32(byte >> 4) * sc;
                }
            }
        }
    }
    out
}

fn cpu_gather_q8_0(table: &[u8], row_ids: &[u64], total_rows: u64) -> Vec<f32> {
    let mut out = vec![0.0f32; row_ids.len() * 128];
    for (r, &rid) in row_ids.iter().enumerate() {
        if rid >= total_rows {
            continue;
        }
        let row = &table[rid as usize * 136..(rid as usize + 1) * 136];
        let dst = &mut out[r * 128..(r + 1) * 128];
        for blk in 0..4usize {
            let b = &row[blk * 34..(blk + 1) * 34];
            let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
            let base = blk * 32;
            for j in 0..32usize {
                dst[base + j] = (b[2 + j] as i8) as f32 * d;
            }
        }
    }
    out
}

fn cosine_and_snr_db(reference: &[f32], approx: &[f32]) -> (f64, f64) {
    let (mut dot, mut r2, mut a2, mut e2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (&r, &a) in reference.iter().zip(approx.iter()) {
        let rf = r as f64;
        let af = a as f64;
        dot += rf * af;
        r2 += rf * rf;
        a2 += af * af;
        let d = rf - af;
        e2 += d * d;
    }
    let cos = dot / (r2.sqrt() * a2.sqrt());
    let snr = 10.0 * (r2 / e2.max(1e-30)).log10();
    (cos, snr)
}

fn as_u8_slice<T>(s: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

fn as_u8_slice_mut<T>(s: &mut [T]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, std::mem::size_of_val(s)) }
}

#[test]
fn ple_gather_nvfp4_and_q8_0_bit_exact_and_snr() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    let total_rows = 4096usize;
    let bf16_ref = gen_gaussian_bf16(total_rows, 0.25);
    let h_nvfp4 = encode_nvfp4_table(&bf16_ref, total_rows);
    let h_q8 = encode_q8_0_table(&bf16_ref, total_rows);

    let mut d_nvfp4 = DeviceBuf::alloc(h_nvfp4.len()).unwrap();
    let mut d_q8 = DeviceBuf::alloc(h_q8.len()).unwrap();
    d_nvfp4.copy_from_host_async(&h_nvfp4, &stream).unwrap();
    d_q8.copy_from_host_async(&h_q8, &stream).unwrap();

    for &n_rows in &[1usize, 4, 16, 64, 256] {
        let mut row_ids = Vec::with_capacity(n_rows);
        for i in 0..n_rows {
            if n_rows >= 4 && i == n_rows - 1 {
                row_ids.push(total_rows as u64 + 7); // OOB guard -> must zero row
            } else {
                row_ids.push(((i * 97 + 13) % total_rows) as u64);
            }
        }
        let mut d_ids = DeviceBuf::alloc(n_rows * 8).unwrap();
        let mut d_out = DeviceBuf::alloc(n_rows * 128 * 4).unwrap();
        d_ids
            .copy_from_host_async(as_u8_slice(&row_ids), &stream)
            .unwrap();

        // 1. Dedicated NVFP4 entry point
        check(unsafe {
            ffi::barbatos_qwen4_ple_gather_nvfp4_f32(
                d_nvfp4.as_ptr() as *const u8,
                d_ids.as_ptr() as *const u64,
                d_out.as_mut_ptr() as *mut f32,
                n_rows as i32,
                total_rows as u64,
                stream.raw(),
            )
        })
        .unwrap();
        let mut h_out_nv = vec![0.0f32; n_rows * 128];
        d_out
            .copy_to_host_async(as_u8_slice_mut(&mut h_out_nv), &stream)
            .unwrap();
        stream.sync().unwrap();

        let ref_nv = cpu_gather_nvfp4(&h_nvfp4, &row_ids, total_rows as u64);
        for idx in 0..h_out_nv.len() {
            assert_eq!(
                h_out_nv[idx].to_bits(),
                ref_nv[idx].to_bits(),
                "NVFP4 gather bit mismatch at rows={n_rows} idx={idx}: gpu={} cpu={}",
                h_out_nv[idx],
                ref_nv[idx]
            );
        }

        // Also check unified dispatcher with is_q8 = 3 (PleGpuFormat::Nvfp4)
        check(unsafe {
            ffi::barbatos_qwen4_ple_gather_f32(
                d_nvfp4.as_ptr() as *const u8,
                d_ids.as_ptr() as *const u64,
                d_out.as_mut_ptr() as *mut f32,
                n_rows as i32,
                total_rows as u64,
                3,
                stream.raw(),
            )
        })
        .unwrap();
        let mut h_out_nv_disp = vec![0.0f32; n_rows * 128];
        d_out
            .copy_to_host_async(as_u8_slice_mut(&mut h_out_nv_disp), &stream)
            .unwrap();
        stream.sync().unwrap();
        assert_eq!(
            h_out_nv_disp
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            h_out_nv.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "unified gather(is_q8=3) must match dedicated NVFP4 gather bit-for-bit"
        );

        // 2. Dedicated Q8_0 entry point
        check(unsafe {
            ffi::barbatos_qwen4_ple_gather_q8_0_f32(
                d_q8.as_ptr() as *const u8,
                d_ids.as_ptr() as *const u64,
                d_out.as_mut_ptr() as *mut f32,
                n_rows as i32,
                total_rows as u64,
                stream.raw(),
            )
        })
        .unwrap();
        let mut h_out_q8 = vec![0.0f32; n_rows * 128];
        d_out
            .copy_to_host_async(as_u8_slice_mut(&mut h_out_q8), &stream)
            .unwrap();
        stream.sync().unwrap();

        let ref_q8 = cpu_gather_q8_0(&h_q8, &row_ids, total_rows as u64);
        for idx in 0..h_out_q8.len() {
            assert_eq!(
                h_out_q8[idx].to_bits(),
                ref_q8[idx].to_bits(),
                "Q8_0 gather bit mismatch at rows={n_rows} idx={idx}: gpu={} cpu={}",
                h_out_q8[idx],
                ref_q8[idx]
            );
        }

        // SNR vs BF16 over in-bounds rows (for rows = 256 so statistics are tight)
        if n_rows == 256 {
            let valid_rows = n_rows - 1;
            let mut bf16_gathered = Vec::with_capacity(valid_rows * 128);
            for &rid in &row_ids[..valid_rows] {
                bf16_gathered
                    .extend_from_slice(&bf16_ref[rid as usize * 128..(rid as usize + 1) * 128]);
            }
            let (cos_nv, snr_nv) = cosine_and_snr_db(&bf16_gathered, &h_out_nv[..valid_rows * 128]);
            let (cos_q8, snr_q8) = cosine_and_snr_db(&bf16_gathered, &h_out_q8[..valid_rows * 128]);
            eprintln!(
                "[verify_ple_nvfp4] rows=256 SNR vs BF16: NVFP4 cos={cos_nv:.6} ({snr_nv:.2} dB), Q8_0 cos={cos_q8:.6} ({snr_q8:.2} dB)"
            );
            assert!(cos_nv >= 0.996, "NVFP4 cos {cos_nv:.6} < 0.996");
            assert!(cos_q8 >= 0.9999, "Q8_0 cos {cos_q8:.6} < 0.9999");
        }
    }
    eprintln!("[verify_ple_nvfp4] bit-exact parity PASS for rows=[1, 4, 16, 64, 256]");
}

#[test]
fn ple_gather_nvfp4_and_q8_0_cuda_graph_replay_zero_diff() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    let total_rows = 2048usize;
    let n_rows = 64usize;
    let bf16_ref = gen_gaussian_bf16(total_rows, 0.5);
    let h_nvfp4 = encode_nvfp4_table(&bf16_ref, total_rows);
    let h_q8 = encode_q8_0_table(&bf16_ref, total_rows);

    let mut d_nvfp4 = DeviceBuf::alloc(h_nvfp4.len()).unwrap();
    let mut d_q8 = DeviceBuf::alloc(h_q8.len()).unwrap();
    let mut d_ids = DeviceBuf::alloc(n_rows * 8).unwrap();
    let mut d_out_nv = DeviceBuf::alloc(n_rows * 128 * 4).unwrap();
    let mut d_out_q8 = DeviceBuf::alloc(n_rows * 128 * 4).unwrap();
    d_nvfp4.copy_from_host_async(&h_nvfp4, &stream).unwrap();
    d_q8.copy_from_host_async(&h_q8, &stream).unwrap();

    // Capture both NVFP4 and Q8_0 gather kernels inside a single CUDA Graph.
    CudaGraphExec::begin_capture(&stream).unwrap();
    check(unsafe {
        ffi::barbatos_qwen4_ple_gather_nvfp4_f32(
            d_nvfp4.as_ptr() as *const u8,
            d_ids.as_ptr() as *const u64,
            d_out_nv.as_mut_ptr() as *mut f32,
            n_rows as i32,
            total_rows as u64,
            stream.raw(),
        )
    })
    .unwrap();
    check(unsafe {
        ffi::barbatos_qwen4_ple_gather_q8_0_f32(
            d_q8.as_ptr() as *const u8,
            d_ids.as_ptr() as *const u64,
            d_out_q8.as_mut_ptr() as *mut f32,
            n_rows as i32,
            total_rows as u64,
            stream.raw(),
        )
    })
    .unwrap();
    let graph = CudaGraphExec::end_capture(&stream).unwrap();

    // Replay twice with different live row_ids and compare vs eager + CPU reference.
    for step in 0..2usize {
        let ids: Vec<u64> = (0..n_rows)
            .map(|i| {
                if i == n_rows - 1 {
                    total_rows as u64 + step as u64
                } else {
                    ((i * 53 + step * 311 + 7) % total_rows) as u64
                }
            })
            .collect();
        d_ids
            .copy_from_host_async(as_u8_slice(&ids), &stream)
            .unwrap();
        graph.launch(&stream).unwrap();
        let mut g_nv = vec![0.0f32; n_rows * 128];
        let mut g_q8 = vec![0.0f32; n_rows * 128];
        d_out_nv
            .copy_to_host_async(as_u8_slice_mut(&mut g_nv), &stream)
            .unwrap();
        d_out_q8
            .copy_to_host_async(as_u8_slice_mut(&mut g_q8), &stream)
            .unwrap();
        stream.sync().unwrap();

        // Eager execution for direct diff check
        let mut d_eager_nv = DeviceBuf::alloc(n_rows * 128 * 4).unwrap();
        let mut d_eager_q8 = DeviceBuf::alloc(n_rows * 128 * 4).unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_ple_gather_nvfp4_f32(
                d_nvfp4.as_ptr() as *const u8,
                d_ids.as_ptr() as *const u64,
                d_eager_nv.as_mut_ptr() as *mut f32,
                n_rows as i32,
                total_rows as u64,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_ple_gather_q8_0_f32(
                d_q8.as_ptr() as *const u8,
                d_ids.as_ptr() as *const u64,
                d_eager_q8.as_mut_ptr() as *mut f32,
                n_rows as i32,
                total_rows as u64,
                stream.raw(),
            )
        })
        .unwrap();
        let mut e_nv = vec![0.0f32; n_rows * 128];
        let mut e_q8 = vec![0.0f32; n_rows * 128];
        d_eager_nv
            .copy_to_host_async(as_u8_slice_mut(&mut e_nv), &stream)
            .unwrap();
        d_eager_q8
            .copy_to_host_async(as_u8_slice_mut(&mut e_q8), &stream)
            .unwrap();
        stream.sync().unwrap();

        let max_diff_nv = g_nv
            .iter()
            .zip(e_nv.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_diff_q8 = g_q8
            .iter()
            .zip(e_q8.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(
            max_diff_nv, 0.0,
            "NVFP4 graph replay diff = {max_diff_nv:e}"
        );
        assert_eq!(max_diff_q8, 0.0, "Q8_0 graph replay diff = {max_diff_q8:e}");
        assert_eq!(g_nv, cpu_gather_nvfp4(&h_nvfp4, &ids, total_rows as u64));
        assert_eq!(g_q8, cpu_gather_q8_0(&h_q8, &ids, total_rows as u64));
    }
    eprintln!("[verify_ple_nvfp4] CUDA Graph capture + replay PASS (max_diff = 0.0e0)");
}

#[test]
fn ple_gather_invalid_args_rejected() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();
    let d_tbl = DeviceBuf::alloc(256).unwrap();
    let d_ids = DeviceBuf::alloc(64).unwrap();
    let mut d_out = DeviceBuf::alloc(128 * 4).unwrap();

    unsafe {
        // Negative n_rows must fail
        assert_ne!(
            ffi::barbatos_qwen4_ple_gather_nvfp4_f32(
                d_tbl.as_ptr() as *const u8,
                d_ids.as_ptr() as *const u64,
                d_out.as_mut_ptr() as *mut f32,
                -1,
                1,
                stream.raw(),
            ),
            0
        );
        assert_ne!(
            ffi::barbatos_qwen4_ple_gather_q8_0_f32(
                d_tbl.as_ptr() as *const u8,
                d_ids.as_ptr() as *const u64,
                d_out.as_mut_ptr() as *mut f32,
                -1,
                1,
                stream.raw(),
            ),
            0
        );
        assert_ne!(
            ffi::barbatos_qwen4_ple_gather_f32(
                d_tbl.as_ptr() as *const u8,
                d_ids.as_ptr() as *const u64,
                d_out.as_mut_ptr() as *mut f32,
                -1,
                1,
                3,
                stream.raw(),
            ),
            0
        );
        // Invalid format code must fail
        assert_ne!(
            ffi::barbatos_qwen4_ple_gather_f32(
                d_tbl.as_ptr() as *const u8,
                d_ids.as_ptr() as *const u64,
                d_out.as_mut_ptr() as *mut f32,
                1,
                1,
                4,
                stream.raw(),
            ),
            0
        );
        assert_ne!(
            ffi::barbatos_qwen4_ple_gather_f32(
                d_tbl.as_ptr() as *const u8,
                d_ids.as_ptr() as *const u64,
                d_out.as_mut_ptr() as *mut f32,
                1,
                1,
                -1,
                stream.raw(),
            ),
            0
        );
        // Null pointers with n_rows > 0 must fail
        assert_ne!(
            ffi::barbatos_qwen4_ple_gather_nvfp4_f32(
                std::ptr::null(),
                d_ids.as_ptr() as *const u64,
                d_out.as_mut_ptr() as *mut f32,
                1,
                1,
                stream.raw(),
            ),
            0
        );
        assert_ne!(
            ffi::barbatos_qwen4_ple_gather_q8_0_f32(
                d_tbl.as_ptr() as *const u8,
                std::ptr::null(),
                d_out.as_mut_ptr() as *mut f32,
                1,
                1,
                stream.raw(),
            ),
            0
        );
        assert_ne!(
            ffi::barbatos_qwen4_ple_gather_nvfp4_f32(
                d_tbl.as_ptr() as *const u8,
                d_ids.as_ptr() as *const u64,
                std::ptr::null_mut(),
                1,
                1,
                stream.raw(),
            ),
            0
        );
        // n_rows == 0 is a clean no-op
        assert_eq!(
            ffi::barbatos_qwen4_ple_gather_nvfp4_f32(
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                0,
                stream.raw(),
            ),
            0
        );
        assert_eq!(
            ffi::barbatos_qwen4_ple_gather_q8_0_f32(
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                0,
                stream.raw(),
            ),
            0
        );
    }
    eprintln!("[verify_ple_nvfp4] invalid-arg checks PASS");
}

#[test]
fn ple_gather_nvfp4_and_q8_0_microbench_us() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    // 262,144 rows: NVFP4 = 18.0 MiB, Q8_0 = 34.0 MiB -> ~52 MiB total VRAM (< 110 MiB cap).
    let total_rows = 262_144usize;
    let d_nvfp4 = DeviceBuf::alloc(total_rows * 72).unwrap();
    let d_q8 = DeviceBuf::alloc(total_rows * 136).unwrap();
    let mut d_ids = DeviceBuf::alloc(256 * 8).unwrap();
    let mut d_out = DeviceBuf::alloc(256 * 128 * 4).unwrap();
    let ev_start = CudaEvent::new().unwrap();
    let ev_end = CudaEvent::new().unwrap();

    let iters = 200usize;
    for &n_rows in &[1usize, 4, 16, 64, 256] {
        let ids: Vec<u64> = (0..n_rows)
            .map(|i| ((i as u64).wrapping_mul(1_000_003).wrapping_add(17)) % total_rows as u64)
            .collect();
        d_ids
            .copy_from_host_async(as_u8_slice(&ids), &stream)
            .unwrap();

        // Warmup + time NVFP4
        for _ in 0..20 {
            check(unsafe {
                ffi::barbatos_qwen4_ple_gather_nvfp4_f32(
                    d_nvfp4.as_ptr() as *const u8,
                    d_ids.as_ptr() as *const u64,
                    d_out.as_mut_ptr() as *mut f32,
                    n_rows as i32,
                    total_rows as u64,
                    stream.raw(),
                )
            })
            .unwrap();
        }
        stream.sync().unwrap();
        ev_start.record(&stream).unwrap();
        for _ in 0..iters {
            check(unsafe {
                ffi::barbatos_qwen4_ple_gather_nvfp4_f32(
                    d_nvfp4.as_ptr() as *const u8,
                    d_ids.as_ptr() as *const u64,
                    d_out.as_mut_ptr() as *mut f32,
                    n_rows as i32,
                    total_rows as u64,
                    stream.raw(),
                )
            })
            .unwrap();
        }
        ev_end.record(&stream).unwrap();
        stream.sync().unwrap();
        let nv_us = (ev_start.elapsed_ms(&ev_end).unwrap() as f64) * 1000.0 / (iters as f64);

        // Warmup + time Q8_0
        for _ in 0..20 {
            check(unsafe {
                ffi::barbatos_qwen4_ple_gather_q8_0_f32(
                    d_q8.as_ptr() as *const u8,
                    d_ids.as_ptr() as *const u64,
                    d_out.as_mut_ptr() as *mut f32,
                    n_rows as i32,
                    total_rows as u64,
                    stream.raw(),
                )
            })
            .unwrap();
        }
        stream.sync().unwrap();
        ev_start.record(&stream).unwrap();
        for _ in 0..iters {
            check(unsafe {
                ffi::barbatos_qwen4_ple_gather_q8_0_f32(
                    d_q8.as_ptr() as *const u8,
                    d_ids.as_ptr() as *const u64,
                    d_out.as_mut_ptr() as *mut f32,
                    n_rows as i32,
                    total_rows as u64,
                    stream.raw(),
                )
            })
            .unwrap();
        }
        ev_end.record(&stream).unwrap();
        stream.sync().unwrap();
        let q8_us = (ev_start.elapsed_ms(&ev_end).unwrap() as f64) * 1000.0 / (iters as f64);

        eprintln!(
            "[verify_ple_nvfp4] bench rows={n_rows:3}: NVFP4={nv_us:6.2} us/call, Q8_0={q8_us:6.2} us/call"
        );
    }
}
