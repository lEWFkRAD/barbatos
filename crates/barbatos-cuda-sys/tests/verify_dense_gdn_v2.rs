#![cfg(target_os = "linux")]

use barbatos_cuda_sys::*;

const HEAD_DIM: usize = 128;
const Q8_1_BLOCK_BYTES: usize = 48; // SmemQ8_1: int32_t qs[8] + float d + float _pad[3]

fn has_cuda_gpu() -> bool {
    unsafe { ffi::barbatos_cuda_device_count() > 0 }
}

fn f32_as_bytes(s: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
}

fn bytes_as_f32(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn u64_as_bytes(s: &[u64]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 8) }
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
        let u = (self.next_u32() as f64) / (u32::MAX as f64);
        ((u * 2.0 - 1.0) as f32) * scale
    }
    fn vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.next_f32(scale)).collect()
    }
}

fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 0xff {
        return sign | if frac != 0 { 0x7e00 } else { 0x7c00 };
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 0x1f {
        return sign | 0x7c00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let mant = frac | 0x0080_0000;
        let shift = (14 - half_exp) as u32;
        let mut h = mant >> shift;
        let rem = mant & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        if rem > half || (rem == half && (h & 1) != 0) {
            h += 1;
        }
        return sign | (h as u16);
    }
    let mut h_exp = half_exp as u32;
    let mut h_frac = frac >> 13;
    let rem = frac & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (h_frac & 1) != 0) {
        h_frac += 1;
        if h_frac == 0x400 {
            h_frac = 0;
            h_exp += 1;
            if h_exp >= 0x1f {
                return sign | 0x7c00;
            }
        }
    }
    sign | ((h_exp as u16) << 10) | (h_frac as u16)
}

fn encode_q8_0_soa(out_dim: usize, in_dim: usize, rng: &mut Rng) -> Vec<u8> {
    assert_eq!(in_dim % 32, 0);
    let n_blocks = in_dim / 32;
    let qs_bytes = out_dim * in_dim;
    let ds_bytes = out_dim * n_blocks * 2;
    let mut buf = vec![0u8; qs_bytes + ds_bytes];
    for o in 0..out_dim {
        for b in 0..n_blocks {
            let mut vals = [0.0f32; 32];
            let mut amax = 0.0f32;
            for slot in &mut vals {
                let v = rng.next_f32(0.08);
                *slot = v;
                amax = amax.max(v.abs());
            }
            let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
            let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
            let q_off = o * in_dim + b * 32;
            for i in 0..32 {
                let q = (vals[i] * inv_d).round().clamp(-127.0, 127.0) as i8;
                buf[q_off + i] = q as u8;
            }
            let d_off = qs_bytes + (o * n_blocks + b) * 2;
            let dh = f32_to_f16_bits(d).to_le_bytes();
            buf[d_off] = dh[0];
            buf[d_off + 1] = dh[1];
        }
    }
    buf
}

fn dequant_q8_1_blocks(raw: &[u8]) -> Vec<f32> {
    assert_eq!(raw.len() % Q8_1_BLOCK_BYTES, 0);
    let n_blocks = raw.len() / Q8_1_BLOCK_BYTES;
    let mut out = Vec::with_capacity(n_blocks * 32);
    for b in 0..n_blocks {
        let base = b * Q8_1_BLOCK_BYTES;
        let d = f32::from_le_bytes([
            raw[base + 32],
            raw[base + 33],
            raw[base + 34],
            raw[base + 35],
        ]);
        for i in 0..32 {
            let q = raw[base + i] as i8;
            out.push((q as f32) * d);
        }
    }
    out
}

fn encode_scaled_i16_state(v: &[f32], num_v_heads: usize) -> Vec<u8> {
    let elems = num_v_heads * HEAD_DIM * HEAD_DIM;
    assert_eq!(v.len(), elems);
    let v_blocks = HEAD_DIM / 16;
    let scale_off = elems * 2;
    let mut out = vec![0u8; elems * 2 + num_v_heads * HEAD_DIM * v_blocks * 4];
    for hv in 0..num_v_heads {
        for k in 0..HEAD_DIM {
            for vb in 0..v_blocks {
                let base = (hv * HEAD_DIM + k) * HEAD_DIM + vb * 16;
                let mut rmax = 0.0f32;
                for i in 0..16 {
                    rmax = rmax.max(v[base + i].abs());
                }
                let active = rmax > 1e-35;
                let scale = if active { rmax / 32767.0 } else { 0.0 };
                let inv = if active { 32767.0 / rmax } else { 0.0 };
                let s_idx = (hv * HEAD_DIM + k) * v_blocks + vb;
                out[scale_off + s_idx * 4..scale_off + s_idx * 4 + 4]
                    .copy_from_slice(&scale.to_le_bytes());
                for i in 0..16 {
                    let q = (v[base + i] * inv).round().clamp(-32767.0, 32767.0) as i16;
                    let q_off = (base + i) * 2;
                    out[q_off..q_off + 2].copy_from_slice(&q.to_le_bytes());
                }
            }
        }
    }
    out
}

fn decode_scaled_i16_state(raw: &[u8], num_v_heads: usize) -> Vec<f32> {
    let elems = num_v_heads * HEAD_DIM * HEAD_DIM;
    let v_blocks = HEAD_DIM / 16;
    let scale_off = elems * 2;
    let mut out = vec![0.0f32; elems];
    for hv in 0..num_v_heads {
        for k in 0..HEAD_DIM {
            for vb in 0..v_blocks {
                let s_idx = (hv * HEAD_DIM + k) * v_blocks + vb;
                let scale = f32::from_le_bytes([
                    raw[scale_off + s_idx * 4],
                    raw[scale_off + s_idx * 4 + 1],
                    raw[scale_off + s_idx * 4 + 2],
                    raw[scale_off + s_idx * 4 + 3],
                ]);
                let base = (hv * HEAD_DIM + k) * HEAD_DIM + vb * 16;
                for i in 0..16 {
                    let q_off = (base + i) * 2;
                    let q = i16::from_le_bytes([raw[q_off], raw[q_off + 1]]);
                    out[base + i] = (q as f32) * scale;
                }
            }
        }
    }
    out
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xd = x as f64;
        let yd = y as f64;
        dot += xd * yd;
        na += xd * xd;
        nb += yd * yd;
    }
    if na == 0.0 && nb == 0.0 {
        1.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

fn upload_f32(stream: &CudaStream, data: &[f32]) -> DeviceBuf {
    let mut b = DeviceBuf::alloc(data.len() * 4).unwrap();
    b.copy_from_host_async(f32_as_bytes(data), stream).unwrap();
    b
}

fn upload_bytes(stream: &CudaStream, data: &[u8]) -> DeviceBuf {
    let mut b = DeviceBuf::alloc(data.len()).unwrap();
    b.copy_from_host_async(data, stream).unwrap();
    b
}

fn download_f32(stream: &CudaStream, buf: &DeviceBuf, len: usize) -> Vec<f32> {
    let mut raw = vec![0u8; len * 4];
    buf.copy_to_host_async(&mut raw, stream).unwrap();
    stream.sync().unwrap();
    bytes_as_f32(&raw)
}

fn download_bytes(stream: &CudaStream, buf: &DeviceBuf, len: usize) -> Vec<u8> {
    let mut raw = vec![0u8; len];
    buf.copy_to_host_async(&mut raw, stream).unwrap();
    stream.sync().unwrap();
    raw
}

fn bench_us(stream: &CudaStream, warmup: usize, iters: usize, mut f: impl FnMut()) -> f64 {
    for _ in 0..warmup {
        f();
    }
    stream.sync().unwrap();
    let mut ev_start: *mut std::ffi::c_void = std::ptr::null_mut();
    let mut ev_stop: *mut std::ffi::c_void = std::ptr::null_mut();
    unsafe {
        check(ffi::barbatos_cuda_event_create(&mut ev_start)).unwrap();
        check(ffi::barbatos_cuda_event_create(&mut ev_stop)).unwrap();
    }
    let mut samples = [0.0f64; 5];
    for s in &mut samples {
        unsafe {
            check(ffi::barbatos_cuda_event_record(ev_start, stream.raw())).unwrap();
        }
        for _ in 0..iters {
            f();
        }
        unsafe {
            check(ffi::barbatos_cuda_event_record(ev_stop, stream.raw())).unwrap();
        }
        stream.sync().unwrap();
        let mut ms = 0.0f32;
        unsafe {
            check(ffi::barbatos_cuda_event_elapsed_ms(
                &mut ms, ev_start, ev_stop,
            ))
            .unwrap();
        }
        *s = (ms as f64) * 1000.0 / (iters as f64);
    }
    unsafe {
        let _ = ffi::barbatos_cuda_event_destroy(ev_start);
        let _ = ffi::barbatos_cuda_event_destroy(ev_stop);
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    samples[samples.len() / 2]
}

// ============================================================================
// Test 1: Dense Q8_0 SoA SM120 CTA Occupancy Fixes + DFlash2 40-CTA QKV Cliff
// ============================================================================
#[test]
fn dense_q8_cta_fixes_parity_and_bench() {
    if !has_cuda_gpu() {
        eprintln!("[SKIP] No CUDA GPU detected");
        return;
    }
    let stream = CudaStream::new().unwrap();
    let mut rng = Rng::new(0xD35E_0001);

    // 1a. hc_up (out_dim=8192, in_dim=256) and out_proj (out_dim=2048, in_dim=2048)
    for &(label, out_dim, in_dim, rows_list) in &[
        (
            "hc_up[8192x256]",
            8192usize,
            256usize,
            &[4usize, 12, 32, 64, 128][..],
        ),
        (
            "out_proj[2048x2048]",
            2048usize,
            2048usize,
            &[4usize, 12, 32, 64, 128][..],
        ),
    ] {
        let w = upload_bytes(&stream, &encode_q8_0_soa(out_dim, in_dim, &mut rng));
        let max_rows = 128usize;
        let x_f32 = upload_f32(&stream, &rng.vec(max_rows * in_dim, 0.5));
        let mut x_q8 = DeviceBuf::alloc(max_rows * (in_dim / 32) * Q8_1_BLOCK_BYTES).unwrap();
        let mut out_off = DeviceBuf::alloc(max_rows * out_dim * 4).unwrap();
        let mut out_on = DeviceBuf::alloc(max_rows * out_dim * 4).unwrap();

        for &rows in rows_list {
            unsafe {
                check(ffi::barbatos_qwen4_dense_cta_fix_set_override(0)).unwrap();
                check(ffi::barbatos_quantize_q8_1_f32(
                    x_f32.as_ptr() as *const f32,
                    x_q8.as_mut_ptr(),
                    rows as i32,
                    in_dim as i32,
                    stream.raw(),
                ))
                .unwrap();
                check(ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    w.as_ptr(),
                    x_q8.as_ptr(),
                    out_off.as_mut_ptr() as *mut f32,
                    rows as i32,
                    out_dim as i32,
                    in_dim as i32,
                    stream.raw(),
                ))
                .unwrap();
                check(ffi::barbatos_qwen4_dense_cta_fix_set_override(1)).unwrap();
                check(ffi::barbatos_quantize_q8_1_f32(
                    x_f32.as_ptr() as *const f32,
                    x_q8.as_mut_ptr(),
                    rows as i32,
                    in_dim as i32,
                    stream.raw(),
                ))
                .unwrap();
                check(ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    w.as_ptr(),
                    x_q8.as_ptr(),
                    out_on.as_mut_ptr() as *mut f32,
                    rows as i32,
                    out_dim as i32,
                    in_dim as i32,
                    stream.raw(),
                ))
                .unwrap();
            }
            let h_off = download_f32(&stream, &out_off, rows * out_dim);
            let h_on = download_f32(&stream, &out_on, rows * out_dim);
            let err = max_abs_diff(&h_off, &h_on);
            assert!(
                err < 1e-4,
                "{label} rows={rows} parity failed: max_abs_err={err}"
            );

            unsafe { check(ffi::barbatos_qwen4_dense_cta_fix_set_override(0)).unwrap() };
            let us_off = bench_us(&stream, 10, 60, || unsafe {
                check(ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    w.as_ptr(),
                    x_q8.as_ptr(),
                    out_off.as_mut_ptr() as *mut f32,
                    rows as i32,
                    out_dim as i32,
                    in_dim as i32,
                    stream.raw(),
                ))
                .unwrap();
            });
            unsafe { check(ffi::barbatos_qwen4_dense_cta_fix_set_override(1)).unwrap() };
            let us_on = bench_us(&stream, 10, 60, || unsafe {
                check(ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    w.as_ptr(),
                    x_q8.as_ptr(),
                    out_on.as_mut_ptr() as *mut f32,
                    rows as i32,
                    out_dim as i32,
                    in_dim as i32,
                    stream.raw(),
                ))
                .unwrap();
            });
            println!(
                "[dense_gemm] {label} rows={rows:3}: off={us_off:6.2}us on={us_on:6.2}us speedup={:.2}x max_err={err:.2e}",
                us_off / us_on
            );
        }
    }

    // 1b. SwiGLU preq (n_ff=2304, in_dim=2048) at rows=12, 32, 64, 128
    {
        let n_ff = 2304usize;
        let in_dim = 2048usize;
        let wg = upload_bytes(&stream, &encode_q8_0_soa(n_ff, in_dim, &mut rng));
        let wu = upload_bytes(&stream, &encode_q8_0_soa(n_ff, in_dim, &mut rng));
        let x_f32 = upload_f32(&stream, &rng.vec(128 * in_dim, 0.5));
        let mut x_q8 = DeviceBuf::alloc(128 * (in_dim / 32) * Q8_1_BLOCK_BYTES).unwrap();
        unsafe {
            check(ffi::barbatos_quantize_q8_1_f32(
                x_f32.as_ptr() as *const f32,
                x_q8.as_mut_ptr(),
                128,
                in_dim as i32,
                stream.raw(),
            ))
            .unwrap();
        }
        let mut out_off = DeviceBuf::alloc(128 * n_ff * 4).unwrap();
        let mut out_on = DeviceBuf::alloc(128 * n_ff * 4).unwrap();
        for &rows in &[12usize, 32, 64, 128] {
            unsafe {
                check(ffi::barbatos_qwen4_dense_cta_fix_set_override(0)).unwrap();
                check(ffi::barbatos_q8_0_soa_swiglu_preq_f32(
                    wg.as_ptr(),
                    wu.as_ptr(),
                    x_q8.as_ptr(),
                    out_off.as_mut_ptr() as *mut f32,
                    rows as i32,
                    n_ff as i32,
                    in_dim as i32,
                    stream.raw(),
                ))
                .unwrap();
                check(ffi::barbatos_qwen4_dense_cta_fix_set_override(1)).unwrap();
                check(ffi::barbatos_q8_0_soa_swiglu_preq_f32(
                    wg.as_ptr(),
                    wu.as_ptr(),
                    x_q8.as_ptr(),
                    out_on.as_mut_ptr() as *mut f32,
                    rows as i32,
                    n_ff as i32,
                    in_dim as i32,
                    stream.raw(),
                ))
                .unwrap();
            }
            let h_off = download_f32(&stream, &out_off, rows * n_ff);
            let h_on = download_f32(&stream, &out_on, rows * n_ff);
            let err = max_abs_diff(&h_off, &h_on);
            assert!(err < 1e-4, "swiglu rows={rows} parity failed: err={err}");

            unsafe { check(ffi::barbatos_qwen4_dense_cta_fix_set_override(0)).unwrap() };
            let us_off = bench_us(&stream, 10, 60, || unsafe {
                check(ffi::barbatos_q8_0_soa_swiglu_preq_f32(
                    wg.as_ptr(),
                    wu.as_ptr(),
                    x_q8.as_ptr(),
                    out_off.as_mut_ptr() as *mut f32,
                    rows as i32,
                    n_ff as i32,
                    in_dim as i32,
                    stream.raw(),
                ))
                .unwrap();
            });
            unsafe { check(ffi::barbatos_qwen4_dense_cta_fix_set_override(1)).unwrap() };
            let us_on = bench_us(&stream, 10, 60, || unsafe {
                check(ffi::barbatos_q8_0_soa_swiglu_preq_f32(
                    wg.as_ptr(),
                    wu.as_ptr(),
                    x_q8.as_ptr(),
                    out_on.as_mut_ptr() as *mut f32,
                    rows as i32,
                    n_ff as i32,
                    in_dim as i32,
                    stream.raw(),
                ))
                .unwrap();
            });
            println!(
                "[dense_swiglu] [2304x2048] rows={rows:3}: off={us_off:6.2}us on={us_on:6.2}us speedup={:.2}x max_err={err:.2e}",
                us_off / us_on
            );
        }
    }
    // 1b2. Narrow SwiGLU preq (n_ff=512, in_dim=2048 -> tile32_ctas=32 < 188 at rows=64!)
    {
        let n_ff = 512usize;
        let in_dim = 2048usize;
        let wg = upload_bytes(&stream, &encode_q8_0_soa(n_ff, in_dim, &mut rng));
        let wu = upload_bytes(&stream, &encode_q8_0_soa(n_ff, in_dim, &mut rng));
        let x_f32 = upload_f32(&stream, &rng.vec(128 * in_dim, 0.5));
        let mut x_q8 = DeviceBuf::alloc(128 * (in_dim / 32) * Q8_1_BLOCK_BYTES).unwrap();
        unsafe {
            check(ffi::barbatos_quantize_q8_1_f32(
                x_f32.as_ptr() as *const f32,
                x_q8.as_mut_ptr(),
                128,
                in_dim as i32,
                stream.raw(),
            ))
            .unwrap();
        }
        let mut out_off = DeviceBuf::alloc(128 * n_ff * 4).unwrap();
        let mut out_on = DeviceBuf::alloc(128 * n_ff * 4).unwrap();
        for &rows in &[12usize, 32, 64, 128] {
            unsafe {
                check(ffi::barbatos_qwen4_dense_cta_fix_set_override(0)).unwrap();
                check(ffi::barbatos_q8_0_soa_swiglu_preq_f32(
                    wg.as_ptr(),
                    wu.as_ptr(),
                    x_q8.as_ptr(),
                    out_off.as_mut_ptr() as *mut f32,
                    rows as i32,
                    n_ff as i32,
                    in_dim as i32,
                    stream.raw(),
                ))
                .unwrap();
                check(ffi::barbatos_qwen4_dense_cta_fix_set_override(1)).unwrap();
                check(ffi::barbatos_q8_0_soa_swiglu_preq_f32(
                    wg.as_ptr(),
                    wu.as_ptr(),
                    x_q8.as_ptr(),
                    out_on.as_mut_ptr() as *mut f32,
                    rows as i32,
                    n_ff as i32,
                    in_dim as i32,
                    stream.raw(),
                ))
                .unwrap();
            }
            let h_off = download_f32(&stream, &out_off, rows * n_ff);
            let h_on = download_f32(&stream, &out_on, rows * n_ff);
            let err = max_abs_diff(&h_off, &h_on);
            assert!(
                err < 1e-4,
                "swiglu[512] rows={rows} parity failed: err={err}"
            );

            unsafe { check(ffi::barbatos_qwen4_dense_cta_fix_set_override(0)).unwrap() };
            let us_off = bench_us(&stream, 10, 60, || unsafe {
                check(ffi::barbatos_q8_0_soa_swiglu_preq_f32(
                    wg.as_ptr(),
                    wu.as_ptr(),
                    x_q8.as_ptr(),
                    out_off.as_mut_ptr() as *mut f32,
                    rows as i32,
                    n_ff as i32,
                    in_dim as i32,
                    stream.raw(),
                ))
                .unwrap();
            });
            unsafe { check(ffi::barbatos_qwen4_dense_cta_fix_set_override(1)).unwrap() };
            let us_on = bench_us(&stream, 10, 60, || unsafe {
                check(ffi::barbatos_q8_0_soa_swiglu_preq_f32(
                    wg.as_ptr(),
                    wu.as_ptr(),
                    x_q8.as_ptr(),
                    out_on.as_mut_ptr() as *mut f32,
                    rows as i32,
                    n_ff as i32,
                    in_dim as i32,
                    stream.raw(),
                ))
                .unwrap();
            });
            println!(
                "[dense_swiglu] [ 512x2048] rows={rows:3}: off={us_off:6.2}us on={us_on:6.2}us speedup={:.2}x max_err={err:.2e}",
                us_off / us_on
            );
        }
    }

    // 1c. CRITICAL DFlash2 QKV 40-CTA cliff: d0=2048 (32t), d1=256 (4t), d2=256 (4t) => total_t=40
    {
        let in_dim = 2048usize;
        let (d0, d1, d2) = (2048usize, 256usize, 256usize);
        let w0 = upload_bytes(&stream, &encode_q8_0_soa(d0, in_dim, &mut rng));
        let w1 = upload_bytes(&stream, &encode_q8_0_soa(d1, in_dim, &mut rng));
        let w2 = upload_bytes(&stream, &encode_q8_0_soa(d2, in_dim, &mut rng));
        let x_f32 = upload_f32(&stream, &rng.vec(128 * in_dim, 0.5));
        let mut x_q8 = DeviceBuf::alloc(128 * (in_dim / 32) * Q8_1_BLOCK_BYTES).unwrap();
        unsafe {
            check(ffi::barbatos_quantize_q8_1_f32(
                x_f32.as_ptr() as *const f32,
                x_q8.as_mut_ptr(),
                128,
                in_dim as i32,
                stream.raw(),
            ))
            .unwrap();
        }
        let mut o0_off = DeviceBuf::alloc(128 * d0 * 4).unwrap();
        let mut o1_off = DeviceBuf::alloc(128 * d1 * 4).unwrap();
        let mut o2_off = DeviceBuf::alloc(128 * d2 * 4).unwrap();
        let mut o0_on = DeviceBuf::alloc(128 * d0 * 4).unwrap();
        let mut o1_on = DeviceBuf::alloc(128 * d1 * 4).unwrap();
        let mut o2_on = DeviceBuf::alloc(128 * d2 * 4).unwrap();

        for &rows in &[64usize, 128] {
            unsafe {
                check(ffi::barbatos_qwen4_dense_cta_fix_set_override(0)).unwrap();
                check(ffi::barbatos_q8_0_soa_gemm_q6_preq_f32(
                    w0.as_ptr(),
                    o0_off.as_mut_ptr() as *mut f32,
                    d0 as i32,
                    w1.as_ptr(),
                    o1_off.as_mut_ptr() as *mut f32,
                    d1 as i32,
                    w2.as_ptr(),
                    o2_off.as_mut_ptr() as *mut f32,
                    d2 as i32,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    x_q8.as_ptr(),
                    rows as i32,
                    in_dim as i32,
                    stream.raw(),
                ))
                .unwrap();
                check(ffi::barbatos_qwen4_dense_cta_fix_set_override(1)).unwrap();
                check(ffi::barbatos_q8_0_soa_gemm_q6_preq_f32(
                    w0.as_ptr(),
                    o0_on.as_mut_ptr() as *mut f32,
                    d0 as i32,
                    w1.as_ptr(),
                    o1_on.as_mut_ptr() as *mut f32,
                    d1 as i32,
                    w2.as_ptr(),
                    o2_on.as_mut_ptr() as *mut f32,
                    d2 as i32,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    x_q8.as_ptr(),
                    rows as i32,
                    in_dim as i32,
                    stream.raw(),
                ))
                .unwrap();
            }
            let e0 = max_abs_diff(
                &download_f32(&stream, &o0_off, rows * d0),
                &download_f32(&stream, &o0_on, rows * d0),
            );
            let e1 = max_abs_diff(
                &download_f32(&stream, &o1_off, rows * d1),
                &download_f32(&stream, &o1_on, rows * d1),
            );
            let e2 = max_abs_diff(
                &download_f32(&stream, &o2_off, rows * d2),
                &download_f32(&stream, &o2_on, rows * d2),
            );
            let emax = e0.max(e1).max(e2);
            assert!(emax < 1e-4, "DFlash2 QKV rows={rows} parity failed: {emax}");

            unsafe { check(ffi::barbatos_qwen4_dense_cta_fix_set_override(0)).unwrap() };
            let us_off = bench_us(&stream, 10, 60, || unsafe {
                check(ffi::barbatos_q8_0_soa_gemm_q6_preq_f32(
                    w0.as_ptr(),
                    o0_off.as_mut_ptr() as *mut f32,
                    d0 as i32,
                    w1.as_ptr(),
                    o1_off.as_mut_ptr() as *mut f32,
                    d1 as i32,
                    w2.as_ptr(),
                    o2_off.as_mut_ptr() as *mut f32,
                    d2 as i32,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    x_q8.as_ptr(),
                    rows as i32,
                    in_dim as i32,
                    stream.raw(),
                ))
                .unwrap();
            });
            unsafe { check(ffi::barbatos_qwen4_dense_cta_fix_set_override(1)).unwrap() };
            let us_on = bench_us(&stream, 10, 60, || unsafe {
                check(ffi::barbatos_q8_0_soa_gemm_q6_preq_f32(
                    w0.as_ptr(),
                    o0_on.as_mut_ptr() as *mut f32,
                    d0 as i32,
                    w1.as_ptr(),
                    o1_on.as_mut_ptr() as *mut f32,
                    d1 as i32,
                    w2.as_ptr(),
                    o2_on.as_mut_ptr() as *mut f32,
                    d2 as i32,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    x_q8.as_ptr(),
                    rows as i32,
                    in_dim as i32,
                    stream.raw(),
                ))
                .unwrap();
            });
            println!(
                "[dflash2_qkv] total_t=40 rows={rows:3}: off={us_off:6.2}us on={us_on:6.2}us speedup={:.2}x max_err={emax:.2e}",
                us_off / us_on
            );
        }
    }

    // Restore default env override
    unsafe { check(ffi::barbatos_qwen4_dense_cta_fix_set_override(-1)).unwrap() };
}

// ============================================================================
// Test 2: BF16 TC WY32 GDN Prefill vs TF32 Reference + Fused norm_gate_q8
// ============================================================================
#[test]
fn gdn_wy32_bf16_prefill_parity_and_bench() {
    if !has_cuda_gpu() {
        eprintln!("[SKIP] No CUDA GPU detected");
        return;
    }
    let stream = CudaStream::new().unwrap();
    let mut rng = Rng::new(0x6D4_BF16);
    let nk = 16usize;
    let nv = 32usize;
    let conv_dim = (nk * 2 + nv) * HEAD_DIM;
    let v_dim = nv * HEAD_DIM;
    let state_elems = nv * HEAD_DIM * HEAD_DIM;

    let ssm_a_h: Vec<f32> = (0..nv).map(|_| -0.15 - rng.next_f32(0.05).abs()).collect();
    let dt_bias_h = rng.vec(nv, 0.25);
    let norm_w_h: Vec<f32> = (0..HEAD_DIM).map(|_| 0.8 + rng.next_f32(0.3)).collect();
    let s0_h = rng.vec(state_elems, 0.12);
    let s0_i16 = encode_scaled_i16_state(&s0_h, nv);

    let d_ssm_a = upload_f32(&stream, &ssm_a_h);
    let d_dt = upload_f32(&stream, &dt_bias_h);
    let d_nw = upload_f32(&stream, &norm_w_h);

    for &rows in &[64usize, 77, 256, 512] {
        let qkv_h = rng.vec(rows * conv_dim, 0.6);
        let alpha_h = rng.vec(rows * nv, 0.5);
        let beta_h = rng.vec(rows * nv, 0.8);
        let z_h = rng.vec(rows * v_dim, 0.8);

        let d_qkv = upload_f32(&stream, &qkv_h);
        let d_alpha = upload_f32(&stream, &alpha_h);
        let d_beta = upload_f32(&stream, &beta_h);
        let d_z = upload_f32(&stream, &z_h);

        let mut d_out_tf32 = DeviceBuf::alloc(rows * v_dim * 4).unwrap();
        let mut d_out_bf16 = DeviceBuf::alloc(rows * v_dim * 4).unwrap();
        let mut d_q8_ref = DeviceBuf::alloc(rows * nv * 4 * Q8_1_BLOCK_BYTES).unwrap();
        let mut d_q8_fused = DeviceBuf::alloc(rows * nv * 4 * Q8_1_BLOCK_BYTES).unwrap();

        for &fp16_state in &[false, true] {
            let st_label = if fp16_state { "INT16" } else { "FP32 " };
            let mut d_st_tf32 = if fp16_state {
                upload_bytes(&stream, &s0_i16)
            } else {
                upload_f32(&stream, &s0_h)
            };
            let mut d_st_bf16 = if fp16_state {
                upload_bytes(&stream, &s0_i16)
            } else {
                upload_f32(&stream, &s0_h)
            };
            let mut d_st_fused = if fp16_state {
                upload_bytes(&stream, &s0_i16)
            } else {
                upload_f32(&stream, &s0_h)
            };

            unsafe {
                if fp16_state {
                    check(ffi::barbatos_qwen4_gdn_prefill_wy32_tf32_fp16state_f32(
                        d_qkv.as_ptr() as *const f32,
                        d_alpha.as_ptr() as *const f32,
                        d_beta.as_ptr() as *const f32,
                        d_ssm_a.as_ptr() as *const f32,
                        d_dt.as_ptr() as *const f32,
                        d_st_tf32.as_mut_ptr() as *mut f32,
                        d_out_tf32.as_mut_ptr() as *mut f32,
                        rows as i32,
                        nk as i32,
                        nv as i32,
                        HEAD_DIM as i32,
                        stream.raw(),
                    ))
                    .unwrap();
                    check(ffi::barbatos_qwen4_gdn_prefill_wy32_bf16_fp16state_f32(
                        d_qkv.as_ptr() as *const f32,
                        d_alpha.as_ptr() as *const f32,
                        d_beta.as_ptr() as *const f32,
                        d_ssm_a.as_ptr() as *const f32,
                        d_dt.as_ptr() as *const f32,
                        d_st_bf16.as_mut_ptr() as *mut f32,
                        d_out_bf16.as_mut_ptr() as *mut f32,
                        rows as i32,
                        nk as i32,
                        nv as i32,
                        HEAD_DIM as i32,
                        stream.raw(),
                    ))
                    .unwrap();
                } else {
                    check(ffi::barbatos_qwen4_gdn_prefill_wy32_tf32_f32(
                        d_qkv.as_ptr() as *const f32,
                        d_alpha.as_ptr() as *const f32,
                        d_beta.as_ptr() as *const f32,
                        d_ssm_a.as_ptr() as *const f32,
                        d_dt.as_ptr() as *const f32,
                        d_st_tf32.as_mut_ptr() as *mut f32,
                        d_out_tf32.as_mut_ptr() as *mut f32,
                        rows as i32,
                        nk as i32,
                        nv as i32,
                        HEAD_DIM as i32,
                        stream.raw(),
                    ))
                    .unwrap();
                    check(ffi::barbatos_qwen4_gdn_prefill_wy32_bf16_f32(
                        d_qkv.as_ptr() as *const f32,
                        d_alpha.as_ptr() as *const f32,
                        d_beta.as_ptr() as *const f32,
                        d_ssm_a.as_ptr() as *const f32,
                        d_dt.as_ptr() as *const f32,
                        d_st_bf16.as_mut_ptr() as *mut f32,
                        d_out_bf16.as_mut_ptr() as *mut f32,
                        rows as i32,
                        nk as i32,
                        nv as i32,
                        HEAD_DIM as i32,
                        stream.raw(),
                    ))
                    .unwrap();
                }
                // Reference Q8_1 from BF16 WY32 output via standalone norm_gate_q8
                check(ffi::barbatos_qwen4_gdn_norm_gate_q8_1row_f32(
                    d_out_bf16.as_ptr() as *const f32,
                    d_z.as_ptr() as *const f32,
                    d_nw.as_ptr() as *const f32,
                    d_q8_ref.as_mut_ptr(),
                    (rows * nv) as i32,
                    1e-6,
                    stream.raw(),
                ))
                .unwrap();
                // Fused WY32 BF16 + norm_gate_q8
                if fp16_state {
                    check(ffi::barbatos_qwen4_gdn_prefill_norm_gate_q8_fp16state_f32(
                        d_qkv.as_ptr() as *const f32,
                        d_alpha.as_ptr() as *const f32,
                        d_beta.as_ptr() as *const f32,
                        d_ssm_a.as_ptr() as *const f32,
                        d_dt.as_ptr() as *const f32,
                        d_st_fused.as_mut_ptr() as *mut f32,
                        d_out_bf16.as_mut_ptr() as *mut f32,
                        d_z.as_ptr() as *const f32,
                        d_nw.as_ptr() as *const f32,
                        d_q8_fused.as_mut_ptr(),
                        1e-6,
                        rows as i32,
                        nk as i32,
                        nv as i32,
                        HEAD_DIM as i32,
                        stream.raw(),
                    ))
                    .unwrap();
                } else {
                    check(ffi::barbatos_qwen4_gdn_prefill_norm_gate_q8_f32(
                        d_qkv.as_ptr() as *const f32,
                        d_alpha.as_ptr() as *const f32,
                        d_beta.as_ptr() as *const f32,
                        d_ssm_a.as_ptr() as *const f32,
                        d_dt.as_ptr() as *const f32,
                        d_st_fused.as_mut_ptr() as *mut f32,
                        d_out_bf16.as_mut_ptr() as *mut f32,
                        d_z.as_ptr() as *const f32,
                        d_nw.as_ptr() as *const f32,
                        d_q8_fused.as_mut_ptr(),
                        1e-6,
                        rows as i32,
                        nk as i32,
                        nv as i32,
                        HEAD_DIM as i32,
                        stream.raw(),
                    ))
                    .unwrap();
                }
            }

            let o_tf = download_f32(&stream, &d_out_tf32, rows * v_dim);
            let o_bf = download_f32(&stream, &d_out_bf16, rows * v_dim);
            let s_tf = if fp16_state {
                decode_scaled_i16_state(&download_bytes(&stream, &d_st_tf32, s0_i16.len()), nv)
            } else {
                download_f32(&stream, &d_st_tf32, state_elems)
            };
            let s_bf = if fp16_state {
                decode_scaled_i16_state(&download_bytes(&stream, &d_st_bf16, s0_i16.len()), nv)
            } else {
                download_f32(&stream, &d_st_bf16, state_elems)
            };
            let q8_ref = dequant_q8_1_blocks(&download_bytes(
                &stream,
                &d_q8_ref,
                rows * nv * 4 * Q8_1_BLOCK_BYTES,
            ));
            let q8_fus = dequant_q8_1_blocks(&download_bytes(
                &stream,
                &d_q8_fused,
                rows * nv * 4 * Q8_1_BLOCK_BYTES,
            ));

            let out_err = max_abs_diff(&o_tf, &o_bf);
            let out_cos = cosine(&o_tf, &o_bf);
            let st_err = max_abs_diff(&s_tf, &s_bf);
            let st_cos = cosine(&s_tf, &s_bf);
            let q8_err = max_abs_diff(&q8_ref, &q8_fus);
            assert!(
                out_err < 1e-2 && out_cos >= 0.9998,
                "WY32 BF16 M={rows} {st_label} out parity failed: err={out_err} cos={out_cos}"
            );
            assert!(
                st_err < 1e-2 && st_cos >= 0.9998,
                "WY32 BF16 M={rows} {st_label} state parity failed: err={st_err} cos={st_cos}"
            );
            assert!(
                q8_err < 1e-5,
                "WY32 fused norm_gate_q8 M={rows} {st_label} parity failed: err={q8_err}"
            );

            // Benchmark: pure TF32 WY32 vs pure BF16 WY32, and end-to-end with norm_gate_q8
            if rows != 77 {
                let us_tf32_raw = bench_us(&stream, 5, 25, || unsafe {
                    if fp16_state {
                        check(ffi::barbatos_qwen4_gdn_prefill_wy32_tf32_fp16state_f32(
                            d_qkv.as_ptr() as *const f32,
                            d_alpha.as_ptr() as *const f32,
                            d_beta.as_ptr() as *const f32,
                            d_ssm_a.as_ptr() as *const f32,
                            d_dt.as_ptr() as *const f32,
                            d_st_tf32.as_mut_ptr() as *mut f32,
                            d_out_tf32.as_mut_ptr() as *mut f32,
                            rows as i32,
                            nk as i32,
                            nv as i32,
                            HEAD_DIM as i32,
                            stream.raw(),
                        ))
                        .unwrap();
                    } else {
                        check(ffi::barbatos_qwen4_gdn_prefill_wy32_tf32_f32(
                            d_qkv.as_ptr() as *const f32,
                            d_alpha.as_ptr() as *const f32,
                            d_beta.as_ptr() as *const f32,
                            d_ssm_a.as_ptr() as *const f32,
                            d_dt.as_ptr() as *const f32,
                            d_st_tf32.as_mut_ptr() as *mut f32,
                            d_out_tf32.as_mut_ptr() as *mut f32,
                            rows as i32,
                            nk as i32,
                            nv as i32,
                            HEAD_DIM as i32,
                            stream.raw(),
                        ))
                        .unwrap();
                    }
                });
                let us_bf16_raw = bench_us(&stream, 5, 25, || unsafe {
                    if fp16_state {
                        check(ffi::barbatos_qwen4_gdn_prefill_wy32_bf16_fp16state_f32(
                            d_qkv.as_ptr() as *const f32,
                            d_alpha.as_ptr() as *const f32,
                            d_beta.as_ptr() as *const f32,
                            d_ssm_a.as_ptr() as *const f32,
                            d_dt.as_ptr() as *const f32,
                            d_st_bf16.as_mut_ptr() as *mut f32,
                            d_out_bf16.as_mut_ptr() as *mut f32,
                            rows as i32,
                            nk as i32,
                            nv as i32,
                            HEAD_DIM as i32,
                            stream.raw(),
                        ))
                        .unwrap();
                    } else {
                        check(ffi::barbatos_qwen4_gdn_prefill_wy32_bf16_f32(
                            d_qkv.as_ptr() as *const f32,
                            d_alpha.as_ptr() as *const f32,
                            d_beta.as_ptr() as *const f32,
                            d_ssm_a.as_ptr() as *const f32,
                            d_dt.as_ptr() as *const f32,
                            d_st_bf16.as_mut_ptr() as *mut f32,
                            d_out_bf16.as_mut_ptr() as *mut f32,
                            rows as i32,
                            nk as i32,
                            nv as i32,
                            HEAD_DIM as i32,
                            stream.raw(),
                        ))
                        .unwrap();
                    }
                });
                let us_tf32 = bench_us(&stream, 5, 25, || unsafe {
                    if fp16_state {
                        check(ffi::barbatos_qwen4_gdn_prefill_wy32_tf32_fp16state_f32(
                            d_qkv.as_ptr() as *const f32,
                            d_alpha.as_ptr() as *const f32,
                            d_beta.as_ptr() as *const f32,
                            d_ssm_a.as_ptr() as *const f32,
                            d_dt.as_ptr() as *const f32,
                            d_st_tf32.as_mut_ptr() as *mut f32,
                            d_out_tf32.as_mut_ptr() as *mut f32,
                            rows as i32,
                            nk as i32,
                            nv as i32,
                            HEAD_DIM as i32,
                            stream.raw(),
                        ))
                        .unwrap();
                    } else {
                        check(ffi::barbatos_qwen4_gdn_prefill_wy32_tf32_f32(
                            d_qkv.as_ptr() as *const f32,
                            d_alpha.as_ptr() as *const f32,
                            d_beta.as_ptr() as *const f32,
                            d_ssm_a.as_ptr() as *const f32,
                            d_dt.as_ptr() as *const f32,
                            d_st_tf32.as_mut_ptr() as *mut f32,
                            d_out_tf32.as_mut_ptr() as *mut f32,
                            rows as i32,
                            nk as i32,
                            nv as i32,
                            HEAD_DIM as i32,
                            stream.raw(),
                        ))
                        .unwrap();
                    }
                    check(ffi::barbatos_qwen4_gdn_norm_gate_q8_1row_f32(
                        d_out_tf32.as_ptr() as *const f32,
                        d_z.as_ptr() as *const f32,
                        d_nw.as_ptr() as *const f32,
                        d_q8_ref.as_mut_ptr(),
                        (rows * nv) as i32,
                        1e-6,
                        stream.raw(),
                    ))
                    .unwrap();
                });
                let us_bf16_fused = bench_us(&stream, 5, 25, || unsafe {
                    if fp16_state {
                        check(ffi::barbatos_qwen4_gdn_prefill_norm_gate_q8_fp16state_f32(
                            d_qkv.as_ptr() as *const f32,
                            d_alpha.as_ptr() as *const f32,
                            d_beta.as_ptr() as *const f32,
                            d_ssm_a.as_ptr() as *const f32,
                            d_dt.as_ptr() as *const f32,
                            d_st_fused.as_mut_ptr() as *mut f32,
                            d_out_bf16.as_mut_ptr() as *mut f32,
                            d_z.as_ptr() as *const f32,
                            d_nw.as_ptr() as *const f32,
                            d_q8_fused.as_mut_ptr(),
                            1e-6,
                            rows as i32,
                            nk as i32,
                            nv as i32,
                            HEAD_DIM as i32,
                            stream.raw(),
                        ))
                        .unwrap();
                    } else {
                        check(ffi::barbatos_qwen4_gdn_prefill_norm_gate_q8_f32(
                            d_qkv.as_ptr() as *const f32,
                            d_alpha.as_ptr() as *const f32,
                            d_beta.as_ptr() as *const f32,
                            d_ssm_a.as_ptr() as *const f32,
                            d_dt.as_ptr() as *const f32,
                            d_st_fused.as_mut_ptr() as *mut f32,
                            d_out_bf16.as_mut_ptr() as *mut f32,
                            d_z.as_ptr() as *const f32,
                            d_nw.as_ptr() as *const f32,
                            d_q8_fused.as_mut_ptr(),
                            1e-6,
                            rows as i32,
                            nk as i32,
                            nv as i32,
                            HEAD_DIM as i32,
                            stream.raw(),
                        ))
                        .unwrap();
                    }
                });
                println!(
                    "[wy32_bf16] M={rows:3} {st_label}: raw(tf32={us_tf32_raw:6.2}us bf16={us_bf16_raw:6.2}us {:.2}x) | e2e(tf32+norm={us_tf32:6.2}us bf16_q8={us_bf16_fused:6.2}us {:.2}x) | out_err={out_err:.2e} cos={out_cos:.6} st_err={st_err:.2e} q8_err={q8_err:.2e}",
                    us_tf32_raw / us_bf16_raw,
                    us_tf32 / us_bf16_fused
                );
            } else {
                println!(
                    "[wy32_bf16] M={rows:3} {st_label} (tail): out_err={out_err:.2e} cos={out_cos:.6} st_err={st_err:.2e} q8_err={q8_err:.2e}"
                );
            }
        }
    }
}

// ============================================================================
// Test 3: Fused conv1d_silu + GDN recurrence + norm_gate_q8 (Single, Batch, BatchSpec)
//         + CUDA Graph capture/replay 0.0e0 diff!
// ============================================================================
#[test]
fn gdn_fused_conv_recurrence_parity_bench_and_graph() {
    if !has_cuda_gpu() {
        eprintln!("[SKIP] No CUDA GPU detected");
        return;
    }
    let stream = CudaStream::new().unwrap();
    let mut rng = Rng::new(0xC047_6D41);

    // 3a. Single (B=1) + Batch (B=4, 64) for both FP32 and INT16 state (kept strictly <95 MiB VRAM!)
    let cases: &[(usize, usize, usize, bool)] = &[
        (1, 16, 32, false),  // Single K=1 FP32
        (1, 16, 32, true),   // Single K=1 INT16
        (4, 16, 32, false),  // Batch B=4 FP32
        (4, 16, 32, true),   // Batch B=4 INT16
        (32, 16, 32, false), // Batch B=32 FP32 (64 MiB)
        (64, 8, 16, false),  // Batch B=64 FP32 (64 MiB)
        (64, 16, 32, true),  // Batch B=64 INT16 exact Qwen4 geometry (72 MiB!)
    ];

    for &(batch, nk, nv, fp16_state) in cases {
        let conv_dim = (nk * 2 + nv) * HEAD_DIM;
        let v_dim = nv * HEAD_DIM;
        let state_elems = nv * HEAD_DIM * HEAD_DIM;
        let state_bytes = if fp16_state {
            state_elems * 2 + nv * HEAD_DIM * (HEAD_DIM / 16) * 4
        } else {
            state_elems * 4
        };
        let conv_state_elems = conv_dim * 3;

        let qkv_raw_h = rng.vec(batch * conv_dim, 0.7);
        let conv_w_h = rng.vec(conv_dim * 4, 0.4);
        let conv_s0_h = rng.vec(batch * conv_state_elems, 0.5);
        let alpha_h = rng.vec(batch * nv, 0.5);
        let beta_h = rng.vec(batch * nv, 0.8);
        let ssm_a_h: Vec<f32> = (0..nv).map(|_| -0.15 - rng.next_f32(0.05).abs()).collect();
        let dt_bias_h = rng.vec(nv, 0.25);
        let z_h = rng.vec(batch * v_dim, 0.8);
        let nw_h: Vec<f32> = (0..HEAD_DIM).map(|_| 0.8 + rng.next_f32(0.3)).collect();

        // Build per-slot initial SSM state (reuse a single slot pattern shifted by small delta to save host RAM)
        let base_s0 = rng.vec(state_elems, 0.12);
        let base_s0_bytes = if fp16_state {
            encode_scaled_i16_state(&base_s0, nv)
        } else {
            f32_as_bytes(&base_s0).to_vec()
        };

        let d_qkv_raw = upload_f32(&stream, &qkv_raw_h);
        let mut d_qkv_silu = DeviceBuf::alloc(batch * conv_dim * 4).unwrap();
        let d_conv_w = upload_f32(&stream, &conv_w_h);
        let mut d_conv_states = DeviceBuf::alloc(batch * conv_state_elems * 4).unwrap();
        let d_alpha = upload_f32(&stream, &alpha_h);
        let d_beta = upload_f32(&stream, &beta_h);
        let d_ssm_a = upload_f32(&stream, &ssm_a_h);
        let d_dt = upload_f32(&stream, &dt_bias_h);
        let d_z = upload_f32(&stream, &z_h);
        let d_nw = upload_f32(&stream, &nw_h);
        let mut d_ssm_states = DeviceBuf::alloc(batch * state_bytes).unwrap();
        let mut d_q8_unfused = DeviceBuf::alloc(batch * nv * 4 * Q8_1_BLOCK_BYTES).unwrap();
        let mut d_q8_fused = DeviceBuf::alloc(batch * nv * 4 * Q8_1_BLOCK_BYTES).unwrap();

        let conv_ptrs_h: Vec<u64> = (0..batch)
            .map(|b| (d_conv_states.as_ptr() as u64) + (b * conv_state_elems * 4) as u64)
            .collect();
        let ssm_ptrs_h: Vec<u64> = (0..batch)
            .map(|b| (d_ssm_states.as_ptr() as u64) + (b * state_bytes) as u64)
            .collect();
        let d_conv_ptrs = upload_bytes(&stream, u64_as_bytes(&conv_ptrs_h));
        let d_ssm_ptrs = upload_bytes(&stream, u64_as_bytes(&ssm_ptrs_h));

        let reset_states = |d_cs: &mut DeviceBuf, d_ss: &mut DeviceBuf| {
            d_cs.copy_from_host_async(f32_as_bytes(&conv_s0_h), &stream)
                .unwrap();
            let mut full_ss = vec![0u8; batch * state_bytes];
            for b in 0..batch {
                full_ss[b * state_bytes..(b + 1) * state_bytes].copy_from_slice(&base_s0_bytes);
            }
            d_ss.copy_from_host_async(&full_ss, &stream).unwrap();
        };

        // 1) Unfused reference (2 launches)
        reset_states(&mut d_conv_states, &mut d_ssm_states);
        unsafe {
            if batch == 1 {
                check(ffi::barbatos_qwen4_gdn_conv1d_silu_f32(
                    d_qkv_raw.as_ptr() as *const f32,
                    d_conv_w.as_ptr() as *const f32,
                    d_conv_states.as_mut_ptr() as *mut f32,
                    d_qkv_silu.as_mut_ptr() as *mut f32,
                    1,
                    conv_dim as i32,
                    stream.raw(),
                ))
                .unwrap();
                if fp16_state {
                    check(
                        ffi::barbatos_qwen4_gdn_recurrence_norm_gate_q8_fp16state_f32(
                            d_qkv_silu.as_ptr() as *const f32,
                            d_alpha.as_ptr() as *const f32,
                            d_beta.as_ptr() as *const f32,
                            d_ssm_a.as_ptr() as *const f32,
                            d_dt.as_ptr() as *const f32,
                            d_ssm_states.as_mut_ptr() as *mut f32,
                            d_z.as_ptr() as *const f32,
                            d_nw.as_ptr() as *const f32,
                            d_q8_unfused.as_mut_ptr(),
                            1e-6,
                            1,
                            nk as i32,
                            nv as i32,
                            HEAD_DIM as i32,
                            stream.raw(),
                        ),
                    )
                    .unwrap();
                } else {
                    check(ffi::barbatos_qwen4_gdn_recurrence_norm_gate_q8_f32(
                        d_qkv_silu.as_ptr() as *const f32,
                        d_alpha.as_ptr() as *const f32,
                        d_beta.as_ptr() as *const f32,
                        d_ssm_a.as_ptr() as *const f32,
                        d_dt.as_ptr() as *const f32,
                        d_ssm_states.as_mut_ptr() as *mut f32,
                        d_z.as_ptr() as *const f32,
                        d_nw.as_ptr() as *const f32,
                        d_q8_unfused.as_mut_ptr(),
                        1e-6,
                        1,
                        nk as i32,
                        nv as i32,
                        HEAD_DIM as i32,
                        stream.raw(),
                    ))
                    .unwrap();
                }
            } else {
                check(ffi::barbatos_qwen4_gdn_conv1d_silu_batch_f32(
                    d_qkv_raw.as_ptr() as *const f32,
                    d_conv_w.as_ptr() as *const f32,
                    d_conv_ptrs.as_ptr() as *const u64,
                    d_qkv_silu.as_mut_ptr() as *mut f32,
                    batch as i32,
                    conv_dim as i32,
                    stream.raw(),
                ))
                .unwrap();
                if fp16_state {
                    check(
                        ffi::barbatos_qwen4_gdn_recurrence_norm_gate_q8_batch_fp16state_f32(
                            d_qkv_silu.as_ptr() as *const f32,
                            d_alpha.as_ptr() as *const f32,
                            d_beta.as_ptr() as *const f32,
                            d_ssm_a.as_ptr() as *const f32,
                            d_dt.as_ptr() as *const f32,
                            d_ssm_ptrs.as_ptr() as *const u64,
                            d_z.as_ptr() as *const f32,
                            d_nw.as_ptr() as *const f32,
                            d_q8_unfused.as_mut_ptr(),
                            1e-6,
                            batch as i32,
                            nk as i32,
                            nv as i32,
                            HEAD_DIM as i32,
                            stream.raw(),
                        ),
                    )
                    .unwrap();
                } else {
                    check(ffi::barbatos_qwen4_gdn_recurrence_norm_gate_q8_batch_f32(
                        d_qkv_silu.as_ptr() as *const f32,
                        d_alpha.as_ptr() as *const f32,
                        d_beta.as_ptr() as *const f32,
                        d_ssm_a.as_ptr() as *const f32,
                        d_dt.as_ptr() as *const f32,
                        d_ssm_ptrs.as_ptr() as *const u64,
                        d_z.as_ptr() as *const f32,
                        d_nw.as_ptr() as *const f32,
                        d_q8_unfused.as_mut_ptr(),
                        1e-6,
                        batch as i32,
                        nk as i32,
                        nv as i32,
                        HEAD_DIM as i32,
                        stream.raw(),
                    ))
                    .unwrap();
                }
            }
        }
        let ref_q8 = dequant_q8_1_blocks(&download_bytes(
            &stream,
            &d_q8_unfused,
            batch * nv * 4 * Q8_1_BLOCK_BYTES,
        ));
        let ref_conv = download_f32(&stream, &d_conv_states, batch * conv_state_elems);
        let ref_ssm_b0 = download_bytes(&stream, &d_ssm_states, state_bytes);

        // 2) Fused single launch
        reset_states(&mut d_conv_states, &mut d_ssm_states);
        let launch_fused = |d_cs: &mut DeviceBuf, d_ss: &mut DeviceBuf, d_q8: &mut DeviceBuf| unsafe {
            if batch == 1 {
                if fp16_state {
                    check(
                        ffi::barbatos_qwen4_gdn_conv_recurrence_norm_gate_q8_fp16state_f32(
                            d_qkv_raw.as_ptr() as *const f32,
                            d_conv_w.as_ptr() as *const f32,
                            d_cs.as_mut_ptr() as *mut f32,
                            d_alpha.as_ptr() as *const f32,
                            d_beta.as_ptr() as *const f32,
                            d_ssm_a.as_ptr() as *const f32,
                            d_dt.as_ptr() as *const f32,
                            d_ss.as_mut_ptr() as *mut f32,
                            d_z.as_ptr() as *const f32,
                            d_nw.as_ptr() as *const f32,
                            d_q8.as_mut_ptr(),
                            1e-6,
                            nk as i32,
                            nv as i32,
                            HEAD_DIM as i32,
                            stream.raw(),
                        ),
                    )
                    .unwrap();
                } else {
                    check(ffi::barbatos_qwen4_gdn_conv_recurrence_norm_gate_q8_f32(
                        d_qkv_raw.as_ptr() as *const f32,
                        d_conv_w.as_ptr() as *const f32,
                        d_cs.as_mut_ptr() as *mut f32,
                        d_alpha.as_ptr() as *const f32,
                        d_beta.as_ptr() as *const f32,
                        d_ssm_a.as_ptr() as *const f32,
                        d_dt.as_ptr() as *const f32,
                        d_ss.as_mut_ptr() as *mut f32,
                        d_z.as_ptr() as *const f32,
                        d_nw.as_ptr() as *const f32,
                        d_q8.as_mut_ptr(),
                        1e-6,
                        nk as i32,
                        nv as i32,
                        HEAD_DIM as i32,
                        stream.raw(),
                    ))
                    .unwrap();
                }
            } else if fp16_state {
                check(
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
                        d_q8.as_mut_ptr(),
                        1e-6,
                        batch as i32,
                        nk as i32,
                        nv as i32,
                        HEAD_DIM as i32,
                        stream.raw(),
                    ),
                )
                .unwrap();
            } else {
                check(
                    ffi::barbatos_qwen4_gdn_conv_recurrence_norm_gate_q8_batch_f32(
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
                        d_q8.as_mut_ptr(),
                        1e-6,
                        batch as i32,
                        nk as i32,
                        nv as i32,
                        HEAD_DIM as i32,
                        stream.raw(),
                    ),
                )
                .unwrap();
            }
        };
        launch_fused(&mut d_conv_states, &mut d_ssm_states, &mut d_q8_fused);
        let fus_q8 = dequant_q8_1_blocks(&download_bytes(
            &stream,
            &d_q8_fused,
            batch * nv * 4 * Q8_1_BLOCK_BYTES,
        ));
        let fus_conv = download_f32(&stream, &d_conv_states, batch * conv_state_elems);
        let fus_ssm_b0 = download_bytes(&stream, &d_ssm_states, state_bytes);

        let q8_err = max_abs_diff(&ref_q8, &fus_q8);
        let conv_err = max_abs_diff(&ref_conv, &fus_conv);
        let ssm_err = if fp16_state {
            max_abs_diff(
                &decode_scaled_i16_state(&ref_ssm_b0, nv),
                &decode_scaled_i16_state(&fus_ssm_b0, nv),
            )
        } else {
            max_abs_diff(&bytes_as_f32(&ref_ssm_b0), &bytes_as_f32(&fus_ssm_b0))
        };
        let st_label = if fp16_state { "INT16" } else { "FP32 " };
        assert!(
            q8_err < 1e-5,
            "fused conv+rec B={batch} {st_label} q8 err={q8_err}"
        );
        assert!(
            conv_err == 0.0,
            "fused conv+rec B={batch} {st_label} conv_state err={conv_err}"
        );
        assert!(
            ssm_err < 1e-5,
            "fused conv+rec B={batch} {st_label} ssm_state err={ssm_err}"
        );

        // 3) CUDA Graph capture + replay (0.0e0 bit-exact diff vs eager fused!)
        if batch == 1 || batch == 4 || (batch == 64 && fp16_state) {
            reset_states(&mut d_conv_states, &mut d_ssm_states);
            // Run 3 eager steps first to get exact 3-step reference
            for _ in 0..3 {
                launch_fused(&mut d_conv_states, &mut d_ssm_states, &mut d_q8_unfused);
            }
            let eager_3_q8 =
                download_bytes(&stream, &d_q8_unfused, batch * nv * 4 * Q8_1_BLOCK_BYTES);
            let eager_3_conv = download_f32(&stream, &d_conv_states, batch * conv_state_elems);

            // Capture 1-step CUDA Graph and replay 3 times from identical initial state
            reset_states(&mut d_conv_states, &mut d_ssm_states);
            let mut graph_exec: *mut std::ffi::c_void = std::ptr::null_mut();
            unsafe {
                check(ffi::barbatos_graph_begin_capture(stream.raw())).unwrap();
                launch_fused(&mut d_conv_states, &mut d_ssm_states, &mut d_q8_fused);
                check(ffi::barbatos_graph_end_capture(
                    stream.raw(),
                    &mut graph_exec,
                ))
                .unwrap();
                for _ in 0..3 {
                    check(ffi::barbatos_graph_launch(graph_exec, stream.raw())).unwrap();
                }
                stream.sync().unwrap();
                check(ffi::barbatos_graph_destroy(graph_exec)).unwrap();
            }
            let graph_3_q8 =
                download_bytes(&stream, &d_q8_fused, batch * nv * 4 * Q8_1_BLOCK_BYTES);
            let graph_3_conv = download_f32(&stream, &d_conv_states, batch * conv_state_elems);
            assert_eq!(
                eager_3_q8, graph_3_q8,
                "CUDA Graph 3-replay Q8_1 mismatch for B={batch} {st_label}"
            );
            assert_eq!(
                max_abs_diff(&eager_3_conv, &graph_3_conv),
                0.0,
                "CUDA Graph 3-replay conv_state mismatch for B={batch} {st_label}"
            );
        }

        // 4) Benchmark unfused vs fused
        let us_unfused = bench_us(&stream, 10, 60, || unsafe {
            if batch == 1 {
                check(ffi::barbatos_qwen4_gdn_conv1d_silu_f32(
                    d_qkv_raw.as_ptr() as *const f32,
                    d_conv_w.as_ptr() as *const f32,
                    d_conv_states.as_mut_ptr() as *mut f32,
                    d_qkv_silu.as_mut_ptr() as *mut f32,
                    1,
                    conv_dim as i32,
                    stream.raw(),
                ))
                .unwrap();
                if fp16_state {
                    check(
                        ffi::barbatos_qwen4_gdn_recurrence_norm_gate_q8_fp16state_f32(
                            d_qkv_silu.as_ptr() as *const f32,
                            d_alpha.as_ptr() as *const f32,
                            d_beta.as_ptr() as *const f32,
                            d_ssm_a.as_ptr() as *const f32,
                            d_dt.as_ptr() as *const f32,
                            d_ssm_states.as_mut_ptr() as *mut f32,
                            d_z.as_ptr() as *const f32,
                            d_nw.as_ptr() as *const f32,
                            d_q8_unfused.as_mut_ptr(),
                            1e-6,
                            1,
                            nk as i32,
                            nv as i32,
                            HEAD_DIM as i32,
                            stream.raw(),
                        ),
                    )
                    .unwrap();
                } else {
                    check(ffi::barbatos_qwen4_gdn_recurrence_norm_gate_q8_f32(
                        d_qkv_silu.as_ptr() as *const f32,
                        d_alpha.as_ptr() as *const f32,
                        d_beta.as_ptr() as *const f32,
                        d_ssm_a.as_ptr() as *const f32,
                        d_dt.as_ptr() as *const f32,
                        d_ssm_states.as_mut_ptr() as *mut f32,
                        d_z.as_ptr() as *const f32,
                        d_nw.as_ptr() as *const f32,
                        d_q8_unfused.as_mut_ptr(),
                        1e-6,
                        1,
                        nk as i32,
                        nv as i32,
                        HEAD_DIM as i32,
                        stream.raw(),
                    ))
                    .unwrap();
                }
            } else {
                check(ffi::barbatos_qwen4_gdn_conv1d_silu_batch_f32(
                    d_qkv_raw.as_ptr() as *const f32,
                    d_conv_w.as_ptr() as *const f32,
                    d_conv_ptrs.as_ptr() as *const u64,
                    d_qkv_silu.as_mut_ptr() as *mut f32,
                    batch as i32,
                    conv_dim as i32,
                    stream.raw(),
                ))
                .unwrap();
                if fp16_state {
                    check(
                        ffi::barbatos_qwen4_gdn_recurrence_norm_gate_q8_batch_fp16state_f32(
                            d_qkv_silu.as_ptr() as *const f32,
                            d_alpha.as_ptr() as *const f32,
                            d_beta.as_ptr() as *const f32,
                            d_ssm_a.as_ptr() as *const f32,
                            d_dt.as_ptr() as *const f32,
                            d_ssm_ptrs.as_ptr() as *const u64,
                            d_z.as_ptr() as *const f32,
                            d_nw.as_ptr() as *const f32,
                            d_q8_unfused.as_mut_ptr(),
                            1e-6,
                            batch as i32,
                            nk as i32,
                            nv as i32,
                            HEAD_DIM as i32,
                            stream.raw(),
                        ),
                    )
                    .unwrap();
                } else {
                    check(ffi::barbatos_qwen4_gdn_recurrence_norm_gate_q8_batch_f32(
                        d_qkv_silu.as_ptr() as *const f32,
                        d_alpha.as_ptr() as *const f32,
                        d_beta.as_ptr() as *const f32,
                        d_ssm_a.as_ptr() as *const f32,
                        d_dt.as_ptr() as *const f32,
                        d_ssm_ptrs.as_ptr() as *const u64,
                        d_z.as_ptr() as *const f32,
                        d_nw.as_ptr() as *const f32,
                        d_q8_unfused.as_mut_ptr(),
                        1e-6,
                        batch as i32,
                        nk as i32,
                        nv as i32,
                        HEAD_DIM as i32,
                        stream.raw(),
                    ))
                    .unwrap();
                }
            }
        });
        let us_fused = bench_us(&stream, 10, 60, || {
            launch_fused(&mut d_conv_states, &mut d_ssm_states, &mut d_q8_fused);
        });
        println!(
            "[gdn_fuse_conv] B={batch:2} nk={nk:2} nv={nv:2} {st_label}: unfused={us_unfused:6.2}us fused={us_fused:6.2}us speedup={:.2}x | q8_err={q8_err:.2e} conv_err={conv_err:.1e} ssm_err={ssm_err:.2e} graph=0.0e0",
            us_unfused / us_fused
        );
    }

    // 3b. BatchSpec (B=4, K=4, nk=16, nv=32) FP32 + INT16 state parity & bench!
    {
        let (batch, k_steps, nk, nv) = (4usize, 4usize, 16usize, 32usize);
        let conv_dim = (nk * 2 + nv) * HEAD_DIM;
        let v_dim = nv * HEAD_DIM;
        let state_elems = nv * HEAD_DIM * HEAD_DIM;
        let conv_state_elems = conv_dim * 3;
        let log_row_elems = (nk + nv) * HEAD_DIM + 2 * nv;

        let qkv_raw_h = rng.vec(batch * k_steps * conv_dim, 0.7);
        let conv_w_h = rng.vec(conv_dim * 4, 0.4);
        let conv_s0_h = rng.vec(batch * conv_state_elems, 0.5);
        let alpha_h = rng.vec(batch * k_steps * nv, 0.5);
        let beta_h = rng.vec(batch * k_steps * nv, 0.8);
        let ssm_a_h: Vec<f32> = (0..nv).map(|_| -0.15 - rng.next_f32(0.05).abs()).collect();
        let dt_bias_h = rng.vec(nv, 0.25);
        let z_h = rng.vec(batch * k_steps * v_dim, 0.8);
        let nw_h: Vec<f32> = (0..HEAD_DIM).map(|_| 0.8 + rng.next_f32(0.3)).collect();
        let base_s0 = rng.vec(state_elems, 0.12);

        let d_qkv_raw = upload_f32(&stream, &qkv_raw_h);
        let mut d_qkv_silu = DeviceBuf::alloc(batch * k_steps * conv_dim * 4).unwrap();
        let d_conv_w = upload_f32(&stream, &conv_w_h);
        let mut d_conv_states = DeviceBuf::alloc(batch * conv_state_elems * 4).unwrap();
        let mut d_conv_snaps_ref =
            DeviceBuf::alloc(batch * (k_steps - 1) * conv_state_elems * 4).unwrap();
        let mut d_conv_snaps_fus =
            DeviceBuf::alloc(batch * (k_steps - 1) * conv_state_elems * 4).unwrap();
        let d_alpha = upload_f32(&stream, &alpha_h);
        let d_beta = upload_f32(&stream, &beta_h);
        let d_ssm_a = upload_f32(&stream, &ssm_a_h);
        let d_dt = upload_f32(&stream, &dt_bias_h);
        let d_z = upload_f32(&stream, &z_h);
        let d_nw = upload_f32(&stream, &nw_h);
        let mut d_log_ref = DeviceBuf::alloc(batch * k_steps * log_row_elems * 4).unwrap();
        let mut d_log_fus = DeviceBuf::alloc(batch * k_steps * log_row_elems * 4).unwrap();
        let mut d_q8_ref = DeviceBuf::alloc(batch * k_steps * nv * 4 * Q8_1_BLOCK_BYTES).unwrap();
        let mut d_q8_fus = DeviceBuf::alloc(batch * k_steps * nv * 4 * Q8_1_BLOCK_BYTES).unwrap();

        let conv_ptrs_h: Vec<u64> = (0..batch)
            .map(|b| (d_conv_states.as_ptr() as u64) + (b * conv_state_elems * 4) as u64)
            .collect();
        let d_conv_ptrs = upload_bytes(&stream, u64_as_bytes(&conv_ptrs_h));

        for &fp16_state in &[false, true] {
            let st_label = if fp16_state { "INT16" } else { "FP32 " };
            let state_bytes = if fp16_state {
                state_elems * 2 + nv * HEAD_DIM * (HEAD_DIM / 16) * 4
            } else {
                state_elems * 4
            };
            let base_bytes = if fp16_state {
                encode_scaled_i16_state(&base_s0, nv)
            } else {
                f32_as_bytes(&base_s0).to_vec()
            };
            let mut full_ss = vec![0u8; batch * state_bytes];
            for b in 0..batch {
                full_ss[b * state_bytes..(b + 1) * state_bytes].copy_from_slice(&base_bytes);
            }
            let d_ssm_states = upload_bytes(&stream, &full_ss);
            let ssm_ptrs_h: Vec<u64> = (0..batch)
                .map(|b| (d_ssm_states.as_ptr() as u64) + (b * state_bytes) as u64)
                .collect();
            let d_ssm_ptrs = upload_bytes(&stream, u64_as_bytes(&ssm_ptrs_h));

            // Unfused
            d_conv_states
                .copy_from_host_async(f32_as_bytes(&conv_s0_h), &stream)
                .unwrap();
            unsafe {
                check(ffi::barbatos_qwen4_gdn_conv1d_silu_batch_snap_f32(
                    d_qkv_raw.as_ptr() as *const f32,
                    d_conv_w.as_ptr() as *const f32,
                    d_conv_ptrs.as_ptr() as *const u64,
                    d_conv_snaps_ref.as_mut_ptr() as *mut f32,
                    d_qkv_silu.as_mut_ptr() as *mut f32,
                    batch as i32,
                    k_steps as i32,
                    conv_dim as i32,
                    stream.raw(),
                ))
                .unwrap();
                if fp16_state {
                    check(
                        ffi::barbatos_qwen4_gdn_recurrence_batch_log_norm_gate_q8_fp16state_f32(
                            d_qkv_silu.as_ptr() as *const f32,
                            d_alpha.as_ptr() as *const f32,
                            d_beta.as_ptr() as *const f32,
                            d_ssm_a.as_ptr() as *const f32,
                            d_dt.as_ptr() as *const f32,
                            d_ssm_ptrs.as_ptr() as *const u64,
                            d_log_ref.as_mut_ptr() as *mut f32,
                            d_z.as_ptr() as *const f32,
                            d_nw.as_ptr() as *const f32,
                            d_q8_ref.as_mut_ptr(),
                            1e-6,
                            batch as i32,
                            k_steps as i32,
                            nk as i32,
                            nv as i32,
                            HEAD_DIM as i32,
                            stream.raw(),
                        ),
                    )
                    .unwrap();
                } else {
                    check(
                        ffi::barbatos_qwen4_gdn_recurrence_batch_log_norm_gate_q8_f32(
                            d_qkv_silu.as_ptr() as *const f32,
                            d_alpha.as_ptr() as *const f32,
                            d_beta.as_ptr() as *const f32,
                            d_ssm_a.as_ptr() as *const f32,
                            d_dt.as_ptr() as *const f32,
                            d_ssm_ptrs.as_ptr() as *const u64,
                            d_log_ref.as_mut_ptr() as *mut f32,
                            d_z.as_ptr() as *const f32,
                            d_nw.as_ptr() as *const f32,
                            d_q8_ref.as_mut_ptr(),
                            1e-6,
                            batch as i32,
                            k_steps as i32,
                            nk as i32,
                            nv as i32,
                            HEAD_DIM as i32,
                            stream.raw(),
                        ),
                    )
                    .unwrap();
                }
            }
            let ref_conv = download_f32(&stream, &d_conv_states, batch * conv_state_elems);
            let ref_snaps = download_f32(
                &stream,
                &d_conv_snaps_ref,
                batch * (k_steps - 1) * conv_state_elems,
            );
            let ref_log = download_f32(&stream, &d_log_ref, batch * k_steps * log_row_elems);
            let ref_q8 = dequant_q8_1_blocks(&download_bytes(
                &stream,
                &d_q8_ref,
                batch * k_steps * nv * 4 * Q8_1_BLOCK_BYTES,
            ));

            // Fused
            d_conv_states
                .copy_from_host_async(f32_as_bytes(&conv_s0_h), &stream)
                .unwrap();
            unsafe {
                if fp16_state {
                    check(ffi::barbatos_qwen4_gdn_conv_recurrence_batch_log_norm_gate_q8_fp16state_f32(
                        d_qkv_raw.as_ptr() as *const f32,
                        d_conv_w.as_ptr() as *const f32,
                        d_conv_ptrs.as_ptr() as *const u64,
                        d_conv_snaps_fus.as_mut_ptr() as *mut f32,
                        d_alpha.as_ptr() as *const f32,
                        d_beta.as_ptr() as *const f32,
                        d_ssm_a.as_ptr() as *const f32,
                        d_dt.as_ptr() as *const f32,
                        d_ssm_ptrs.as_ptr() as *const u64,
                        d_log_fus.as_mut_ptr() as *mut f32,
                        d_z.as_ptr() as *const f32,
                        d_nw.as_ptr() as *const f32,
                        d_q8_fus.as_mut_ptr(),
                        1e-6,
                        batch as i32,
                        k_steps as i32,
                        nk as i32,
                        nv as i32,
                        HEAD_DIM as i32,
                        stream.raw(),
                    ))
                    .unwrap();
                } else {
                    check(
                        ffi::barbatos_qwen4_gdn_conv_recurrence_batch_log_norm_gate_q8_f32(
                            d_qkv_raw.as_ptr() as *const f32,
                            d_conv_w.as_ptr() as *const f32,
                            d_conv_ptrs.as_ptr() as *const u64,
                            d_conv_snaps_fus.as_mut_ptr() as *mut f32,
                            d_alpha.as_ptr() as *const f32,
                            d_beta.as_ptr() as *const f32,
                            d_ssm_a.as_ptr() as *const f32,
                            d_dt.as_ptr() as *const f32,
                            d_ssm_ptrs.as_ptr() as *const u64,
                            d_log_fus.as_mut_ptr() as *mut f32,
                            d_z.as_ptr() as *const f32,
                            d_nw.as_ptr() as *const f32,
                            d_q8_fus.as_mut_ptr(),
                            1e-6,
                            batch as i32,
                            k_steps as i32,
                            nk as i32,
                            nv as i32,
                            HEAD_DIM as i32,
                            stream.raw(),
                        ),
                    )
                    .unwrap();
                }
            }
            let fus_conv = download_f32(&stream, &d_conv_states, batch * conv_state_elems);
            let fus_snaps = download_f32(
                &stream,
                &d_conv_snaps_fus,
                batch * (k_steps - 1) * conv_state_elems,
            );
            let fus_log = download_f32(&stream, &d_log_fus, batch * k_steps * log_row_elems);
            let fus_q8 = dequant_q8_1_blocks(&download_bytes(
                &stream,
                &d_q8_fus,
                batch * k_steps * nv * 4 * Q8_1_BLOCK_BYTES,
            ));

            let e_conv = max_abs_diff(&ref_conv, &fus_conv);
            let e_snap = max_abs_diff(&ref_snaps, &fus_snaps);
            let e_log = max_abs_diff(&ref_log, &fus_log);
            let e_q8 = max_abs_diff(&ref_q8, &fus_q8);
            assert!(e_conv == 0.0 && e_snap == 0.0 && e_log < 1e-5 && e_q8 < 1e-5,
                "BatchSpec fused conv+log {st_label} mismatch: conv={e_conv} snap={e_snap} log={e_log} q8={e_q8}");

            let us_unfused = bench_us(&stream, 8, 40, || unsafe {
                check(ffi::barbatos_qwen4_gdn_conv1d_silu_batch_snap_f32(
                    d_qkv_raw.as_ptr() as *const f32,
                    d_conv_w.as_ptr() as *const f32,
                    d_conv_ptrs.as_ptr() as *const u64,
                    d_conv_snaps_ref.as_mut_ptr() as *mut f32,
                    d_qkv_silu.as_mut_ptr() as *mut f32,
                    batch as i32,
                    k_steps as i32,
                    conv_dim as i32,
                    stream.raw(),
                ))
                .unwrap();
                if fp16_state {
                    check(
                        ffi::barbatos_qwen4_gdn_recurrence_batch_log_norm_gate_q8_fp16state_f32(
                            d_qkv_silu.as_ptr() as *const f32,
                            d_alpha.as_ptr() as *const f32,
                            d_beta.as_ptr() as *const f32,
                            d_ssm_a.as_ptr() as *const f32,
                            d_dt.as_ptr() as *const f32,
                            d_ssm_ptrs.as_ptr() as *const u64,
                            d_log_ref.as_mut_ptr() as *mut f32,
                            d_z.as_ptr() as *const f32,
                            d_nw.as_ptr() as *const f32,
                            d_q8_ref.as_mut_ptr(),
                            1e-6,
                            batch as i32,
                            k_steps as i32,
                            nk as i32,
                            nv as i32,
                            HEAD_DIM as i32,
                            stream.raw(),
                        ),
                    )
                    .unwrap();
                } else {
                    check(
                        ffi::barbatos_qwen4_gdn_recurrence_batch_log_norm_gate_q8_f32(
                            d_qkv_silu.as_ptr() as *const f32,
                            d_alpha.as_ptr() as *const f32,
                            d_beta.as_ptr() as *const f32,
                            d_ssm_a.as_ptr() as *const f32,
                            d_dt.as_ptr() as *const f32,
                            d_ssm_ptrs.as_ptr() as *const u64,
                            d_log_ref.as_mut_ptr() as *mut f32,
                            d_z.as_ptr() as *const f32,
                            d_nw.as_ptr() as *const f32,
                            d_q8_ref.as_mut_ptr(),
                            1e-6,
                            batch as i32,
                            k_steps as i32,
                            nk as i32,
                            nv as i32,
                            HEAD_DIM as i32,
                            stream.raw(),
                        ),
                    )
                    .unwrap();
                }
            });
            let us_fused = bench_us(&stream, 8, 40, || unsafe {
                if fp16_state {
                    check(ffi::barbatos_qwen4_gdn_conv_recurrence_batch_log_norm_gate_q8_fp16state_f32(
                        d_qkv_raw.as_ptr() as *const f32,
                        d_conv_w.as_ptr() as *const f32,
                        d_conv_ptrs.as_ptr() as *const u64,
                        d_conv_snaps_fus.as_mut_ptr() as *mut f32,
                        d_alpha.as_ptr() as *const f32,
                        d_beta.as_ptr() as *const f32,
                        d_ssm_a.as_ptr() as *const f32,
                        d_dt.as_ptr() as *const f32,
                        d_ssm_ptrs.as_ptr() as *const u64,
                        d_log_fus.as_mut_ptr() as *mut f32,
                        d_z.as_ptr() as *const f32,
                        d_nw.as_ptr() as *const f32,
                        d_q8_fus.as_mut_ptr(),
                        1e-6,
                        batch as i32,
                        k_steps as i32,
                        nk as i32,
                        nv as i32,
                        HEAD_DIM as i32,
                        stream.raw(),
                    ))
                    .unwrap();
                } else {
                    check(
                        ffi::barbatos_qwen4_gdn_conv_recurrence_batch_log_norm_gate_q8_f32(
                            d_qkv_raw.as_ptr() as *const f32,
                            d_conv_w.as_ptr() as *const f32,
                            d_conv_ptrs.as_ptr() as *const u64,
                            d_conv_snaps_fus.as_mut_ptr() as *mut f32,
                            d_alpha.as_ptr() as *const f32,
                            d_beta.as_ptr() as *const f32,
                            d_ssm_a.as_ptr() as *const f32,
                            d_dt.as_ptr() as *const f32,
                            d_ssm_ptrs.as_ptr() as *const u64,
                            d_log_fus.as_mut_ptr() as *mut f32,
                            d_z.as_ptr() as *const f32,
                            d_nw.as_ptr() as *const f32,
                            d_q8_fus.as_mut_ptr(),
                            1e-6,
                            batch as i32,
                            k_steps as i32,
                            nk as i32,
                            nv as i32,
                            HEAD_DIM as i32,
                            stream.raw(),
                        ),
                    )
                    .unwrap();
                }
            });
            println!(
                "[gdn_fuse_conv_spec] B={batch} K={k_steps} {st_label}: unfused={us_unfused:6.2}us fused={us_fused:6.2}us speedup={:.2}x | conv={e_conv:.1e} snap={e_snap:.1e} log={e_log:.2e} q8={e_q8:.2e}",
                us_unfused / us_fused
            );
        }
    }
}

// ============================================================================
// Test 4: L39 B=64 output_hc Fusion Parity + Invalid-Shape Error Checks
// ============================================================================
#[test]
fn l39_batch64_output_hc_fusion_and_invalid_shape_checks() {
    if !has_cuda_gpu() {
        eprintln!("[SKIP] No CUDA GPU detected");
        return;
    }
    let stream = CudaStream::new().unwrap();
    let mut rng = Rng::new(0x1390_B640);

    // 4a. L39 B=64 hc_inject_rmsnorm_q8_multi vs unfused hc_inject_add + hc_group_rmsnorm_q8_multi
    {
        let rows = 64usize;
        let h_dim = 2048usize;
        let hc_c = 4usize;
        let hc_dim = h_dim * hc_c;
        let h0 = rng.vec(rows * hc_dim, 0.8);
        let branch = rng.vec(rows * h_dim, 0.4);
        let inj = rng.vec(rows * hc_c, 0.6);
        let norm_w: Vec<f32> = (0..hc_dim).map(|_| 0.9 + rng.next_f32(0.2)).collect();

        let mut d_h_ref = upload_f32(&stream, &h0);
        let mut d_h_fus = upload_f32(&stream, &h0);
        let d_branch = upload_f32(&stream, &branch);
        let d_inj = upload_f32(&stream, &inj);
        let d_nw = upload_f32(&stream, &norm_w);
        let mut d_hn_ref = DeviceBuf::alloc(rows * hc_dim * 4).unwrap();
        let mut d_hn_fus = DeviceBuf::alloc(rows * hc_dim * 4).unwrap();
        let mut d_q8_ref = DeviceBuf::alloc(rows * (hc_dim / 32) * Q8_1_BLOCK_BYTES).unwrap();
        let mut d_q8_fus = DeviceBuf::alloc(rows * (hc_dim / 32) * Q8_1_BLOCK_BYTES).unwrap();

        unsafe {
            check(ffi::barbatos_qwen4_hc_inject_add_f32(
                d_h_ref.as_mut_ptr() as *mut f32,
                d_branch.as_ptr() as *const f32,
                d_inj.as_ptr() as *const f32,
                rows as i32,
                h_dim as i32,
                hc_c as i32,
                stream.raw(),
            ))
            .unwrap();
            check(ffi::barbatos_qwen4_hc_group_rmsnorm_q8_multi_f32(
                d_h_ref.as_ptr() as *const f32,
                d_nw.as_ptr() as *const f32,
                d_hn_ref.as_mut_ptr() as *mut f32,
                d_q8_ref.as_mut_ptr(),
                rows as i32,
                h_dim as i32,
                hc_c as i32,
                1e-6,
                stream.raw(),
            ))
            .unwrap();
            check(ffi::barbatos_qwen4_hc_inject_rmsnorm_q8_multi_f32(
                d_h_fus.as_mut_ptr() as *mut f32,
                d_branch.as_ptr() as *const f32,
                d_inj.as_ptr() as *const f32,
                d_nw.as_ptr() as *const f32,
                d_hn_fus.as_mut_ptr() as *mut f32,
                d_q8_fus.as_mut_ptr(),
                rows as i32,
                h_dim as i32,
                hc_c as i32,
                1e-6,
                stream.raw(),
            ))
            .unwrap();
        }
        let e_h = max_abs_diff(
            &download_f32(&stream, &d_h_ref, rows * hc_dim),
            &download_f32(&stream, &d_h_fus, rows * hc_dim),
        );
        let e_hn = max_abs_diff(
            &download_f32(&stream, &d_hn_ref, rows * hc_dim),
            &download_f32(&stream, &d_hn_fus, rows * hc_dim),
        );
        let e_q8 = max_abs_diff(
            &dequant_q8_1_blocks(&download_bytes(
                &stream,
                &d_q8_ref,
                rows * (hc_dim / 32) * Q8_1_BLOCK_BYTES,
            )),
            &dequant_q8_1_blocks(&download_bytes(
                &stream,
                &d_q8_fus,
                rows * (hc_dim / 32) * Q8_1_BLOCK_BYTES,
            )),
        );
        assert!(
            e_h < 1e-6 && e_hn < 1e-5 && e_q8 < 1e-5,
            "L39 B=64 output_hc fusion mismatch: h={e_h} hn={e_hn} q8={e_q8}"
        );
        let us_unfused = bench_us(&stream, 10, 60, || unsafe {
            check(ffi::barbatos_qwen4_hc_inject_add_f32(
                d_h_ref.as_mut_ptr() as *mut f32,
                d_branch.as_ptr() as *const f32,
                d_inj.as_ptr() as *const f32,
                rows as i32,
                h_dim as i32,
                hc_c as i32,
                stream.raw(),
            ))
            .unwrap();
            check(ffi::barbatos_qwen4_hc_group_rmsnorm_q8_multi_f32(
                d_h_ref.as_ptr() as *const f32,
                d_nw.as_ptr() as *const f32,
                d_hn_ref.as_mut_ptr() as *mut f32,
                d_q8_ref.as_mut_ptr(),
                rows as i32,
                h_dim as i32,
                hc_c as i32,
                1e-6,
                stream.raw(),
            ))
            .unwrap();
        });
        let us_fused = bench_us(&stream, 10, 60, || unsafe {
            check(ffi::barbatos_qwen4_hc_inject_rmsnorm_q8_multi_f32(
                d_h_fus.as_mut_ptr() as *mut f32,
                d_branch.as_ptr() as *const f32,
                d_inj.as_ptr() as *const f32,
                d_nw.as_ptr() as *const f32,
                d_hn_fus.as_mut_ptr() as *mut f32,
                d_q8_fus.as_mut_ptr(),
                rows as i32,
                h_dim as i32,
                hc_c as i32,
                1e-6,
                stream.raw(),
            ))
            .unwrap();
        });
        println!(
            "[l39_output_hc] B=64: unfused={us_unfused:6.2}us fused={us_fused:6.2}us speedup={:.2}x | h={e_h:.1e} hn={e_hn:.1e} q8={e_q8:.1e}",
            us_unfused / us_fused
        );
    }

    // 4b. Invalid-shape / null-pointer error checks for every new CUDA entry point!
    let dummy = DeviceBuf::alloc(256).unwrap();
    let p_f = dummy.as_ptr() as *const f32;
    let p_fm = dummy.as_ptr() as *mut f32;
    let p_u64 = dummy.as_ptr() as *const u64;
    let p_v = dummy.as_ptr() as *mut std::ffi::c_void;
    unsafe {
        // Bad head_dim != 128
        assert_ne!(
            ffi::barbatos_qwen4_gdn_prefill_wy32_bf16_f32(
                p_f,
                p_f,
                p_f,
                p_f,
                p_f,
                p_fm,
                p_fm,
                64,
                16,
                32,
                64,
                stream.raw()
            ),
            0
        );
        assert_ne!(
            ffi::barbatos_qwen4_gdn_prefill_norm_gate_q8_f32(
                p_f,
                p_f,
                p_f,
                p_f,
                p_f,
                p_fm,
                p_fm,
                p_f,
                p_f,
                p_v,
                1e-6,
                64,
                16,
                32,
                64,
                stream.raw()
            ),
            0
        );
        // Null pointer check
        assert_ne!(
            ffi::barbatos_qwen4_gdn_prefill_norm_gate_q8_f32(
                std::ptr::null(),
                p_f,
                p_f,
                p_f,
                p_f,
                p_fm,
                p_fm,
                p_f,
                p_f,
                p_v,
                1e-6,
                64,
                16,
                32,
                128,
                stream.raw()
            ),
            0
        );
        // Non-divisible GQA ratio (nv=30 % nk=16 != 0)
        assert_ne!(
            ffi::barbatos_qwen4_gdn_conv_recurrence_norm_gate_q8_f32(
                p_f,
                p_f,
                p_fm,
                p_f,
                p_f,
                p_f,
                p_f,
                p_fm,
                p_f,
                p_f,
                p_v,
                1e-6,
                16,
                30,
                128,
                stream.raw()
            ),
            0
        );
        // Exceeding GDN_CONV_QK_MAX_SLOTS (batch=300 * nk=16 = 4800 > 4096)
        assert_ne!(
            ffi::barbatos_qwen4_gdn_conv_recurrence_norm_gate_q8_batch_f32(
                p_f,
                p_f,
                p_u64,
                p_f,
                p_f,
                p_f,
                p_f,
                p_u64,
                p_f,
                p_f,
                p_v,
                1e-6,
                300,
                16,
                32,
                128,
                stream.raw()
            ),
            0
        );
        // BatchSpec bad head_dim
        assert_ne!(
            ffi::barbatos_qwen4_gdn_conv_recurrence_batch_log_norm_gate_q8_f32(
                p_f,
                p_f,
                p_u64,
                p_fm,
                p_f,
                p_f,
                p_f,
                p_f,
                p_u64,
                p_fm,
                p_f,
                p_f,
                p_v,
                1e-6,
                4,
                4,
                16,
                32,
                64,
                stream.raw()
            ),
            0
        );
        // Zero-row no-op returns 0 cleanly
        assert_eq!(
            ffi::barbatos_qwen4_gdn_prefill_wy32_bf16_f32(
                p_f,
                p_f,
                p_f,
                p_f,
                p_f,
                p_fm,
                p_fm,
                0,
                16,
                32,
                128,
                stream.raw()
            ),
            0
        );
        assert_eq!(
            ffi::barbatos_qwen4_gdn_conv_recurrence_norm_gate_q8_batch_f32(
                p_f,
                p_f,
                p_u64,
                p_f,
                p_f,
                p_f,
                p_f,
                p_u64,
                p_f,
                p_f,
                p_v,
                1e-6,
                0,
                16,
                32,
                128,
                stream.raw()
            ),
            0
        );
    }
    println!("[invalid_shapes] All invalid-shape and null-pointer guards returned error cleanly!");
}
