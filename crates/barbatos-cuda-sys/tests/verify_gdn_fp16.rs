// Standalone Blackwell GPU integration test for opt-in FP16 GDN recurrent state.
// Drop into `crates/barbatos-cuda-sys/tests/verify_gdn_fp16.rs` and run with:
//   cargo test -p barbatos-cuda-sys --test verify_gdn_fp16 -- --ignored --nocapture
#![cfg(target_os = "linux")]

use std::time::Instant;

use barbatos_cuda_sys::*;

const NUM_K_HEADS: usize = 16;
const NUM_V_HEADS: usize = 32;
const HEAD_DIM: usize = 128;
const CONV_DIM: usize = (NUM_K_HEADS * 2 + NUM_V_HEADS) * HEAD_DIM; // 8192
const V_DIM: usize = NUM_V_HEADS * HEAD_DIM; // 4096
const STATE_ELEMS: usize = NUM_V_HEADS * HEAD_DIM * HEAD_DIM; // 524288
const STATE_BYTES_F32: usize = STATE_ELEMS * 4; // 2 MiB
const STATE_BYTES_F16: usize = STATE_ELEMS * 2; // 1 MiB
const LOG_ROW_ELEMS: usize = (NUM_K_HEADS + NUM_V_HEADS) * HEAD_DIM + 2 * NUM_V_HEADS; // 6208

const LAYERS: usize = 30;

fn f32_as_bytes(s: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
}

fn bytes_as_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

// Deterministic IEEE-754 binary16 round-to-nearest-even conversion (no external crate).
fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 0xff {
        return sign | if frac != 0 { 0x7e00 } else { 0x7c00 };
    }
    let unbiased = exp - 127;
    let half_exp = unbiased + 15;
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
        let halfway = 1u32 << (shift - 1);
        if rem > halfway || (rem == halfway && (h & 1) != 0) {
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

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as i32;
    let frac = (h & 0x03ff) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut f = frac;
        let mut e = -14i32;
        while (f & 0x400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x03ff;
        return f32::from_bits(sign | (((e + 127) as u32) << 23) | (f << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | if frac != 0 { 0x0040_0000 } else { 0 });
    }
    f32::from_bits(sign | (((exp - 15 + 127) as u32) << 23) | (frac << 13))
}

fn f32_to_f16_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for &x in v {
        out.extend_from_slice(&f32_to_f16_bits(x).to_le_bytes());
    }
    out
}

fn f16_bytes_to_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(2)
        .map(|c| f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect()
}

fn round_via_f16(v: &[f32]) -> Vec<f32> {
    v.iter()
        .map(|&x| f16_bits_to_f32(f32_to_f16_bits(x)))
        .collect()
}

fn upload_f32(stream: &CudaStream, data: &[f32]) -> DeviceBuf {
    let mut b = DeviceBuf::alloc(data.len() * 4).unwrap();
    b.copy_from_host_async(f32_as_bytes(data), stream).unwrap();
    stream.sync().unwrap();
    b
}

fn upload_bytes(stream: &CudaStream, data: &[u8]) -> DeviceBuf {
    let mut b = DeviceBuf::alloc(data.len()).unwrap();
    b.copy_from_host_async(data, stream).unwrap();
    stream.sync().unwrap();
    b
}

fn download_bytes(stream: &CudaStream, buf: &DeviceBuf, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    buf.copy_to_host_async(&mut out[..], stream).unwrap();
    stream.sync().unwrap();
    out
}

fn download_f32(stream: &CudaStream, buf: &DeviceBuf, len: usize) -> Vec<f32> {
    bytes_as_f32(&download_bytes(stream, buf, len * 4))
}

fn download_f16_as_f32(stream: &CudaStream, buf: &DeviceBuf, len: usize) -> Vec<f32> {
    f16_bytes_to_f32(&download_bytes(stream, buf, len * 2))
}

fn all_finite(v: &[f32]) -> bool {
    v.iter().all(|x| x.is_finite())
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x as f64 * y as f64;
        na += x as f64 * x as f64;
        nb += y as f64 * y as f64;
    }
    if na == 0.0 && nb == 0.0 {
        1.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn max_abs(v: &[f32]) -> f32 {
    v.iter().map(|x| x.abs()).fold(0.0f32, f32::max)
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x >> 32) as u32
    }
    fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next_u32() as f64) / (u32::MAX as f64);
        lo + (hi - lo) * (u as f32)
    }
    fn normalish(&mut self) -> f32 {
        (self.uniform(-1.0, 1.0)
            + self.uniform(-1.0, 1.0)
            + self.uniform(-1.0, 1.0)
            + self.uniform(-1.0, 1.0))
            * 0.5
    }
}

// Realistic unit-L2 q/k per head, random v per v-head for each row.
fn make_qkv(rows: usize, rng: &mut Rng) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * CONV_DIM];
    for r in 0..rows {
        let row = &mut out[r * CONV_DIM..(r + 1) * CONV_DIM];
        for hk in 0..NUM_K_HEADS {
            let q_off = hk * HEAD_DIM;
            let k_off = NUM_K_HEADS * HEAD_DIM + hk * HEAD_DIM;
            let mut q_sq = 0.0f32;
            for d in 0..HEAD_DIM {
                let v = rng.normalish();
                row[q_off + d] = v;
                q_sq += v * v;
            }
            let q_inv = 1.0 / (q_sq.sqrt() + 1e-6);
            for d in 0..HEAD_DIM {
                row[q_off + d] *= q_inv;
            }
            let mut k_sq = 0.0f32;
            for d in 0..HEAD_DIM {
                let v = rng.normalish();
                row[k_off + d] = v;
                k_sq += v * v;
            }
            let k_inv = 1.0 / (k_sq.sqrt() + 1e-6);
            for d in 0..HEAD_DIM {
                row[k_off + d] *= k_inv;
            }
        }
        for hv in 0..NUM_V_HEADS {
            let v_off = NUM_K_HEADS * 2 * HEAD_DIM + hv * HEAD_DIM;
            for d in 0..HEAD_DIM {
                row[v_off + d] = rng.normalish();
            }
        }
    }
    out
}

fn make_params(rows: usize, rng: &mut Rng) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    // Negative ssm_a, negative dt_bias, small alpha -> decay in ~[0.96, 0.995].
    let ssm_a: Vec<f32> = (0..NUM_V_HEADS)
        .map(|h| -(0.05 + 0.15 * ((h % 8) as f32) / 7.0))
        .collect();
    let dt_bias: Vec<f32> = (0..NUM_V_HEADS)
        .map(|h| -2.0 - 0.1 * ((h % 4) as f32))
        .collect();
    let alpha: Vec<f32> = (0..rows * NUM_V_HEADS)
        .map(|_| rng.uniform(-0.3, 0.3))
        .collect();
    let beta_raw: Vec<f32> = (0..rows * NUM_V_HEADS)
        .map(|_| rng.normalish() * 1.5)
        .collect();
    (ssm_a, dt_bias, alpha, beta_raw)
}

fn make_state_base(rng: &mut Rng) -> Vec<f32> {
    (0..STATE_ELEMS).map(|_| rng.normalish() * 0.1).collect()
}

fn lane_state(base: &[f32], lane: usize) -> Vec<f32> {
    let scale = 1.0 + 0.01 * lane as f32;
    let bias = 0.001 * lane as f32;
    base.iter().map(|&x| x * scale + bias).collect()
}

fn make_ptr_table(bufs: &[DeviceBuf], stream: &CudaStream) -> DeviceBuf {
    let mut ptrs = Vec::with_capacity(bufs.len());
    for b in bufs {
        ptrs.push(b.as_ptr() as u64);
    }
    let bytes = unsafe {
        std::slice::from_raw_parts(ptrs.as_ptr() as *const u8, ptrs.len() * 8)
    };
    let mut out = DeviceBuf::alloc(ptrs.len() * 8).unwrap();
    out.copy_from_host_async(bytes, stream).unwrap();
    stream.sync().unwrap();
    out
}

fn launch_single(
    stream: &CudaStream,
    fp16: bool,
    qkv: &DeviceBuf,
    alpha: &DeviceBuf,
    beta: &DeviceBuf,
    ssm_a: &DeviceBuf,
    dt_bias: &DeviceBuf,
    state: &mut DeviceBuf,
    out: &mut DeviceBuf,
    rows: usize,
) {
    if fp16 {
        check(unsafe {
            ffi::barbatos_qwen4_gdn_recurrence_1row_fp16state_f32(
                qkv.as_ptr() as *const f32,
                alpha.as_ptr() as *const f32,
                beta.as_ptr() as *const f32,
                ssm_a.as_ptr() as *const f32,
                dt_bias.as_ptr() as *const f32,
                state.as_mut_ptr() as *mut f32,
                out.as_mut_ptr() as *mut f32,
                rows as i32,
                NUM_K_HEADS as i32,
                NUM_V_HEADS as i32,
                HEAD_DIM as i32,
                stream.raw(),
            )
        })
        .unwrap();
    } else {
        check(unsafe {
            ffi::barbatos_qwen4_gdn_recurrence_f32(
                qkv.as_ptr() as *const f32,
                alpha.as_ptr() as *const f32,
                beta.as_ptr() as *const f32,
                ssm_a.as_ptr() as *const f32,
                dt_bias.as_ptr() as *const f32,
                state.as_mut_ptr() as *mut f32,
                out.as_mut_ptr() as *mut f32,
                rows as i32,
                NUM_K_HEADS as i32,
                NUM_V_HEADS as i32,
                HEAD_DIM as i32,
                stream.raw(),
            )
        })
        .unwrap();
    }
}

fn launch_batch(
    stream: &CudaStream,
    fp16: bool,
    qkv: &DeviceBuf,
    alpha: &DeviceBuf,
    beta: &DeviceBuf,
    ssm_a: &DeviceBuf,
    dt_bias: &DeviceBuf,
    ssm_ptrs: &DeviceBuf,
    out: &mut DeviceBuf,
    batch: usize,
) {
    if fp16 {
        check(unsafe {
            ffi::barbatos_qwen4_gdn_recurrence_batch_fp16state_f32(
                qkv.as_ptr() as *const f32,
                alpha.as_ptr() as *const f32,
                beta.as_ptr() as *const f32,
                ssm_a.as_ptr() as *const f32,
                dt_bias.as_ptr() as *const f32,
                ssm_ptrs.as_ptr() as *const u64,
                out.as_mut_ptr() as *mut f32,
                batch as i32,
                NUM_K_HEADS as i32,
                NUM_V_HEADS as i32,
                HEAD_DIM as i32,
                stream.raw(),
            )
        })
        .unwrap();
    } else {
        check(unsafe {
            ffi::barbatos_qwen4_gdn_recurrence_batch_f32(
                qkv.as_ptr() as *const f32,
                alpha.as_ptr() as *const f32,
                beta.as_ptr() as *const f32,
                ssm_a.as_ptr() as *const f32,
                dt_bias.as_ptr() as *const f32,
                ssm_ptrs.as_ptr() as *const u64,
                out.as_mut_ptr() as *mut f32,
                batch as i32,
                NUM_K_HEADS as i32,
                NUM_V_HEADS as i32,
                HEAD_DIM as i32,
                stream.raw(),
            )
        })
        .unwrap();
    }
}

fn test_single_and_batch_parity(stream: &CudaStream) {
    let mut rng = Rng::new(0x51a7_c0de_1234_5678);
    let (ssm_a_v, dt_v, alpha_v, beta_v) = make_params(24, &mut rng);
    let qkv_v = make_qkv(24, &mut rng);
    let base = make_state_base(&mut rng);

    let ssm_a = upload_f32(stream, &ssm_a_v);
    let dt_bias = upload_f32(stream, &dt_v);
    let alpha = upload_f32(stream, &alpha_v);
    let beta = upload_f32(stream, &beta_v);
    let qkv = upload_f32(stream, &qkv_v);

    // --- Single-step (rows=1) ---
    let s0 = round_via_f16(&lane_state(&base, 0));
    let mut st32 = upload_f32(stream, &s0);
    let mut st16 = upload_bytes(stream, &f32_to_f16_bytes(&s0));
    let mut out32 = DeviceBuf::alloc(V_DIM * 4).unwrap();
    let mut out16 = DeviceBuf::alloc(V_DIM * 4).unwrap();
    launch_single(stream, false, &qkv, &alpha, &beta, &ssm_a, &dt_bias, &mut st32, &mut out32, 1);
    launch_single(stream, true, &qkv, &alpha, &beta, &ssm_a, &dt_bias, &mut st16, &mut out16, 1);
    stream.sync().unwrap();
    let o32 = download_f32(stream, &out32, V_DIM);
    let o16 = download_f32(stream, &out16, V_DIM);
    let r32 = download_f32(stream, &st32, STATE_ELEMS);
    let r16 = download_f16_as_f32(stream, &st16, STATE_ELEMS);
    assert!(all_finite(&o16) && all_finite(&r16), "single-step fp16 non-finite");
    let cos_o = cosine(&o32, &o16);
    let cos_s = cosine(&r32, &r16);
    let max_e = max_abs_diff(&r32, &r16);
    println!(
        "[gdn_fp16 single] out_cos={cos_o:.9} state_cos={cos_s:.9} state_max_abs_err={max_e:.6e}"
    );
    assert!(cos_o > 0.9999, "single-step output cosine {cos_o} <= 0.9999");
    assert!(cos_s > 0.9999, "single-step state cosine {cos_s} <= 0.9999");
    assert!(max_e < 1e-2, "single-step max abs error {max_e}");

    // --- Batched B=24 ---
    const B: usize = 24;
    let mut st32_lanes = Vec::with_capacity(B);
    let mut st16_lanes = Vec::with_capacity(B);
    let mut init_lanes: Vec<Vec<f32>> = Vec::with_capacity(B);
    for b in 0..B {
        let s = round_via_f16(&lane_state(&base, b));
        st32_lanes.push(upload_f32(stream, &s));
        st16_lanes.push(upload_bytes(stream, &f32_to_f16_bytes(&s)));
        init_lanes.push(s);
    }
    let ptrs32 = make_ptr_table(&st32_lanes, stream);
    let ptrs16 = make_ptr_table(&st16_lanes, stream);
    let mut bout32 = DeviceBuf::alloc(B * V_DIM * 4).unwrap();
    let mut bout16 = DeviceBuf::alloc(B * V_DIM * 4).unwrap();
    launch_batch(stream, false, &qkv, &alpha, &beta, &ssm_a, &dt_bias, &ptrs32, &mut bout32, B);
    launch_batch(stream, true, &qkv, &alpha, &beta, &ssm_a, &dt_bias, &ptrs16, &mut bout16, B);
    stream.sync().unwrap();
    let bo32 = download_f32(stream, &bout32, B * V_DIM);
    let bo16 = download_f32(stream, &bout16, B * V_DIM);
    let mut bs32 = Vec::with_capacity(B * STATE_ELEMS);
    let mut bs16 = Vec::with_capacity(B * STATE_ELEMS);
    for b in 0..B {
        bs32.extend(download_f32(stream, &st32_lanes[b], STATE_ELEMS));
        bs16.extend(download_f16_as_f32(stream, &st16_lanes[b], STATE_ELEMS));
    }
    assert!(
        all_finite(&bo16) && all_finite(&bs16),
        "batched B=24 fp16 non-finite"
    );
    let cos_bo = cosine(&bo32, &bo16);
    let cos_bs = cosine(&bs32, &bs16);
    let max_bs = max_abs_diff(&bs32, &bs16);
    println!(
        "[gdn_fp16 batch B=24] out_cos={cos_bo:.9} state_cos={cos_bs:.9} state_max_abs_err={max_bs:.6e}"
    );
    assert!(cos_bo > 0.9999, "batched B=24 output cosine {cos_bo} <= 0.9999");
    assert!(cos_bs > 0.9999, "batched B=24 state cosine {cos_bs} <= 0.9999");
    assert!(max_bs < 1e-2, "batched B=24 max abs error {max_bs}");
    drop(init_lanes);
}

fn test_batch_snap_commit_rollback(stream: &CudaStream) {
    // B=6 lanes, k_steps=6; lane b commits keep_lens[b] = b+1 (covers 1..=6 rollback depths).
    const B: usize = 6;
    const K: usize = 6;
    let mut rng = Rng::new(0xbada_55ab_2026_0001);
    let rows = B * K;
    let qkv_v = make_qkv(rows, &mut rng);
    let (ssm_a_v, dt_v, alpha_v, beta_v) = make_params(rows, &mut rng);
    let base = make_state_base(&mut rng);

    let qkv = upload_f32(stream, &qkv_v);
    let ssm_a = upload_f32(stream, &ssm_a_v);
    let dt_bias = upload_f32(stream, &dt_v);
    let alpha = upload_f32(stream, &alpha_v);
    let beta = upload_f32(stream, &beta_v);

    let mut states = Vec::with_capacity(B);
    let mut init_lanes = Vec::with_capacity(B);
    let mut init_bytes = Vec::with_capacity(B);
    for b in 0..B {
        let s = round_via_f16(&lane_state(&base, b));
        let bytes = f32_to_f16_bytes(&s);
        states.push(upload_bytes(stream, &bytes));
        init_lanes.push(s);
        init_bytes.push(bytes);
    }
    let ssm_ptrs = make_ptr_table(&states, stream);
    let mut log = DeviceBuf::alloc(rows * LOG_ROW_ELEMS * 4).unwrap();
    let mut out = DeviceBuf::alloc(rows * V_DIM * 4).unwrap();

    check(unsafe {
        ffi::barbatos_qwen4_gdn_recurrence_batch_log_fp16state_f32(
            qkv.as_ptr() as *const f32,
            alpha.as_ptr() as *const f32,
            beta.as_ptr() as *const f32,
            ssm_a.as_ptr() as *const f32,
            dt_bias.as_ptr() as *const f32,
            ssm_ptrs.as_ptr() as *const u64,
            log.as_mut_ptr() as *mut f32,
            out.as_mut_ptr() as *mut f32,
            B as i32,
            K as i32,
            NUM_K_HEADS as i32,
            NUM_V_HEADS as i32,
            HEAD_DIM as i32,
            stream.raw(),
        )
    })
    .unwrap();

    let keep_lens_h: Vec<i32> = (0..B).map(|b| (b + 1) as i32).collect();
    let keep_lens = upload_bytes(
        stream,
        unsafe {
            std::slice::from_raw_parts(
                keep_lens_h.as_ptr() as *const u8,
                keep_lens_h.len() * 4,
            )
        },
    );

    check(unsafe {
        ffi::barbatos_qwen4_gdn_commit_batch_all_fp16state_f32(
            ssm_ptrs.as_ptr() as *const u64,
            log.as_ptr() as *const f32,
            keep_lens.as_ptr() as *const i32,
            1,
            B as i32,
            K as i32,
            NUM_K_HEADS as i32,
            NUM_V_HEADS as i32,
            stream.raw(),
        )
    })
    .unwrap();
    stream.sync().unwrap();

    let mut worst_err = 0.0f32;
    let mut min_cos = 1.0f64;
    for b in 0..B {
        let commit_state = download_f16_as_f32(stream, &states[b], STATE_ELEMS);
        let keep = keep_lens_h[b] as usize;
        // Serial FP16 reference starting from the exact same initial lane state.
        let mut ref_state = upload_bytes(stream, &init_bytes[b]);
        let mut ref_out = DeviceBuf::alloc(keep * V_DIM * 4).unwrap();
        let qkv_off = b * K * CONV_DIM;
        let alpha_off = b * K * NUM_V_HEADS;
        check(unsafe {
            ffi::barbatos_qwen4_gdn_recurrence_1row_fp16state_f32(
                (qkv.as_ptr() as *const f32).add(qkv_off),
                (alpha.as_ptr() as *const f32).add(alpha_off),
                (beta.as_ptr() as *const f32).add(alpha_off),
                ssm_a.as_ptr() as *const f32,
                dt_bias.as_ptr() as *const f32,
                ref_state.as_mut_ptr() as *mut f32,
                ref_out.as_mut_ptr() as *mut f32,
                keep as i32,
                NUM_K_HEADS as i32,
                NUM_V_HEADS as i32,
                HEAD_DIM as i32,
                stream.raw(),
            )
        })
        .unwrap();
        stream.sync().unwrap();
        let ref_s = download_f16_as_f32(stream, &ref_state, STATE_ELEMS);
        assert!(all_finite(&commit_state), "commit state non-finite lane {b}");
        assert!(all_finite(&ref_s), "serial ref state non-finite lane {b}");
        let c = cosine(&commit_state, &ref_s);
        let e = max_abs_diff(&commit_state, &ref_s);
        worst_err = worst_err.max(e);
        min_cos = min_cos.min(c);
    }
    println!(
        "[gdn_fp16 batch_snap/commit B=6 K=6] min_state_cos={min_cos:.9} worst_max_abs_err={worst_err:.6e}"
    );
    assert!(min_cos > 0.9999, "rollback state cosine {min_cos} <= 0.9999");
    assert!(worst_err < 1e-2, "rollback worst max abs error {worst_err}");
    let _ = init_lanes;
}

fn test_wy16_prefill_parity(stream: &CudaStream) {
    const ROWS: usize = 256;
    let mut rng = Rng::new(0x0d15_ca7e_2026_0002);
    let qkv_v = make_qkv(ROWS, &mut rng);
    let (ssm_a_v, dt_v, alpha_v, beta_v) = make_params(ROWS, &mut rng);
    let s0 = round_via_f16(&lane_state(&make_state_base(&mut rng), 0));

    let qkv = upload_f32(stream, &qkv_v);
    let ssm_a = upload_f32(stream, &ssm_a_v);
    let dt_bias = upload_f32(stream, &dt_v);
    let alpha = upload_f32(stream, &alpha_v);
    let beta = upload_f32(stream, &beta_v);
    let mut st32 = upload_f32(stream, &s0);
    let mut st16 = upload_bytes(stream, &f32_to_f16_bytes(&s0));
    let mut out32 = DeviceBuf::alloc(ROWS * V_DIM * 4).unwrap();
    let mut out16 = DeviceBuf::alloc(ROWS * V_DIM * 4).unwrap();

    check(unsafe {
        ffi::barbatos_qwen4_gdn_prefill_wy16_f32(
            qkv.as_ptr() as *const f32,
            alpha.as_ptr() as *const f32,
            beta.as_ptr() as *const f32,
            ssm_a.as_ptr() as *const f32,
            dt_bias.as_ptr() as *const f32,
            st32.as_mut_ptr() as *mut f32,
            out32.as_mut_ptr() as *mut f32,
            ROWS as i32,
            NUM_K_HEADS as i32,
            NUM_V_HEADS as i32,
            HEAD_DIM as i32,
            stream.raw(),
        )
    })
    .unwrap();
    check(unsafe {
        ffi::barbatos_qwen4_gdn_prefill_wy16_fp16state_f32(
            qkv.as_ptr() as *const f32,
            alpha.as_ptr() as *const f32,
            beta.as_ptr() as *const f32,
            ssm_a.as_ptr() as *const f32,
            dt_bias.as_ptr() as *const f32,
            st16.as_mut_ptr() as *mut f32,
            out16.as_mut_ptr() as *mut f32,
            ROWS as i32,
            NUM_K_HEADS as i32,
            NUM_V_HEADS as i32,
            HEAD_DIM as i32,
            stream.raw(),
        )
    })
    .unwrap();
    stream.sync().unwrap();

    let o32 = download_f32(stream, &out32, ROWS * V_DIM);
    let o16 = download_f32(stream, &out16, ROWS * V_DIM);
    let r32 = download_f32(stream, &st32, STATE_ELEMS);
    let r16 = download_f16_as_f32(stream, &st16, STATE_ELEMS);
    assert!(all_finite(&o16) && all_finite(&r16), "wy16 fp16 non-finite");
    let cos_o = cosine(&o32, &o16);
    let cos_s = cosine(&r32, &r16);
    let max_o = max_abs_diff(&o32, &o16);
    let max_s = max_abs_diff(&r32, &r16);
    println!(
        "[gdn_fp16 wy16 rows=256] out_cos={cos_o:.9} state_cos={cos_s:.9} out_max_abs_err={max_o:.6e} state_max_abs_err={max_s:.6e}"
    );
    assert!(cos_o > 0.9999, "wy16 output cosine {cos_o} <= 0.9999");
    assert!(cos_s > 0.9999, "wy16 state cosine {cos_s} <= 0.9999");
}

fn test_1024_step_drift(stream: &CudaStream) {
    const STEPS: usize = 1024;
    let mut rng = Rng::new(0x1024_d1f7_2026_0003);
    let qkv_v = make_qkv(STEPS, &mut rng);
    let (ssm_a_v, dt_v, alpha_v, beta_v) = make_params(STEPS, &mut rng);
    let s0 = round_via_f16(&lane_state(&make_state_base(&mut rng), 0));

    let qkv = upload_f32(stream, &qkv_v);
    let ssm_a = upload_f32(stream, &ssm_a_v);
    let dt_bias = upload_f32(stream, &dt_v);
    let alpha = upload_f32(stream, &alpha_v);
    let beta = upload_f32(stream, &beta_v);
    let mut st32 = upload_f32(stream, &s0);
    let mut st16 = upload_bytes(stream, &f32_to_f16_bytes(&s0));
    let mut out = DeviceBuf::alloc(V_DIM * 4).unwrap();

    for step in 0..STEPS {
        let qkv_p = unsafe { (qkv.as_ptr() as *const f32).add(step * CONV_DIM) };
        let alpha_p = unsafe { (alpha.as_ptr() as *const f32).add(step * NUM_V_HEADS) };
        let beta_p = unsafe { (beta.as_ptr() as *const f32).add(step * NUM_V_HEADS) };
        check(unsafe {
            ffi::barbatos_qwen4_gdn_recurrence_f32(
                qkv_p,
                alpha_p,
                beta_p,
                ssm_a.as_ptr() as *const f32,
                dt_bias.as_ptr() as *const f32,
                st32.as_mut_ptr() as *mut f32,
                out.as_mut_ptr() as *mut f32,
                1,
                NUM_K_HEADS as i32,
                NUM_V_HEADS as i32,
                HEAD_DIM as i32,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_gdn_recurrence_1row_fp16state_f32(
                qkv_p,
                alpha_p,
                beta_p,
                ssm_a.as_ptr() as *const f32,
                dt_bias.as_ptr() as *const f32,
                st16.as_mut_ptr() as *mut f32,
                out.as_mut_ptr() as *mut f32,
                1,
                NUM_K_HEADS as i32,
                NUM_V_HEADS as i32,
                HEAD_DIM as i32,
                stream.raw(),
            )
        })
        .unwrap();
    }
    stream.sync().unwrap();

    let r32 = download_f32(stream, &st32, STATE_ELEMS);
    let r16 = download_f16_as_f32(stream, &st16, STATE_ELEMS);
    let nonfinite = r16.iter().filter(|x| !x.is_finite()).count()
        + r32.iter().filter(|x| !x.is_finite()).count();
    let cos = cosine(&r32, &r16);
    let max_err = max_abs_diff(&r32, &r16);
    let max_state16 = max_abs(&r16);
    let max_state32 = max_abs(&r32);
    println!(
        "[gdn_fp16 drift steps=1024] max_abs_err={max_err:.6e} cosine={cos:.9} max_state_abs_fp16={max_state16:.6} max_state_abs_fp32={max_state32:.6} nonfinite={nonfinite}"
    );
    assert_eq!(nonfinite, 0, "1024-step drift produced NaN/Inf");
    assert!(cos > 0.999, "1024-step drift cosine {cos} <= 0.999");
    assert!(max_state16 < 65504.0, "1024-step state overflowed FP16 range");
}

fn bench_one_b(stream: &CudaStream, b: usize, iters: usize) -> (f64, f64) {
    let mut rng = Rng::new(0xbe0c_0000 + b as u64);
    let qkv_v = make_qkv(b, &mut rng);
    let (ssm_a_v, dt_v, alpha_v, beta_v) = make_params(b, &mut rng);
    let qkv = upload_f32(stream, &qkv_v);
    let ssm_a = upload_f32(stream, &ssm_a_v);
    let dt_bias = upload_f32(stream, &dt_v);
    let alpha = upload_f32(stream, &alpha_v);
    let beta = upload_f32(stream, &beta_v);

    let base_state: Vec<f32> = (0..STATE_ELEMS)
        .map(|i| ((i as f32) * 0.0013).sin() * 0.1)
        .collect();
    let state32_bytes = f32_as_bytes(&base_state);
    let state16_owned = f32_to_f16_bytes(&base_state);

    let mut st32_lanes = Vec::with_capacity(b);
    let mut st16_lanes = Vec::with_capacity(b);
    for _ in 0..b {
        let mut s32 = DeviceBuf::alloc(STATE_BYTES_F32).unwrap();
        s32.copy_from_host_async(state32_bytes, stream).unwrap();
        let mut s16 = DeviceBuf::alloc(STATE_BYTES_F16).unwrap();
        s16.copy_from_host_async(&state16_owned[..], stream).unwrap();
        st32_lanes.push(s32);
        st16_lanes.push(s16);
    }
    stream.sync().unwrap();
    let ptrs32 = make_ptr_table(&st32_lanes, stream);
    let ptrs16 = make_ptr_table(&st16_lanes, stream);
    let mut out32 = DeviceBuf::alloc(b * V_DIM * 4).unwrap();
    let mut out16 = DeviceBuf::alloc(b * V_DIM * 4).unwrap();

    // Warmup (compiles/caches pointer tables and TLB entries).
    for _ in 0..2 {
        for _ in 0..LAYERS {
            launch_batch(stream, false, &qkv, &alpha, &beta, &ssm_a, &dt_bias, &ptrs32, &mut out32, b);
            launch_batch(stream, true, &qkv, &alpha, &beta, &ssm_a, &dt_bias, &ptrs16, &mut out16, b);
        }
    }
    stream.sync().unwrap();

    let t0 = Instant::now();
    for _ in 0..iters {
        for _ in 0..LAYERS {
            launch_batch(stream, false, &qkv, &alpha, &beta, &ssm_a, &dt_bias, &ptrs32, &mut out32, b);
        }
    }
    stream.sync().unwrap();
    let ms_fp32 = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

    let t1 = Instant::now();
    for _ in 0..iters {
        for _ in 0..LAYERS {
            launch_batch(stream, true, &qkv, &alpha, &beta, &ssm_a, &dt_bias, &ptrs16, &mut out16, b);
        }
    }
    stream.sync().unwrap();
    let ms_fp16 = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;

    // State traffic per 30-layer step: read + write full state for every lane/layer.
    let state_bytes_per_layer_lane_f32 = STATE_ELEMS * 4 * 2;
    let state_bytes_per_layer_lane_f16 = STATE_ELEMS * 2 * 2;
    let gb_f32 = (LAYERS * b * state_bytes_per_layer_lane_f32) as f64 / 1e9;
    let gb_f16 = (LAYERS * b * state_bytes_per_layer_lane_f16) as f64 / 1e9;
    let speedup = if ms_fp32 > 0.0 {
        (ms_fp32 - ms_fp16) / ms_fp32 * 100.0
    } else {
        0.0
    };
    let bw_fp32 = if ms_fp32 > 0.0 {
        gb_f32 / (ms_fp32 / 1000.0)
    } else {
        0.0
    };
    let bw_fp16 = if ms_fp16 > 0.0 {
        gb_f16 / (ms_fp16 / 1000.0)
    } else {
        0.0
    };
    println!(
        "[gdn_fp16 bench] B={b} layers=30 fp32={ms_fp32:.3} ms ({bw_fp32:.1} GB/s) fp16={ms_fp16:.3} ms ({bw_fp16:.1} GB/s) speedup={speedup:.1}% state_bytes/step fp32={gb_f32:.3} GB fp16={gb_f16:.3} GB"
    );
    assert!(ms_fp32 > 0.0 && ms_fp16 > 0.0);
    (ms_fp32, ms_fp16)
}

fn bench_bandwidth(stream: &CudaStream) {
    let iters = 10usize;
    let _ = bench_one_b(stream, 24, iters);
    let _ = bench_one_b(stream, 32, iters);
}

#[test]
#[ignore]
fn wide_verify_gdn_fp16_parity_and_bench() {
    if device_count().unwrap_or(0) <= 0 {
        eprintln!("no CUDA device available; skipping");
        return;
    }
    let _info = init_device(0).expect("CUDA device 0");
    let stream = CudaStream::new().unwrap();
    test_single_and_batch_parity(&stream);
    test_batch_snap_commit_rollback(&stream);
    test_wy16_prefill_parity(&stream);
    test_1024_step_drift(&stream);
    bench_bandwidth(&stream);
}
