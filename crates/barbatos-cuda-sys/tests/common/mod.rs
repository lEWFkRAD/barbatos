//! Shared harness for the `barbatos-cuda-sys` domain parity suites: deterministic
//! codecs, an LCG RNG, device buffer helpers, CPU<->GPU checks, timing helpers,
//! and [`gpu_stream_or_skip!`]. Dead code is allowed since each test binary
//! uses only a subset.
#![allow(dead_code)]
use barbatos_cuda_sys::{CudaEvent, CudaStream, DeviceBuf, StreamCaptureGuard};
// --- byte reinterpretation ------------------------------------------------
pub fn f32_as_bytes(s: &[f32]) -> &[u8] { unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) } }
pub fn i32_as_bytes(s: &[i32]) -> &[u8] { unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) } }
pub fn u16_as_bytes(s: &[u16]) -> &[u8] { unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 2) } }
pub fn u32_as_bytes(s: &[u32]) -> &[u8] { unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) } }
pub fn u64_as_bytes(s: &[u64]) -> &[u8] { unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 8) } }
pub fn bytes_as_f32(s: &[u8]) -> Vec<f32> { s.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() }
pub fn bytes_as_i32(s: &[u8]) -> Vec<i32> { s.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() }
pub fn bytes_as_u16(s: &[u8]) -> Vec<u16> { s.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect() }
pub fn bytes_as_u64(s: &[u8]) -> Vec<u64> {
    s.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect()
}
// --- deterministic codecs -------------------------------------------------
/// IEEE-754 binary16 round-to-nearest-even conversion.
pub fn f32_to_f16_bits(x: f32) -> u16 {
    let (sign, exp, frac) = ((((x.to_bits() >> 16) & 0x8000) as u16),
        (((x.to_bits() >> 23) & 0xff) as i32), x.to_bits() & 0x007f_ffff);
    if exp == 0xff { return sign | if frac != 0 { 0x7e00 } else { 0x7c00 }; }
    let half_exp = exp - 127 + 15;
    if half_exp >= 0x1f { return sign | 0x7c00; }
    if half_exp <= 0 {
        if half_exp < -10 { return sign; }
        let (mant, shift) = (frac | 0x0080_0000, (14 - half_exp) as u32);
        let mut h = mant >> shift;
        let (rem, halfway) = (mant & ((1u32 << shift) - 1), 1u32 << (shift - 1));
        if rem > halfway || (rem == halfway && (h & 1) != 0) { h += 1; }
        return sign | (h as u16);
    }
    let (mut h_exp, mut h_frac, rem) = (half_exp as u32, frac >> 13, frac & 0x1fff);
    if rem > 0x1000 || (rem == 0x1000 && (h_frac & 1) != 0) {
        h_frac += 1;
        if h_frac == 0x400 {
            h_frac = 0;
            h_exp += 1;
            if h_exp >= 0x1f { return sign | 0x7c00; }
        }
    }
    sign | ((h_exp as u16) << 10) | (h_frac as u16)
}
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let (sign, exp, frac) = ((((h & 0x8000) as u32) << 16), ((h >> 10) & 0x1f) as i32, (h & 0x03ff) as u32);
    if exp == 0 {
        if frac == 0 { return f32::from_bits(sign); }
        let (mut f, mut e) = (frac, -14i32);
        while (f & 0x400) == 0 { f <<= 1; e -= 1; }
        return f32::from_bits(sign | (((e + 127) as u32) << 23) | ((f & 0x03ff) << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | if frac != 0 { 0x0040_0000 } else { 0 });
    }
    f32::from_bits(sign | (((exp - 15 + 127) as u32) << 23) | (frac << 13))
}
pub fn f32_to_f16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|&x| f32_to_f16_bits(x).to_le_bytes()).collect()
}
pub fn f16_bytes_to_f32(b: &[u8]) -> Vec<f32> {
    bytes_as_u16(b).into_iter().map(f16_bits_to_f32).collect()
}
pub fn f32_to_bf16_bits(f: f32) -> u16 {
    let b = f.to_bits();
    (b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16) as u16
}
pub fn bf16_bits_to_f32(b: u16) -> f32 { f32::from_bits((b as u32) << 16) }
/// Decode an unsigned OCP FP8 E4M3FN byte (bias 7, sign bit ignored).
pub fn ue4m3_byte_to_f32(b: u8) -> f32 {
    let (exp, mant) = ((b >> 3) & 0x0f, b & 0x07);
    if exp == 0 { (mant as f32) / 8.0 * 2f32.powi(-6) }
    else if exp == 15 && mant == 7 { f32::NAN }
    else { 2f32.powi(exp as i32 - 7) * (1.0 + mant as f32 / 8.0) }
}
/// Round a magnitude to the nearest UE4M3 byte (`0..=0x7e`).
pub fn ue4m3_round(v: f32) -> u8 {
    if v.is_nan() { return 0x7f; }
    let (a, mut best, mut best_d) = (v.abs(), 0u8, f32::MAX);
    for cand in 0..=0x7eu8 {
        let d = (ue4m3_byte_to_f32(cand) - a).abs();
        if d < best_d { best_d = d; best = cand; }
    }
    best
}
const E2M1_MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
/// Round a value to the nearest OCP FP4 E2M1 nibble (bit 3 = sign).
pub fn e2m1_round(v: f32) -> u8 {
    let (sign, a, mut best, mut best_d) = (if v < 0.0 { 8u8 } else { 0u8 }, v.abs(), 0u8, f32::MAX);
    for (i, &m) in E2M1_MAG.iter().enumerate() {
        let d = (a - m).abs();
        if d < best_d { best_d = d; best = i as u8; }
    }
    sign | best
}
pub fn e2m1_nibble_to_f32(nib: u8) -> f32 {
    let v = E2M1_MAG[(nib & 0x07) as usize];
    if nib & 0x08 != 0 { -v } else { v }
}
/// Encode 64 FP32 values into one 36-byte NVFP4 block: 4 UE4M3 sub-block
/// scales (one per 16 values) then 32 packed E2M1 nibble bytes.
pub fn encode_nvfp4_block(vals: &[f32]) -> [u8; 36] {
    assert_eq!(vals.len(), 64, "NVFP4 block holds 64 values");
    let mut out = [0u8; 36];
    for s in 0..4 {
        let sub = &vals[s * 16..(s + 1) * 16];
        let max_abs = sub.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let scale_byte = ue4m3_round(max_abs / 6.0);
        let scale = ue4m3_byte_to_f32(scale_byte);
        out[s] = scale_byte;
        for k in 0..8 {
            let (lo, hi) = if scale == 0.0 { (0u8, 0u8) }
                else { (e2m1_round(sub[2 * k] / scale), e2m1_round(sub[2 * k + 1] / scale)) };
            out[4 + s * 8 + k] = (lo & 0x0f) | ((hi & 0x0f) << 4);
        }
    }
    out
}
// --- deterministic RNG ----------------------------------------------------
/// xorshift32-backed deterministic RNG (GDN FP16 state stress tests).
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self { Self(seed | 1) }
    pub fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        self.0 = x;
        (x >> 32) as u32
    }
    pub fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next_u32() as f64) / (u32::MAX as f64);
        lo + (hi - lo) * (u as f32)
    }
    pub fn normalish(&mut self) -> f32 {
        (self.uniform(-1.0, 1.0) + self.uniform(-1.0, 1.0)
            + self.uniform(-1.0, 1.0) + self.uniform(-1.0, 1.0)) * 0.5
    }
}
/// LCG step shared by the parity suites.
pub fn lcg_next(state: &mut u64) -> u32 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (*state >> 32) as u32
}
/// Uniform sample in `[-scale, scale]`.
pub fn lcg_f32(state: &mut u64, scale: f32) -> f32 {
    (((lcg_next(state) as f64) / (u32::MAX as f64)) as f32 * 2.0 - 1.0) * scale
}
/// Uniform sample in `[-1, 1]`.
pub fn lcg_signed(state: &mut u64) -> f32 { lcg_f32(state, 1.0) }
// --- device buffer helpers ------------------------------------------------
pub fn upload_bytes(bytes: &[u8], stream: &CudaStream) -> DeviceBuf {
    let mut d = DeviceBuf::alloc(bytes.len()).unwrap();
    d.copy_from_host_async(bytes, stream).unwrap();
    stream.sync().unwrap();
    d
}
pub fn upload_f32(v: &[f32], stream: &CudaStream) -> DeviceBuf {
    upload_bytes(f32_as_bytes(v), stream)
}
pub fn read_bytes(buf: &DeviceBuf, n: usize, stream: &CudaStream) -> Vec<u8> {
    let mut b = vec![0u8; n];
    buf.copy_to_host_async(&mut b, stream).unwrap();
    stream.sync().unwrap();
    b
}
pub fn read_f32(buf: &DeviceBuf, n: usize, stream: &CudaStream) -> Vec<f32> {
    bytes_as_f32(&read_bytes(buf, n * 4, stream))
}
pub fn read_i32(buf: &DeviceBuf, n: usize, stream: &CudaStream) -> Vec<i32> {
    bytes_as_i32(&read_bytes(buf, n * 4, stream))
}
/// Deterministic Q8_0 SoA matrix `[out_dim, in_dim]` (quants then fp16 scales).
pub fn build_q8_soa(out_dim: usize, in_dim: usize, seed: u64) -> Vec<u8> {
    let nb = in_dim / 32;
    let mut st = seed;
    let mut buf = vec![0u8; out_dim * (in_dim + nb * 2)];
    for b in buf[..out_dim * in_dim].iter_mut() {
        *b = (((lcg_next(&mut st) >> 24) as i8) / 3) as u8;
    }
    let scales: [u16; 4] = [0x2400, 0x2600, 0x2800, 0x2A00];
    let d_off = out_dim * in_dim;
    for i in 0..(out_dim * nb) {
        let sc = scales[i & 3].to_le_bytes();
        buf[d_off + i * 2..d_off + i * 2 + 2].copy_from_slice(&sc);
    }
    buf
}
/// Deterministic little-endian BF16 matrix `[out_dim, in_dim]`.
pub fn build_bf16(out_dim: usize, in_dim: usize, seed: u64) -> Vec<u8> {
    let mut st = seed;
    let mut bytes = Vec::with_capacity(out_dim * in_dim * 2);
    for _ in 0..(out_dim * in_dim) {
        let b = f32_to_bf16_bits(lcg_signed(&mut st) * 0.4);
        bytes.extend_from_slice(&b.to_le_bytes());
    }
    bytes
}
/// Build `n_unique` NVFP4 expert blobs plus a device pointer table mapping
/// `n_exp` experts round-robin onto the distinct blobs.
pub fn make_nvfp4_experts(
    n_embd: usize, n_ff: usize, n_unique: usize, n_exp: usize,
    st: &mut u64, stream: &CudaStream,
) -> (Vec<DeviceBuf>, DeviceBuf) {
    let gu_row = (n_embd / 64) * 36;
    let d_row = (n_ff / 64) * 36;
    let tail_off = 2 * n_ff * gu_row + n_embd * d_row;
    let blob_bytes = (tail_off + 16 + 255) & !255;
    let mut bufs = Vec::with_capacity(n_unique);
    for _ in 0..n_unique {
        let mut h = vec![0u8; blob_bytes];
        for b in 0..(tail_off / 36) {
            let off = b * 36;
            for s in 0..4 { h[off + s] = (0x30 + (lcg_next(st) & 7)) as u8; }
            for q in 0..32 { h[off + 4 + q] = (lcg_next(st) & 0xFF) as u8; }
        }
        for (i, t) in [0.15f32, 0.15, 0.15, 0.0].iter().enumerate() {
            h[tail_off + i * 4..tail_off + (i + 1) * 4].copy_from_slice(&t.to_le_bytes());
        }
        bufs.push(upload_bytes(&h, stream));
    }
    let ptrs_h: Vec<u64> = (0..n_exp).map(|e| bufs[e % n_unique].as_ptr() as u64).collect();
    let mut ptrs_d = DeviceBuf::alloc(n_exp * 8).unwrap();
    ptrs_d.copy_from_host_async(u64_as_bytes(&ptrs_h), stream).unwrap();
    stream.sync().unwrap();
    (bufs, ptrs_d)
}
// --- verification helpers -------------------------------------------------
pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).map(|(&x, &y)| (x - y).abs()).fold(0.0f32, f32::max)
}
pub fn max_rel_err(refv: &[f32], test: &[f32]) -> f64 {
    assert_eq!(refv.len(), test.len());
    let mut m = 0.0f64;
    for (&a, &b) in refv.iter().zip(test.iter()) {
        if a != 0.0 && a.is_finite() && b.is_finite() {
            m = m.max(((a as f64) - (b as f64)).abs() / (a.abs() as f64));
        }
    }
    m
}
pub fn all_finite(v: &[f32]) -> bool { v.iter().all(|x| x.is_finite()) }
pub fn check_vs_ref(label: &str, got: &[f32], reference: &[f32], rel_tol: f32) {
    assert_eq!(got.len(), reference.len(), "{label}: length");
    let (mut ref_max, mut max_err) = (0.0f32, 0.0f32);
    for (i, (&g, &e)) in got.iter().zip(reference).enumerate() {
        assert!(g.is_finite() && e.is_finite(), "{label}: non-finite at {i}: got={g} ref={e}");
        ref_max = ref_max.max(e.abs());
        max_err = max_err.max((g - e).abs());
    }
    assert!(ref_max > 1e-3, "{label}: reference is trivially small max_abs={ref_max}");
    let tol = rel_tol * ref_max.max(1.0);
    assert!(max_err < tol, "{label}: max_err={max_err} tol={tol} ref_max={ref_max}");
}
pub fn check_bits(label: &str, got: &[f32], expected: &[f32]) {
    assert_eq!(got.len(), expected.len(), "{label}: length");
    for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
        assert_eq!(g.to_bits(), e.to_bits(), "{label}: bit mismatch at {i}: got={g} exp={e}");
    }
}
pub fn check_q8_vs_ref(label: &str, got: &[u8], exp: &[u8], blocks: usize) {
    for b in 0..blocks {
        let o = b * 48;
        let gs = f32::from_le_bytes([got[o + 32], got[o + 33], got[o + 34], got[o + 35]]);
        let es = f32::from_le_bytes([exp[o + 32], exp[o + 33], exp[o + 34], exp[o + 35]]);
        assert!(gs.is_finite() && es.is_finite(), "{label}: non-finite scale");
        assert!((gs - es).abs() <= 1e-6 * es.abs().max(1.0), "{label}: scale diff");
        for j in 0..32 {
            let (gq, eq) = (got[o + j] as i8, exp[o + j] as i8);
            assert!((gq as i32 - eq as i32).abs() <= 1, "{label}: q diff block {b} lane {j}");
        }
    }
}
pub const POISON: u8 = 0xff;
pub fn poison_one(buf: &mut DeviceBuf, stream: &CudaStream) {
    let p = vec![POISON; buf.bytes()];
    buf.copy_from_host_async(&p, stream).unwrap();
    stream.sync().unwrap();
}
pub fn poison_slice(bufs: &mut [DeviceBuf], stream: &CudaStream) {
    let max = bufs.iter().map(|b| b.bytes()).max().unwrap_or(0);
    let p = vec![POISON; max];
    for b in bufs.iter_mut() {
        let n = b.bytes();
        b.copy_from_host_async(&p[..n], stream).unwrap();
    }
    stream.sync().unwrap();
}
/// Verify bytes at `[used_bytes..]` still hold the poison canary value.
pub fn check_tail(label: &str, buf: &DeviceBuf, used_bytes: usize, stream: &CudaStream) {
    let all = read_bytes(buf, buf.bytes(), stream);
    if let Some(pos) = all[used_bytes..].iter().position(|&b| b != POISON) {
        let at = used_bytes + pos;
        panic!("{label}: trailing byte corrupted at offset {at} (0x{:02x})", all[at]);
    }
}
// --- math helpers ---------------------------------------------------------
pub fn silu_f32(x: f32) -> f32 { x / (1.0 + (-x).exp()) }
pub fn sigmoid_f32(x: f32) -> f32 { 1.0 / (1.0 + (-x).exp()) }
pub fn softplus_f32(x: f32) -> f32 { if x > 20.0 { x } else { (1.0 + x.exp()).ln() } }
// --- timing helpers -------------------------------------------------------
pub fn time_ms<F: FnMut()>(stream: &CudaStream, warmup: usize, reps: usize, mut f: F) -> f32 {
    for _ in 0..warmup { f(); }
    stream.sync().unwrap();
    let (start, end) = (CudaEvent::new().unwrap(), CudaEvent::new().unwrap());
    let mut best = f32::MAX;
    for _ in 0..reps {
        start.record(stream).unwrap();
        f();
        end.record(stream).unwrap();
        stream.sync().unwrap();
        best = best.min(start.elapsed_ms(&end).unwrap());
    }
    best
}
/// Capture `n_unroll` launches into one CUDA Graph and return the minimum
/// per-launch time in microseconds across `n_trials` replays.
pub fn bench_graph_us<F: FnMut(&CudaStream)>(
    stream: &CudaStream, n_unroll: usize, n_trials: usize, mut launch: F,
) -> f64 {
    let guard = StreamCaptureGuard::begin(stream).unwrap();
    for _ in 0..n_unroll { launch(stream); }
    let graph = guard.finish().unwrap();
    for _ in 0..3 { graph.launch(stream).unwrap(); }
    stream.sync().unwrap();
    let mut best_us = f64::INFINITY;
    for trial in 0..n_trials {
        if trial > 0 { std::thread::sleep(std::time::Duration::from_millis(2)); }
        let t0 = std::time::Instant::now();
        graph.launch(stream).unwrap();
        stream.sync().unwrap();
        best_us = best_us.min(t0.elapsed().as_secs_f64() * 1e6 / n_unroll as f64);
    }
    best_us
}
// --- GPU stream bootstrap macro -------------------------------------------
/// Returns early from a test when no CUDA device is present; otherwise
/// initializes device 0 and yields a fresh `CudaStream`.
#[allow(unused_macros)]
macro_rules! gpu_stream_or_skip {
    () => {{
        if barbatos_cuda_sys::device_count().unwrap_or(0) <= 0 { return; }
        barbatos_cuda_sys::init_device(0).unwrap();
        barbatos_cuda_sys::CudaStream::new().unwrap()
    }};
}
#[allow(unused_imports)]
pub(crate) use gpu_stream_or_skip;
