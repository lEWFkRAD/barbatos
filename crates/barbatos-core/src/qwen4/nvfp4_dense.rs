//! On-load Q8_0 -> NVFP4 and F32 -> NVFP4 conversion for Qwen4 dense layers.
//!
//! Weight layout is byte-for-byte identical to Barbatos's proven Blackwell NVFP4
//! dense format (`dsv41_nvfp4_dense.cu` / `nvfp4_dense.rs` / `moe_mxf4.cu`):
//!
//! * `[rows][cols/64][36]` row-major blocks (64 values / 36 bytes),
//! * bytes `0..3`: four positive UE4M3 subblock scales (one per 16 values),
//! * bytes `4..35`: 32 code bytes; byte `4 + 8*s + j` has low nibble
//!   `value[16*s + j]` and high nibble `value[16*s + j + 8]`,
//! * E2M1 nibble magnitudes `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`, bit 3 is the sign,
//! * `value = E2M1(nibble) * UE4M3(scale) * global_scale` (one f32 per matrix).
//!
//! Compared with the Q8_0 SoA dense layout (`34 B` per 32 values) this cuts
//! weight bytes by `(36/64) / (34/32) = 9/17 ≈ 0.529` and halves activation
//! reads per token.
//!
//! Dependency-free (std only). Ready to drop into
//! `crates/barbatos-core/src/qwen4/nvfp4_dense.rs`.
//!
//! Supported on-load sources:
//! * `q8_0_aos_to_nvfp4_blocks`  - raw GGML Q8_0 `[rows][cols/32][34]` blocks
//! * `q8_0_soa_to_nvfp4_blocks`  - Qwen4 Q8_0 SoA `[qs_all | ds_all]` upload buffer
//! * `f32_to_nvfp4_blocks`       - row-major f32 `[rows, cols]`
//!
//! All three stream row chunks across available CPU cores and never materialise
//! the full dequantized f32 matrix, so a 248320x2048 LM head converts without a
//! 2 GB host allocation.

use std::fmt;

pub const NVFP4_BLOCK_ELEMS: usize = 64;
pub const NVFP4_BLOCK_BYTES: usize = 36;
pub const Q8_0_BLOCK_ELEMS: usize = 32;
pub const Q8_0_BLOCK_BYTES: usize = 34;

/// Error returned by NVFP4 conversion/decoding helpers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Nvfp4Error(pub String);

impl fmt::Display for Nvfp4Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Nvfp4Error {}

/// Convenience result alias for this module.
pub type Result<T> = std::result::Result<T, Nvfp4Error>;

fn err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Nvfp4Error(msg.into()))
}

/// UE4M3 positive scale table for codes 0..126 (code 0x7F is NaN).
const UE4M3: [f32; 127] = build_ue4m3();

const fn build_ue4m3() -> [f32; 127] {
    let mut t = [0.0f32; 127];
    let mut b = 0usize;
    while b < 127 {
        let e = (b >> 3) & 15;
        let m = b & 7;
        t[b] = if e == 0 {
            // Subnormal: m * 2^-9
            (m as f32) * (1.0f32 / 512.0f32)
        } else {
            // (1 + m/8) * 2^(e-7); bits: sign 0, exp = e + 120, mant = m << 20
            f32::from_bits(((e as u32 + 120u32) << 23) | ((m as u32) << 20))
        };
        b += 1;
    }
    t
}

/// Decode a positive E4M3 (UE4M3) scale code.
#[inline]
#[allow(dead_code)]
pub fn ue4m3_to_f32(code: u8) -> f32 {
    let c = (code & 0x7f) as usize;
    if c >= UE4M3.len() {
        f32::NAN
    } else {
        UE4M3[c]
    }
}

/// E2M1 magnitudes by magnitude code 0..7.
const E2M1_MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Decode an E2M1 nibble (bit 3 is the sign, bits 0..2 are the magnitude code).
#[inline]
#[allow(dead_code)]
pub fn e2m1_to_f32(nib: u8) -> f32 {
    let v = E2M1_MAG[(nib & 7) as usize];
    if nib & 8 != 0 {
        -v
    } else {
        v
    }
}

/// Round a positive scale to the nearest positive UE4M3 code (ties to even code).
#[inline]
pub fn ue4m3_round(x: f32) -> u8 {
    let x = if x > 448.0 { 448.0 } else { x };
    if !(x > 0.0) {
        return 0;
    }
    // lower_bound: first index i with UE4M3[i] >= x.
    let mut lo = 0usize;
    let mut hi = 127usize;
    while lo < hi {
        let mid = (lo + hi) / 2;
        if UE4M3[mid] < x {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let i = lo.clamp(1, 126);
    let d_lo = x - UE4M3[i - 1];
    let d_hi = UE4M3[i] - x;
    let up = d_lo > d_hi || (d_lo == d_hi && i % 2 == 0);
    if up {
        i as u8
    } else {
        (i - 1) as u8
    }
}

/// Round an f32 to the nearest E2M1 nibble (matches the reference Blackwell packer).
#[inline]
pub fn e2m1_round(x: f32) -> u8 {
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

/// Global scale for a matrix with `amax = max |x|`: `amax / (6 * 448)`.
#[inline]
pub fn fp4q_global(amax: f32) -> f32 {
    if amax > 0.0 {
        amax / (6.0 * 448.0)
    } else {
        1.0
    }
}

/// Candidate subblock-scale offsets searched for minimum squared error.
const CANDIDATE_OFFSETS: [i32; 25] = [
    0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6, -7, 7, -8, 8, 9, 10, 11, 12, 13, 14, 15, 16,
];

/// Encode one 64-value NVFP4 block into 36 bytes.
#[inline]
fn encode_block(vals: &[f32], gs: f32, out: &mut [u8]) {
    let six_gs = 6.0f32 * gs;
    for s in 0..4usize {
        let v = &vals[16 * s..16 * s + 16];
        let mut abmax = 0.0f32;
        for &x in v {
            let a = x.abs();
            if a > abmax {
                abmax = a;
            }
        }
        let c0 = ue4m3_round(abmax / six_gs) as i32;
        let mut best_err = f32::INFINITY;
        let mut best_code = c0 as u8;
        for &d in CANDIDATE_OFFSETS.iter() {
            let c = (c0 + d).clamp(0, 126) as u8;
            let sd = UE4M3[c as usize] * gs;
            let inv = if sd > 0.0 { 1.0f32 / sd } else { 0.0f32 };
            let mut err = 0.0f32;
            for &x in v {
                let q = e2m1_round(x * inv);
                let rec = E2M1_MAG[(q & 7) as usize] * sd;
                if q & 8 != 0 {
                    let e = -rec - x;
                    err += e * e;
                } else {
                    let e = rec - x;
                    err += e * e;
                }
                if err >= best_err {
                    break;
                }
            }
            if err < best_err {
                best_err = err;
                best_code = c;
            }
        }
        out[s] = best_code;
        let sd = UE4M3[best_code as usize] * gs;
        let inv = if sd > 0.0 { 1.0f32 / sd } else { 0.0f32 };
        let mut q = [0u8; 16];
        for (dst, &x) in q.iter_mut().zip(v.iter()) {
            *dst = e2m1_round(x * inv);
        }
        for j in 0..8usize {
            out[4 + 8 * s + j] = (q[j] & 0x0f) | ((q[j + 8] & 0x0f) << 4);
        }
    }
}

fn encode_rows(inp: &[f32], outp: &mut [u8], rows: usize, cols: usize, gs: f32) {
    let nb = cols / NVFP4_BLOCK_ELEMS;
    let row_bytes = nb * NVFP4_BLOCK_BYTES;
    for r in 0..rows {
        let src = &inp[r * cols..(r + 1) * cols];
        let dst = &mut outp[r * row_bytes..(r + 1) * row_bytes];
        for b in 0..nb {
            let v = &src[b * 64..b * 64 + 64];
            encode_block(v, gs, &mut dst[b * 36..b * 36 + 36]);
        }
    }
}

fn worker_count(rows: usize) -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 24)
        .min(rows.max(1))
}

/// Decode IEEE binary16 bits to f32 (exact, subnormals/Inf/NaN included).
#[inline]
pub fn fp16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = (h >> 10) & 0x1f;
    let mant = h & 0x03ff;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal: mant * 2^-24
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

/// Encode f32 to IEEE binary16 bits (round-to-nearest, matches Q8_0 `d` storage).
#[inline]
#[allow(dead_code)]
pub fn f32_to_f16_bits(v: f32) -> u16 {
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

/// Byte footprint of a `[rows, cols]` matrix in Q8_0 (AoS or SoA: same size).
pub fn q8_0_bytes(rows: usize, cols: usize) -> Result<u64> {
    if cols == 0 || cols % Q8_0_BLOCK_ELEMS != 0 {
        return err(format!(
            "Q8_0 cols={cols} must be a positive multiple of {Q8_0_BLOCK_ELEMS}"
        ));
    }
    let blocks = (rows as u64)
        .checked_mul((cols / Q8_0_BLOCK_ELEMS) as u64)
        .ok_or_else(|| Nvfp4Error("Q8_0 byte size overflow".into()))?;
    Ok(blocks * Q8_0_BLOCK_BYTES as u64)
}

/// Byte footprint of a `[rows, cols]` matrix in NVFP4 (`36 B / 64 values`).
#[allow(dead_code)]
pub fn nvfp4_bytes(rows: usize, cols: usize) -> Result<u64> {
    if cols == 0 || cols % NVFP4_BLOCK_ELEMS != 0 {
        return err(format!(
            "NVFP4 cols={cols} must be a positive multiple of {NVFP4_BLOCK_ELEMS}"
        ));
    }
    let blocks = (rows as u64)
        .checked_mul((cols / NVFP4_BLOCK_ELEMS) as u64)
        .ok_or_else(|| Nvfp4Error("NVFP4 byte size overflow".into()))?;
    Ok(blocks * NVFP4_BLOCK_BYTES as u64)
}

/// Exact compression ratio as the irreducible fraction `nvfp4/q8 = 9/17 ≈ 0.5294`.
#[allow(dead_code)]
pub fn nvfp4_over_q8_0_ratio() -> (u64, u64) {
    (9, 17)
}

/// Quantize a row-major `[rows, cols]` f32 matrix into the native Blackwell
/// NVFP4 block layout `[rows][cols/64][36]` plus its single global scale.
///
/// Byte-identical to Barbatos's reference packer. Rows are encoded in parallel
/// across available CPU cores (std threads).
pub fn f32_to_nvfp4_blocks(vals: &[f32], rows: usize, cols: usize) -> Result<(Vec<u8>, f32)> {
    if cols == 0 || cols % NVFP4_BLOCK_ELEMS != 0 {
        return err(format!(
            "NVFP4 cols={cols} must be a positive multiple of {NVFP4_BLOCK_ELEMS}"
        ));
    }
    let elems = rows
        .checked_mul(cols)
        .ok_or_else(|| Nvfp4Error(format!("NVFP4 element count overflow ({rows}x{cols})")))?;
    if vals.len() != elems {
        return err(format!(
            "NVFP4 input len {} != rows*cols {elems} ({rows}x{cols})",
            vals.len()
        ));
    }
    let nb = cols / NVFP4_BLOCK_ELEMS;
    let row_bytes = nb * NVFP4_BLOCK_BYTES;
    if rows == 0 {
        return Ok((Vec::new(), 1.0));
    }

    // Pass 1: matrix-wide amax + finiteness check (parallel across chunks).
    let nthreads = worker_count(rows);
    let row_chunk = rows.div_ceil(nthreads);
    let amax = if nthreads <= 1 {
        let mut amax = 0.0f32;
        for (idx, &v) in vals.iter().enumerate() {
            if !v.is_finite() {
                return err(format!("NVFP4 input contains NaN/Inf at element {idx}"));
            }
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        amax
    } else {
        let results: Vec<Result<f32>> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for (ci, chunk) in vals.chunks(row_chunk * cols).enumerate() {
                let base = ci * row_chunk * cols;
                handles.push(scope.spawn(move || -> Result<f32> {
                    let mut amax = 0.0f32;
                    for (i, &v) in chunk.iter().enumerate() {
                        if !v.is_finite() {
                            return err(format!(
                                "NVFP4 input contains NaN/Inf at element {}",
                                base + i
                            ));
                        }
                        let a = v.abs();
                        if a > amax {
                            amax = a;
                        }
                    }
                    Ok(amax)
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .unwrap_or_else(|_| err("NVFP4 encoder thread panicked"))
                })
                .collect()
        });
        let mut amax = 0.0f32;
        for r in results {
            let a = r?;
            if a > amax {
                amax = a;
            }
        }
        amax
    };
    let gs = fp4q_global(amax);

    // Pass 2: encode rows in parallel, each thread owning whole rows.
    let total_bytes = rows
        .checked_mul(row_bytes)
        .ok_or_else(|| Nvfp4Error(format!("NVFP4 packed size overflow ({rows}x{cols})")))?;
    let mut out = vec![0u8; total_bytes];
    if nthreads <= 1 {
        encode_rows(vals, &mut out, rows, cols, gs);
    } else {
        let in_chunk_elems = row_chunk * cols;
        let out_chunk_bytes = row_chunk * row_bytes;
        std::thread::scope(|scope| {
            for (inp, outp) in vals
                .chunks(in_chunk_elems)
                .zip(out.chunks_mut(out_chunk_bytes))
            {
                let rows_here = inp.len() / cols;
                scope.spawn(move || encode_rows(inp, outp, rows_here, cols, gs));
            }
        });
    }
    Ok((out, gs))
}

// ---------------------------------------------------------------------------
// Q8_0 sources (AoS `{fp16 d, 32 i8 q}` = 34 B / 32 values, or Qwen4 SoA)
// ---------------------------------------------------------------------------

/// A view over a Q8_0 matrix in either raw GGML AoS or Qwen4 SoA layout.
struct Q8View<'a> {
    buf: &'a [u8],
    soa: bool,
    rows: usize,
    cols: usize,
    n_blocks_row: usize,
    qs_off: usize,
    ds_off: usize,
}

impl<'a> Q8View<'a> {
    fn aos(raw: &'a [u8], rows: usize, cols: usize) -> Result<Self> {
        if cols == 0 || cols % Q8_0_BLOCK_ELEMS != 0 {
            return err(format!(
                "Q8_0 cols={cols} must be a positive multiple of {Q8_0_BLOCK_ELEMS}"
            ));
        }
        let n_blocks_row = cols / Q8_0_BLOCK_ELEMS;
        let need = rows
            .checked_mul(n_blocks_row)
            .and_then(|n| n.checked_mul(Q8_0_BLOCK_BYTES))
            .ok_or_else(|| Nvfp4Error(format!("Q8_0 AoS size overflow ({rows}x{cols})")))?;
        if raw.len() != need {
            return err(format!(
                "Q8_0 AoS len {} != expected {need} ({rows}x{cols})",
                raw.len()
            ));
        }
        Ok(Self {
            buf: raw,
            soa: false,
            rows,
            cols,
            n_blocks_row,
            qs_off: 0,
            ds_off: 0,
        })
    }

    fn soa(raw: &'a [u8], rows: usize, cols: usize) -> Result<Self> {
        if cols == 0 || cols % Q8_0_BLOCK_ELEMS != 0 {
            return err(format!(
                "Q8_0 cols={cols} must be a positive multiple of {Q8_0_BLOCK_ELEMS}"
            ));
        }
        let n_blocks_row = cols / Q8_0_BLOCK_ELEMS;
        let n_blocks = rows
            .checked_mul(n_blocks_row)
            .ok_or_else(|| Nvfp4Error(format!("Q8_0 SoA size overflow ({rows}x{cols})")))?;
        let qs_total = n_blocks
            .checked_mul(Q8_0_BLOCK_ELEMS)
            .ok_or_else(|| Nvfp4Error("Q8_0 SoA qs size overflow".into()))?;
        let need = qs_total + n_blocks * 2;
        if raw.len() != need {
            return err(format!(
                "Q8_0 SoA len {} != expected {need} ({rows}x{cols})",
                raw.len()
            ));
        }
        Ok(Self {
            buf: raw,
            soa: true,
            rows,
            cols,
            n_blocks_row,
            qs_off: 0,
            ds_off: qs_total,
        })
    }

    /// Decode one 32-value Q8_0 block into `out`.
    #[inline]
    fn decode_block(&self, r: usize, b: usize, out: &mut [f32; 32]) {
        let bi = r * self.n_blocks_row + b;
        let (d_bits, qs): (u16, &[u8]) = if self.soa {
            let ds = self.ds_off + bi * 2;
            let d = u16::from_le_bytes([self.buf[ds], self.buf[ds + 1]]);
            let q0 = bi * Q8_0_BLOCK_ELEMS;
            (d, &self.buf[self.qs_off + q0..self.qs_off + q0 + Q8_0_BLOCK_ELEMS])
        } else {
            let off = bi * Q8_0_BLOCK_BYTES;
            let d = u16::from_le_bytes([self.buf[off], self.buf[off + 1]]);
            (d, &self.buf[off + 2..off + 2 + Q8_0_BLOCK_ELEMS])
        };
        let d = fp16_to_f32(d_bits);
        for j in 0..32usize {
            out[j] = d * (qs[j] as i8) as f32;
        }
    }

    /// Decode one 64-value NVFP4 block (two Q8_0 blocks) into `out`.
    #[inline]
    fn decode_nvfp4_block(&self, r: usize, blk: usize, out: &mut [f32; 64]) {
        let b0 = blk * 2;
        let mut tmp = [0.0f32; 32];
        self.decode_block(r, b0, &mut tmp);
        out[..32].copy_from_slice(&tmp);
        self.decode_block(r, b0 + 1, &mut tmp);
        out[32..].copy_from_slice(&tmp);
    }

    /// Exact max |dequantized value| over the whole matrix (pass 1, no f32 materialisation).
    fn amax(&self) -> Result<f32> {
        if self.rows == 0 {
            return Ok(0.0);
        }
        let nthreads = worker_count(self.rows);
        let row_chunk = self.rows.div_ceil(nthreads);
        if nthreads <= 1 {
            let mut amax = 0.0f32;
            for r in 0..self.rows {
                for b in 0..self.n_blocks_row {
                    let a = self.block_amax(r, b);
                    if a > amax {
                        amax = a;
                    }
                }
            }
            return Ok(amax);
        }
        let results: Vec<f32> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            let mut r0 = 0usize;
            while r0 < self.rows {
                let r1 = (r0 + row_chunk).min(self.rows);
                let view = Q8View {
                    buf: self.buf,
                    soa: self.soa,
                    rows: self.rows,
                    cols: self.cols,
                    n_blocks_row: self.n_blocks_row,
                    qs_off: self.qs_off,
                    ds_off: self.ds_off,
                };
                handles.push(scope.spawn(move || -> f32 {
                    let mut amax = 0.0f32;
                    for r in r0..r1 {
                        for b in 0..view.n_blocks_row {
                            let a = view.block_amax(r, b);
                            if a > amax {
                                amax = a;
                            }
                        }
                    }
                    amax
                }));
                r0 = r1;
            }
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or(0.0))
                .collect()
        });
        Ok(results.into_iter().fold(0.0f32, f32::max))
    }

    #[inline]
    fn block_amax(&self, r: usize, b: usize) -> f32 {
        let bi = r * self.n_blocks_row + b;
        let (d_bits, qs): (u16, &[u8]) = if self.soa {
            let ds = self.ds_off + bi * 2;
            let d = u16::from_le_bytes([self.buf[ds], self.buf[ds + 1]]);
            let q0 = bi * Q8_0_BLOCK_ELEMS;
            (d, &self.buf[self.qs_off + q0..self.qs_off + q0 + Q8_0_BLOCK_ELEMS])
        } else {
            let off = bi * Q8_0_BLOCK_BYTES;
            let d = u16::from_le_bytes([self.buf[off], self.buf[off + 1]]);
            (d, &self.buf[off + 2..off + 2 + Q8_0_BLOCK_ELEMS])
        };
        let d = fp16_to_f32(d_bits).abs();
        let mut m = 0u8;
        for &q in qs {
            let a = (q as i8).unsigned_abs();
            if a > m {
                m = a;
            }
        }
        d * m as f32
    }

    fn encode_ranges(&self, out: &mut [u8], gs: f32, r0: usize, r1: usize) {
        let nb = self.cols / NVFP4_BLOCK_ELEMS;
        let row_bytes = nb * NVFP4_BLOCK_BYTES;
        let mut block_vals = [0.0f32; 64];
        for r in r0..r1 {
            // `out` is this range's chunk slice; index locally.
            let lr = r - r0;
            let dst_row = &mut out[lr * row_bytes..(lr + 1) * row_bytes];
            for blk in 0..nb {
                self.decode_nvfp4_block(r, blk, &mut block_vals);
                encode_block(&block_vals, gs, &mut dst_row[blk * 36..blk * 36 + 36]);
            }
        }
    }
}

fn q8_to_nvfp4(view: &Q8View<'_>) -> Result<(Vec<u8>, f32)> {
    if view.cols % NVFP4_BLOCK_ELEMS != 0 {
        return err(format!(
            "Q8_0->NVFP4 cols={} must be a multiple of {NVFP4_BLOCK_ELEMS}",
            view.cols
        ));
    }
    if view.rows == 0 {
        return Ok((Vec::new(), 1.0));
    }
    let amax = view.amax()?;
    if !amax.is_finite() {
        return err(format!(
            "Q8_0 input contains NaN/Inf weight values (amax={amax})"
        ));
    }
    let gs = fp4q_global(amax);
    let nb = view.cols / NVFP4_BLOCK_ELEMS;
    let row_bytes = nb * NVFP4_BLOCK_BYTES;
    let total = view
        .rows
        .checked_mul(row_bytes)
        .ok_or_else(|| Nvfp4Error(format!("NVFP4 packed size overflow ({}x{})", view.rows, view.cols)))?;
    let mut out = vec![0u8; total];

    let nthreads = worker_count(view.rows);
    if nthreads <= 1 {
        view.encode_ranges(&mut out, gs, 0, view.rows);
        return Ok((out, gs));
    }
    let row_chunk = view.rows.div_ceil(nthreads);
    let out_chunk_bytes = row_chunk * row_bytes;
    std::thread::scope(|scope| {
        let mut r0 = 0usize;
        for chunk in out.chunks_mut(out_chunk_bytes) {
            let r1 = (r0 + row_chunk).min(view.rows);
            let view_ref = &*view;
            scope.spawn(move || {
                let rows_here = r1 - r0;
                view_ref.encode_ranges(chunk, gs, r0, r0 + rows_here);
            });
            r0 = r1;
        }
    });
    Ok((out, gs))
}

/// Convert a raw GGML AoS Q8_0 matrix `[rows][cols/32][34]` (`{fp16 d, 32 i8 q}`)
/// into NVFP4 `[rows][cols/64][36]` plus its global scale.
///
/// `cols` must be a positive multiple of 64.
pub fn q8_0_aos_to_nvfp4_blocks(raw_aos: &[u8], rows: usize, cols: usize) -> Result<(Vec<u8>, f32)> {
    let view = Q8View::aos(raw_aos, rows, cols)?;
    q8_to_nvfp4(&view)
}

/// Convert a Qwen4 Q8_0 **SoA** upload buffer `[qs_all | ds_all]`
/// (`qs_all = rows*(cols/32)*32 B`, `ds_all = rows*(cols/32)*2 B` fp16 scales)
/// into NVFP4 `[rows][cols/64][36]` plus its global scale.
///
/// `cols` must be a positive multiple of 64.
pub fn q8_0_soa_to_nvfp4_blocks(raw_soa: &[u8], rows: usize, cols: usize) -> Result<(Vec<u8>, f32)> {
    let view = Q8View::soa(raw_soa, rows, cols)?;
    q8_to_nvfp4(&view)
}

// ---------------------------------------------------------------------------
// Host decode helpers (parity / tests)
// ---------------------------------------------------------------------------

/// Decode one row of a packed NVFP4 matrix `[rows][cols/64][36]` with its global
/// scale into `cols` f32 values. Host reference matching the CUDA decoder.
#[allow(dead_code)]
pub fn nvfp4_dequant_row(
    packed: &[u8],
    rows: usize,
    cols: usize,
    row: usize,
    global_scale: f32,
) -> Result<Vec<f32>> {
    if cols == 0 || cols % NVFP4_BLOCK_ELEMS != 0 {
        return err(format!(
            "NVFP4 cols={cols} must be a positive multiple of {NVFP4_BLOCK_ELEMS}"
        ));
    }
    if rows == 0 || row >= rows {
        return err(format!("NVFP4 row {row} out of range 0..{rows}"));
    }
    let nb = cols / NVFP4_BLOCK_ELEMS;
    let need = rows
        .checked_mul(nb)
        .and_then(|n| n.checked_mul(NVFP4_BLOCK_BYTES))
        .ok_or_else(|| Nvfp4Error("NVFP4 packed size overflow".into()))?;
    if packed.len() != need {
        return err(format!("NVFP4 packed len {} != expected {need}", packed.len()));
    }
    let row_base = row * nb * NVFP4_BLOCK_BYTES;
    let mut out = vec![0.0f32; cols];
    for b in 0..nb {
        let blk = &packed[row_base + b * 36..row_base + b * 36 + 36];
        let base = b * NVFP4_BLOCK_ELEMS;
        for s in 0..4usize {
            let sc = ue4m3_to_f32(blk[s]) * global_scale;
            for j in 0..8usize {
                let byte = blk[4 + 8 * s + j];
                out[base + 16 * s + j] = e2m1_to_f32(byte & 0x0f) * sc;
                out[base + 16 * s + j + 8] = e2m1_to_f32(byte >> 4) * sc;
            }
        }
    }
    Ok(out)
}

/// Decode a whole packed NVFP4 matrix to row-major f32 `[rows, cols]`.
#[allow(dead_code)]
pub fn nvfp4_dequant_matrix(
    packed: &[u8],
    rows: usize,
    cols: usize,
    global_scale: f32,
) -> Result<Vec<f32>> {
    let mut out = Vec::new();
    let need = rows
        .checked_mul(cols)
        .ok_or_else(|| Nvfp4Error("NVFP4 dequant size overflow".into()))?;
    out.try_reserve_exact(need)
        .map_err(|_| Nvfp4Error("NVFP4 matrix allocation failed".into()))?;
    for r in 0..rows {
        out.extend_from_slice(&nvfp4_dequant_row(packed, rows, cols, r, global_scale)?);
    }
    Ok(out)
}

/// Qwen4 dense-family byte savings: exact per-tensor sums for the 40-layer model
/// (given `n_qsa` full-attention/QSA layers, the rest GDN). Returns
/// `(q8_0_soa_bytes, nvfp4_bytes)` for the dense + LM-head set that should convert.
#[allow(dead_code)]
pub fn qwen4_dense_byte_footprint(n_qsa: usize) -> (u64, u64) {
    let n_layers = 40u64;
    let n_gdn = n_layers - n_qsa as u64;
    let lm_head = 248320u64 * 2048;
    // HC: per layer 2 blocks (attn, ffn), each down [256, 8192] + up [8192, 256];
    // plus output HC down/up. (norm/inject stay BF16/F32.)
    let hc = (n_layers * 2 * 2 + 2) * 256 * 8192;
    // Shared expert gate/up [512, 2048] + down [2048, 512] per layer.
    let shexp = n_layers * 3 * 512 * 2048;
    // GDN mixer: qkv [8192,2048] + gate [4096,2048] + ssm_out [2048,4096] + alpha/beta [32,2048]*2.
    let gdn_layer = 8192u64 * 2048 + 4096 * 2048 + 2048 * 4096 + 2 * 32 * 2048;
    // QSA mixer: q [8192,2048] + k/v [512,2048]*2 + output [2048,4096] + idx q [512,2048] + idx k [128,2048].
    let qsa_layer = 8192u64 * 2048 + 2 * 512 * 2048 + 2048 * 4096 + 512 * 2048 + 128 * 2048;
    let elems = lm_head + hc + shexp + n_gdn * gdn_layer + n_qsa as u64 * qsa_layer;
    let q8_bytes = elems + (elems / 32) * 2;
    let nvfp4_bytes = (elems / 64) * 36;
    (q8_bytes, nvfp4_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-Gaussian realistic dense weight matrix.
    fn realistic_weights(rows: usize, cols: usize, seed: u32) -> Vec<f32> {
        let mut state = seed;
        let mut next_u = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) as f32) / ((1u32 << 24) as f32)
        };
        let mut vals = vec![0.0f32; rows * cols];
        for v in vals.iter_mut() {
            let u = next_u();
            let mut g = 0.0f32;
            for _ in 0..4 {
                g += next_u() - 0.5;
            }
            *v = (u - 0.5) * 0.002 + g * 0.03;
        }
        // Outlier row exercises the per-subblock UE4M3 search.
        for c in 0..cols {
            vals[c] = if c % 7 == 0 { 0.9 } else { 0.01 * (c as f32 % 13.0) };
        }
        vals
    }

    fn cosine(a: &[f32], b: &[f32]) -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += x as f64 * y as f64;
            na += x as f64 * x as f64;
            nb += y as f64 * y as f64;
        }
        if na > 0.0 && nb > 0.0 {
            dot / (na.sqrt() * nb.sqrt())
        } else {
            0.0
        }
    }

    fn snr_db(a: &[f32], b: &[f32]) -> f64 {
        let mut sig = 0.0f64;
        let mut noise = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            sig += (x as f64) * (x as f64);
            let e = x as f64 - y as f64;
            noise += e * e;
        }
        10.0 * (sig / noise.max(1e-30)).log10()
    }

    /// Quantize row-major f32 [rows, cols] to raw GGML AoS Q8_0 blocks.
    fn quantize_q8_0_aos(vals: &[f32], rows: usize, cols: usize) -> Vec<u8> {
        let nb = cols / 32;
        let mut out = vec![0u8; rows * nb * 34];
        for r in 0..rows {
            for b in 0..nb {
                let src = &vals[r * cols + b * 32..r * cols + b * 32 + 32];
                let amax = src.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let d = amax / 127.0;
                let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                let off = (r * nb + b) * 34;
                out[off..off + 2].copy_from_slice(&f32_to_f16_bits(d).to_le_bytes());
                for j in 0..32 {
                    out[off + 2 + j] = (src[j] * inv).round().clamp(-127.0, 127.0) as i8 as u8;
                }
            }
        }
        out
    }

    /// Convert AoS Q8_0 bytes to Qwen4 SoA `[qs_all | ds_all]`.
    fn aos_to_soa(aos: &[u8]) -> Vec<u8> {
        let n_blocks = aos.len() / 34;
        let qs_total = n_blocks * 32;
        let mut soa = vec![0u8; aos.len()];
        let (qs, ds) = soa.split_at_mut(qs_total);
        for b in 0..n_blocks {
            let s = &aos[b * 34..(b + 1) * 34];
            ds[b * 2] = s[0];
            ds[b * 2 + 1] = s[1];
            qs[b * 32..(b + 1) * 32].copy_from_slice(&s[2..34]);
        }
        soa
    }

    fn dequant_q8_0_aos(aos: &[u8], rows: usize, cols: usize) -> Vec<f32> {
        let nb = cols / 32;
        let mut out = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for b in 0..nb {
                let off = (r * nb + b) * 34;
                let d = fp16_to_f32(u16::from_le_bytes([aos[off], aos[off + 1]]));
                for j in 0..32 {
                    out[r * cols + b * 32 + j] = d * (aos[off + 2 + j] as i8) as f32;
                }
            }
        }
        out
    }

    #[test]
    fn tables_exact() {
        assert_eq!(ue4m3_to_f32(0), 0.0);
        assert_eq!(ue4m3_to_f32(1), 1.0 / 512.0);
        assert_eq!(ue4m3_to_f32(0x38), 1.0);
        assert_eq!(ue4m3_to_f32(126), 448.0);
        assert!(ue4m3_to_f32(127).is_nan());
        assert_eq!(e2m1_to_f32(0), 0.0);
        assert_eq!(e2m1_to_f32(1), 0.5);
        assert_eq!(e2m1_to_f32(7), 6.0);
        assert_eq!(e2m1_to_f32(0b1001), -0.5);
        assert_eq!(e2m1_to_f32(0b1111), -6.0);
        assert_eq!(ue4m3_round(448.0), 126);
        assert_eq!(ue4m3_round(0.0), 0);
        assert_eq!(fp4q_global(0.0), 1.0);
        assert_eq!(fp4q_global(6.0 * 448.0), 1.0);
        // fp16 round-trip helpers
        assert_eq!(fp16_to_f32(f32_to_f16_bits(1.0)), 1.0);
        assert_eq!(fp16_to_f32(0x0000), 0.0);
        assert_eq!(fp16_to_f32(0x3c00), 1.0);
        assert_eq!(fp16_to_f32(0x0001), 1.0 / (1u32 << 24) as f32);
    }

    #[test]
    fn matches_python_packer_reference_bytes() {
        // Exact byte-for-byte parity with Barbatos's proven reference packer.
        let rows = 3usize;
        let cols = 128usize;
        let mut vals = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                let i = r * cols + c;
                let a = ((i * 37) % 251) as i32 - 125;
                vals[i] = (a as f32 / 64.0) * (((i % 7) + 1) as f32 / 3.0);
            }
        }
        let (packed, gs) = f32_to_nvfp4_blocks(&vals, rows, cols).unwrap();
        assert_eq!(gs.to_bits(), 987642083u32);
        let hex: String = packed.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(hex, "7b7d7e7bbaab0b396275a7ba1a30637597a99a1964f69f99092041649f9919306375f79f7c7e7d7b194164f6ef9e092064e6de0d002042e4ce0d103153e5dece204164e6dead0b2076797278f6ffdf0e1a4164f6be2c114163e6dead3562f6ffdf0e7a36d5dead2b6126d2d57b7a7c7d0b396326c2ccac0b7427b2bc9c2a5175aaab0a396275a7aa194063f697a99a197e7b7b7964f69f99092052649f99194163f6f79f204164f6ef9e092075f7ef0e194163f67d777a73ce0c103153e5debd3052f5f7efae1c30e5dece0c193153e5cf4d2352f5f7efae");
    }

    #[test]
    fn block_decode_matches_hand_layout() {
        let rows = 2usize;
        let cols = 128usize;
        let nb = cols / 64;
        let mut packed = vec![0u8; rows * nb * 36];
        let base = (1 * nb + 0) * 36;
        packed[base..base + 4].copy_from_slice(&[0x38, 0x40, 0x00, 126]);
        for s in 0..4usize {
            for j in 0..8usize {
                let lo = j as u8;
                let hi = (j as u8) | 8;
                packed[base + 4 + 8 * s + j] = lo | (hi << 4);
            }
        }
        let gs = 0.25f32;
        let out = nvfp4_dequant_row(&packed, rows, cols, 1, gs).unwrap();
        for j in 0..8usize {
            assert!((out[j] - E2M1_MAG[j] * gs).abs() < 1e-7);
            assert!((out[j + 8] + E2M1_MAG[j] * gs).abs() < 1e-7);
            assert_eq!(out[32 + j], 0.0);
            assert!((out[48 + j] - E2M1_MAG[j] * 448.0 * gs).abs() < 1e-6);
        }
        assert!(nvfp4_dequant_row(&packed, rows, cols, 2, gs).is_err());
    }

    #[test]
    fn f32_roundtrip_cosine_gt_099_and_snr_gt_20db() {
        let rows = 24usize;
        let cols = 1024usize;
        let vals = realistic_weights(rows, cols, 0x1234_5678);
        let (packed, gs) = f32_to_nvfp4_blocks(&vals, rows, cols).unwrap();
        assert_eq!(packed.len(), rows * (cols / 64) * 36);
        assert!(gs > 0.0 && gs.is_finite());
        let dec = nvfp4_dequant_matrix(&packed, rows, cols, gs).unwrap();
        let cos = cosine(&vals, &dec);
        let snr = snr_db(&vals, &dec);
        assert!(cos > 0.99, "F32->NVFP4 cosine {cos:.6} <= 0.99");
        assert!(snr > 20.0, "F32->NVFP4 SNR {snr:.2} dB <= 20 dB");
    }

    #[test]
    fn q8_0_aos_to_nvfp4_cosine_gt_099() {
        let rows = 24usize;
        let cols = 1024usize;
        let vals = realistic_weights(rows, cols, 0xdead_beef);
        let aos = quantize_q8_0_aos(&vals, rows, cols);
        let q8_dec = dequant_q8_0_aos(&aos, rows, cols);
        let (packed, gs) = q8_0_aos_to_nvfp4_blocks(&aos, rows, cols).unwrap();
        assert_eq!(packed.len(), rows * (cols / 64) * 36);
        let nv_dec = nvfp4_dequant_matrix(&packed, rows, cols, gs).unwrap();
        let cos_vs_f32 = cosine(&vals, &nv_dec);
        let cos_vs_q8 = cosine(&q8_dec, &nv_dec);
        assert!(cos_vs_f32 > 0.99, "Q8->NVFP4 cosine vs f32 {cos_vs_f32:.6}");
        assert!(cos_vs_q8 > 0.99, "Q8->NVFP4 cosine vs Q8 {cos_vs_q8:.6}");
    }

    #[test]
    fn q8_0_soa_matches_aos_conversion_exactly() {
        let rows = 17usize;
        let cols = 512usize;
        let vals = realistic_weights(rows, cols, 0x0bad_f00d);
        let aos = quantize_q8_0_aos(&vals, rows, cols);
        let soa = aos_to_soa(&aos);
        let (p_aos, gs_aos) = q8_0_aos_to_nvfp4_blocks(&aos, rows, cols).unwrap();
        let (p_soa, gs_soa) = q8_0_soa_to_nvfp4_blocks(&soa, rows, cols).unwrap();
        assert_eq!(p_aos, p_soa);
        assert_eq!(gs_aos.to_bits(), gs_soa.to_bits());
        let dec = nvfp4_dequant_matrix(&p_soa, rows, cols, gs_soa).unwrap();
        assert!(cosine(&vals, &dec) > 0.99);
    }

    #[test]
    fn exact_compression_ratio_and_qwen4_footprint() {
        assert_eq!(NVFP4_BLOCK_ELEMS, 64);
        assert_eq!(NVFP4_BLOCK_BYTES, 36);
        assert_eq!(Q8_0_BLOCK_ELEMS, 32);
        assert_eq!(Q8_0_BLOCK_BYTES, 34);
        let elems = 1_000_000usize - (1_000_000usize % 64);
        let q8 = (elems + (elems / 32) * 2) as u64;
        let nvfp4 = ((elems / 64) * 36) as u64;
        assert_eq!(nvfp4 * 17, q8 * 9);
        let ratio = nvfp4 as f64 / q8 as f64;
        assert!((ratio - 9.0 / 17.0).abs() < 1e-12);
        assert!((ratio - 0.52941).abs() < 1e-4);
        assert_eq!(nvfp4_over_q8_0_ratio(), (9, 17));

        // Qwen4 exact Q8_0 SoA footprint for the dense + LM-head set (40 layers):
        // ~2.25-2.47 GB decimal depending on the QSA/GDN layer mix -> ~1.19-1.31 GB.
        for n_qsa in [0usize, 8, 16, 40] {
            let (q8_b, nv_b) = qwen4_dense_byte_footprint(n_qsa);
            assert_eq!(nv_b * 17, q8_b * 9);
            assert!(q8_b > 2_200_000_000 && q8_b < 2_500_000_000);
            assert!(q8_b - nv_b > 1_050_000_000);
        }
        let (q8_b, nv_b) = qwen4_dense_byte_footprint(8);
        let gib = 1024.0 * 1024.0 * 1024.0;
        assert!((q8_b as f64 / gib - 2.257).abs() < 0.05);
        assert!((nv_b as f64 / gib - 1.195).abs() < 0.05);
    }

    #[test]
    fn rejects_bad_shapes_and_nonfinite() {
        assert!(f32_to_nvfp4_blocks(&[0.0; 64], 1, 60).is_err());
        assert!(f32_to_nvfp4_blocks(&[0.0; 64], 2, 64).is_err());
        let mut v = vec![0.0f32; 64];
        v[17] = f32::NAN;
        assert!(f32_to_nvfp4_blocks(&v, 1, 64).is_err());
        v[17] = f32::INFINITY;
        assert!(f32_to_nvfp4_blocks(&v, 1, 64).is_err());
        // Q8_0 source rejections
        assert!(q8_0_aos_to_nvfp4_blocks(&[0u8; 34], 1, 64).is_err()); // len mismatch
        assert!(q8_0_aos_to_nvfp4_blocks(&[0u8; 68], 1, 64).is_ok());
        assert!(q8_0_aos_to_nvfp4_blocks(&[0u8; 68], 2, 64).is_err());
        assert!(q8_0_soa_to_nvfp4_blocks(&[0u8; 67], 1, 64).is_err());
        // Zero matrix -> global scale 1.0, all-zero codes.
        let (p, gs) = q8_0_aos_to_nvfp4_blocks(&[0u8; 68], 1, 64).unwrap();
        assert_eq!(gs, 1.0);
        assert!(p.iter().all(|&b| b == 0));
    }
}
