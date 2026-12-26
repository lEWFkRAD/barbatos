//! Native Blackwell NVFP4 dense-layer weight format for DeepSeek-V4.1-Flash.
//!
//! Weight layout is byte-for-byte identical to
//! `tools/pack_deepseek41_basalt.py::nvfp4_matrix()` and the verified
//! `dsv41_dspark.cu` decoder:
//!
//! * `[rows][cols/64][36]` row-major blocks (64 values / 36 bytes),
//! * bytes `0..3`: four positive UE4M3 subblock scales (one per 16 values),
//! * bytes `4..35`: 32 code bytes; byte `4 + 8*s + j` has low nibble
//!   `value[16*s + j]` and high nibble `value[16*s + j + 8]`,
//! * E2M1 nibble magnitudes `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`, bit 3 is the sign,
//! * `value = E2M1(nibble) * UE4M3(scale) * global_scale` (one f32 per matrix).
//!
//! Compared with the Q8_0 SoA dense layout (`34 B` per 32 values) this cuts
//! weight bytes by `(36/64) / (34/32) = 17/18 ≈ 0.529` and halves activation
//! reads per token. Small sensitive tensors stay at Q8_0/F32/BF16.

use anyhow::{bail, Result};

use super::engram::fp16_to_f32;
use super::weights::f32_to_f16_bits;

pub const NVFP4_BLOCK_ELEMS: usize = 64;
pub const NVFP4_BLOCK_BYTES: usize = 36;
pub const Q8_1_BLOCK_ELEMS: usize = 32;
pub const Q8_1_BLOCK_BYTES: usize = 36;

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

/// Round an f32 to the nearest E2M1 nibble (ties to even-ish thresholds matching
/// `pack_deepseek41_basalt.py::e2m1_round`).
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

/// Candidate subblock-scale offsets searched for minimum squared error, in the
/// same `sorted(range(-8, 17), key=abs)` order as the reference packer.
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
                    // negative E2M1 value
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
            let blk = &mut dst[b * 36..b * 36 + 36];
            encode_block(v, gs, blk);
        }
    }
}

/// Quantize a row-major `[rows, cols]` f32 matrix into the native Blackwell
/// NVFP4 block layout `[rows][cols/64][36]` plus its single global scale.
///
/// `cols` must be a positive multiple of 64 and all values must be finite.
/// Rows are encoded in parallel across available CPU cores (std threads).
pub fn f32_to_nvfp4_blocks(vals: &[f32], rows: usize, cols: usize) -> Result<(Vec<u8>, f32)> {
    if cols == 0 || cols % NVFP4_BLOCK_ELEMS != 0 {
        bail!("NVFP4 cols={cols} must be a positive multiple of 64");
    }
    let elems = rows
        .checked_mul(cols)
        .ok_or_else(|| anyhow::anyhow!("NVFP4 element count overflow ({rows}x{cols})"))?;
    if vals.len() != elems {
        bail!(
            "NVFP4 input len {} != rows*cols {elems} ({rows}x{cols})",
            vals.len()
        );
    }
    let nb = cols / NVFP4_BLOCK_ELEMS;
    let row_bytes = nb * NVFP4_BLOCK_BYTES;
    if rows == 0 {
        return Ok((Vec::new(), 1.0));
    }

    // Pass 1: matrix-wide amax + finiteness check (parallel across chunks).
    let nthreads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 24)
        .min(rows.max(1));
    let row_chunk = rows.div_ceil(nthreads);
    let amax = if nthreads <= 1 {
        let mut amax = 0.0f32;
        for (idx, &v) in vals.iter().enumerate() {
            if !v.is_finite() {
                bail!("NVFP4 input contains NaN/Inf at element {idx}");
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
                            bail!("NVFP4 input contains NaN/Inf at element {}", base + i);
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
                        .unwrap_or_else(|_| Err(anyhow::anyhow!("NVFP4 encoder thread panicked")))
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
        .ok_or_else(|| anyhow::anyhow!("NVFP4 packed size overflow ({rows}x{cols})"))?;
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

/// Decode one row of a packed NVFP4 matrix `[rows][cols/64][36]` with its global
/// scale into `cols` f32 values. Host reference matching the CUDA decoder.
pub fn nvfp4_dequant_row(
    packed: &[u8],
    rows: usize,
    cols: usize,
    row: usize,
    global_scale: f32,
) -> Result<Vec<f32>> {
    if cols == 0 || cols % NVFP4_BLOCK_ELEMS != 0 {
        bail!("NVFP4 cols={cols} must be a positive multiple of 64");
    }
    if rows == 0 || row >= rows {
        bail!("NVFP4 row {row} out of range 0..{rows}");
    }
    let nb = cols / NVFP4_BLOCK_ELEMS;
    let need = rows
        .checked_mul(nb)
        .and_then(|n| n.checked_mul(NVFP4_BLOCK_BYTES))
        .ok_or_else(|| anyhow::anyhow!("NVFP4 packed size overflow"))?;
    if packed.len() != need {
        bail!("NVFP4 packed len {} != expected {need}", packed.len());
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
pub fn nvfp4_dequant_matrix(
    packed: &[u8],
    rows: usize,
    cols: usize,
    global_scale: f32,
) -> Result<Vec<f32>> {
    let mut out = Vec::new();
    out.try_reserve_exact(rows * cols)
        .map_err(|_| anyhow::anyhow!("NVFP4 matrix allocation failed"))?;
    for r in 0..rows {
        out.extend_from_slice(&nvfp4_dequant_row(packed, rows, cols, r, global_scale)?);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// 36-byte GGML block_q8_1 activation quantizer (matches dsv41_nvfp4_dense.cu)
// ---------------------------------------------------------------------------

#[inline]
fn q8_1_finite(v: f32) -> f32 {
    if v.abs() > 65504.0 {
        65504.0f32.copysign(v)
    } else {
        v
    }
}

/// Quantize row-major `[rows, dim]` f32 activations into 36-byte GGML
/// `block_q8_1` rows: `{ fp16 d, fp16 sum, 32 int8 q }`, `d = amax / 127`.
/// Mirrors `dsv41_quantize_q8_1_36b_f32` (including the warp xor-tree sum).
pub fn quantize_q8_1_36b_rows(x: &[f32], rows: usize, dim: usize) -> Result<Vec<u8>> {
    if dim == 0 || dim % Q8_1_BLOCK_ELEMS != 0 {
        bail!("Q8_1 dim={dim} must be a positive multiple of 32");
    }
    let elems = rows
        .checked_mul(dim)
        .ok_or_else(|| anyhow::anyhow!("Q8_1 element count overflow"))?;
    if x.len() != elems {
        bail!("Q8_1 input len {} != rows*dim {elems}", x.len());
    }
    let nb = dim / Q8_1_BLOCK_ELEMS;
    let mut out = vec![0u8; rows * nb * Q8_1_BLOCK_BYTES];
    for r in 0..rows {
        for b in 0..nb {
            let src = &x[r * dim + b * 32..r * dim + b * 32 + 32];
            let mut amax = 0.0f32;
            for &v in src {
                let a = v.abs();
                if a > amax {
                    amax = a;
                }
            }
            // Match the CUDA warp xor-reduction tree for `sum`.
            let mut s = [0.0f32; 32];
            s.copy_from_slice(src);
            for o in [16usize, 8, 4, 2, 1] {
                for i in 0..o {
                    s[i] += s[i + o];
                }
            }
            let sum = s[0];
            let d = q8_1_finite(amax / 127.0);
            let dst =
                &mut out[(r * nb + b) * Q8_1_BLOCK_BYTES..(r * nb + b + 1) * Q8_1_BLOCK_BYTES];
            dst[0..2].copy_from_slice(&f32_to_f16_bits(q8_1_finite(d)).to_le_bytes());
            dst[2..4].copy_from_slice(&f32_to_f16_bits(q8_1_finite(sum)).to_le_bytes());
            for (j, &v) in src.iter().enumerate() {
                let q = if amax == 0.0 {
                    0i8
                } else {
                    let q = (v / d).round();
                    q.clamp(-127.0, 127.0) as i8
                };
                dst[4 + j] = q as u8;
            }
        }
    }
    Ok(out)
}

/// Decode 36-byte Q8_1 rows `[rows][dim/32][36]` into f32 `[rows, dim]` using the
/// fp16 block scale (`d * q`). Used by host parity checks; the second fp16
/// (sum) half is not needed by the NVFP4 kernels.
pub fn dequant_q8_1_36b_rows(q8: &[u8], rows: usize, dim: usize) -> Result<Vec<f32>> {
    if dim == 0 || dim % Q8_1_BLOCK_ELEMS != 0 {
        bail!("Q8_1 dim={dim} must be a positive multiple of 32");
    }
    let nb = dim / 32;
    let need = rows * nb * Q8_1_BLOCK_BYTES;
    if q8.len() != need {
        bail!("Q8_1 len {} != expected {need}", q8.len());
    }
    let mut out = vec![0.0f32; rows * dim];
    for r in 0..rows {
        for b in 0..nb {
            let blk = &q8[(r * nb + b) * 36..(r * nb + b + 1) * 36];
            let d = fp16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            for j in 0..32 {
                out[r * dim + b * 32 + j] = d * (blk[4 + j] as i8) as f32;
            }
        }
    }
    Ok(out)
}

/// Exact byte footprint of the eight large dense families for DeepSeek-V4.1:
/// Q8_0 SoA (`34 B / 32 values`) vs NVFP4 (`36 B / 64 values`).
pub fn dense_family_byte_savings() -> (u64, u64) {
    let per_layer: u64 = 32768 * 1280      // attn_q_b [32768, 1280]
        + 8 * 1024 * 4096                  // attn_output_a [8, 1024, 4096]
        + 5120 * 8192                      // attn_output_b [5120, 8192]
        + 3 * 2304 * 5120; // shexp gate/up/down [2304, 5120]
    let elems = per_layer * 40
        + 2 * 25600 * 6144                  // engram_kv [25600, 6144] on layers 1, 14
        + 129280 * 5120; // output_head [129280, 5120]
    let q8_bytes = elems + (elems / 32) * 2;
    let nvfp4_bytes = (elems / 64) * 36;
    (q8_bytes, nvfp4_bytes)
}

/// Environment gate for the opt-in NVFP4 dense path (default OFF).
pub const NVFP4_DENSE_ENV: &str = "BARBATOS_DSV41_NVFP4_DENSE";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dspark_keeps_lm_head_q8_0() {
        // Standalone NVFP4 dense converts the LM head too.
        assert!(super::super::weights::output_head_nvfp4_enabled(
            true, false
        ));
        // With DSpark loaded the LM head must remain Q8_0 SoA for drafting.
        assert!(!super::super::weights::output_head_nvfp4_enabled(
            true, true
        ));
        // Default (NVFP4 off) never converts the LM head.
        assert!(!super::super::weights::output_head_nvfp4_enabled(
            false, false
        ));
        assert!(!super::super::weights::output_head_nvfp4_enabled(
            false, true
        ));
    }

    #[test]
    fn tables_exact() {
        assert_eq!(ue4m3_to_f32(0), 0.0);
        assert_eq!(ue4m3_to_f32(1), 1.0 / 512.0);
        assert_eq!(ue4m3_to_f32(0x38), 1.0);
        assert_eq!(ue4m3_to_f32(126), 448.0);
        assert_eq!(ue4m3_to_f32(127).is_nan(), true);
        assert_eq!(e2m1_to_f32(0), 0.0);
        assert_eq!(e2m1_to_f32(1), 0.5);
        assert_eq!(e2m1_to_f32(7), 6.0);
        assert_eq!(e2m1_to_f32(0b1001), -0.5);
        assert_eq!(e2m1_to_f32(0b1111), -6.0);
        assert_eq!(ue4m3_round(448.0), 126);
        assert_eq!(ue4m3_round(0.0), 0);
        assert_eq!(fp4q_global(0.0), 1.0);
        assert_eq!(fp4q_global(6.0 * 448.0), 1.0);
    }

    #[test]
    fn block_decode_matches_hand_layout() {
        let rows = 2usize;
        let cols = 128usize;
        let nb = cols / 64;
        let mut packed = vec![0u8; rows * nb * 36];
        // Row 1, block 0: scales [0x38 (=1.0), 0x40 (=2.0), 0x00 (=0), 126 (=448)]
        // and nibble patterns: low nibbles 0..7 magnitudes, high nibbles sign-flipped.
        let base = (1 * nb + 0) * 36;
        packed[base..base + 4].copy_from_slice(&[0x38, 0x40, 0x00, 126]);
        for s in 0..4usize {
            for j in 0..8usize {
                let lo = j as u8; // 0,0.5,1,1.5,2,3,4,6
                let hi = (j as u8) | 8; // negatives
                packed[base + 4 + 8 * s + j] = lo | (hi << 4);
            }
        }
        let gs = 0.25f32;
        let out = nvfp4_dequant_row(&packed, rows, cols, 1, gs).unwrap();
        for j in 0..8usize {
            let sc0 = 1.0 * gs;
            let sc3 = 448.0 * gs;
            assert!(
                (out[j] - E2M1_MAG[j] * sc0).abs() < 1e-7,
                "j={j} got {} want {}",
                out[j],
                E2M1_MAG[j] * sc0
            );
            assert!(
                (out[j + 8] - (-E2M1_MAG[j]) * sc0).abs() < 1e-7,
                "hi j={j} got {} want {}",
                out[j + 8],
                -E2M1_MAG[j] * sc0
            );
            // Subblock 2 uses scale 0 -> zeros.
            assert_eq!(out[32 + j], 0.0);
            // Subblock 3 uses scale 448 * gs.
            assert!((out[48 + j] - E2M1_MAG[j] * sc3).abs() < 1e-6);
        }
        assert!(nvfp4_dequant_row(&packed, rows, cols, 2, gs).is_err());
        assert!(nvfp4_dequant_row(&packed, rows, cols, 0, 0.0).is_ok());
        assert!(nvfp4_dequant_row(&packed[..packed.len() - 1], rows, cols, 0, gs).is_err());
    }

    #[test]
    fn quantize_snr_exceeds_20db_and_is_exact_on_grid() {
        let rows = 24usize;
        let cols = 1024usize;
        let mut vals = vec![0.0f32; rows * cols];
        let mut state = 0x1234_5678u32;
        for v in vals.iter_mut() {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let u = ((state >> 8) as f32) / ((1u32 << 24) as f32);
            // Pseudo-Gaussian via sum of uniforms, scaled like real dense weights.
            let mut g = 0.0f32;
            for _ in 0..4 {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                g += ((state >> 8) as f32) / ((1u32 << 24) as f32) - 0.5;
            }
            *v = (u - 0.5) * 0.002 + g * 0.03;
        }
        // Outlier rows exercise the per-subblock UE4M3 search.
        for c in 0..cols {
            vals[c] = if c % 7 == 0 {
                0.9
            } else {
                0.01 * (c as f32 % 13.0)
            };
        }
        let (packed, gs) = f32_to_nvfp4_blocks(&vals, rows, cols).unwrap();
        assert_eq!(packed.len(), rows * (cols / 64) * 36);
        assert!(gs > 0.0 && gs.is_finite());
        let dec = nvfp4_dequant_matrix(&packed, rows, cols, gs).unwrap();
        assert_eq!(dec.len(), vals.len());
        let mut sig = 0.0f64;
        let mut noise = 0.0f64;
        for (a, b) in vals.iter().zip(dec.iter()) {
            let a = *a as f64;
            let b = *b as f64;
            sig += a * a;
            let e = a - b;
            noise += e * e;
        }
        let snr = 10.0 * (sig / noise.max(1e-30)).log10();
        assert!(snr > 20.0, "NVFP4 SNR {snr:.2} dB <= 20 dB");

        // Exact grid values must round-trip to within one E2M1 step.
        let code = 0x40u8; // UE4M3 = 2.0
        let gs2 = 0.5f32;
        let sc = ue4m3_to_f32(code) * gs2;
        let grid: Vec<f32> = (0..64)
            .map(|i| {
                let nib = (i % 16) as u8;
                e2m1_to_f32(nib) * sc
            })
            .collect();
        let (p2, g2) = f32_to_nvfp4_blocks(&grid, 1, 64).unwrap();
        let d2 = nvfp4_dequant_row(&p2, 1, 64, 0, g2).unwrap();
        for (a, b) in grid.iter().zip(d2.iter()) {
            assert!(
                (a - b).abs() <= g2 * 448.0 * 0.26,
                "grid roundtrip {a} vs {b}"
            );
        }
    }

    #[test]
    fn quantize_rejects_bad_shapes_and_nonfinite() {
        assert!(f32_to_nvfp4_blocks(&[0.0; 64], 1, 60).is_err());
        assert!(f32_to_nvfp4_blocks(&[0.0; 64], 2, 64).is_err());
        let mut v = vec![0.0f32; 64];
        v[17] = f32::NAN;
        assert!(f32_to_nvfp4_blocks(&v, 1, 64).is_err());
        v[17] = f32::INFINITY;
        assert!(f32_to_nvfp4_blocks(&v, 1, 64).is_err());
    }

    #[test]
    fn eight_dense_families_byte_savings() {
        let (q8, nvfp4) = dense_family_byte_savings();
        let gib = 1024.0 * 1024.0 * 1024.0;
        // Exact sizes for the eight large dense families.
        assert_eq!(q8, 7_532_789_760);
        assert_eq!(nvfp4, 3_987_947_520);
        assert_eq!(q8 - nvfp4, 3_544_842_240);
        assert!((q8 as f64 / gib - 7.01546).abs() < 1e-3);
        assert!((nvfp4 as f64 / gib - 3.71407).abs() < 1e-3);
        // Q8_0 SoA (34 B / 32) -> NVFP4 (36 B / 64): nvfp4/q8 = 9/17.
        assert_eq!(q8 * 9, nvfp4 * 17);
        // Model-wide dense VRAM drops from 9.114 GiB to ~5.81 GiB: the eight
        // families save 3.301 GiB; the remaining 2.10 GiB are the small
        // high-precision tensors intentionally kept (token_embd BF16, F32
        // router, norms, attn_q_a/kv, compressor, indexer, ...).
        let total_dense_before: u64 = 9_786_593_728;
        let total_dense_after = total_dense_before - (q8 - nvfp4);
        assert!((total_dense_before as f64 / gib - 9.11447).abs() < 1e-3);
        assert!((total_dense_after as f64 / gib - 5.81308).abs() < 1e-3);
        assert!((q8 - nvfp4) as f64 / gib > 3.2);
    }

    #[test]
    fn quantize_q8_1_36b_layout() {
        let rows = 3usize;
        let dim = 128usize;
        let mut x = vec![0.0f32; rows * dim];
        for (r, row) in x.chunks_mut(dim).enumerate() {
            for (c, v) in row.iter_mut().enumerate() {
                *v = ((r * dim + c) as f32 - 50.0) * 0.125;
            }
        }
        let q = quantize_q8_1_36b_rows(&x, rows, dim).unwrap();
        assert_eq!(q.len(), rows * (dim / 32) * 36);
        let dec = dequant_q8_1_36b_rows(&q, rows, dim).unwrap();
        for (a, b) in x.iter().zip(dec.iter()) {
            // One int8 step of the block scale.
            assert!((a - b).abs() <= 0.2, "{a} vs {b}");
        }
        // All-zero block quantizes to d=0 and all-zero codes.
        let zeros = vec![0.0f32; 32];
        let zq = quantize_q8_1_36b_rows(&zeros, 1, 32).unwrap();
        assert_eq!(&zq[4..36], &[0u8; 32]);
    }

    #[test]
    #[ignore = "requires real CUDA/C++ dsv41 FFI (not available under CPU fake-nvcc stub)"]
    fn cpp_host_decode_and_gemm_parity() {
        use barbatos_cuda_sys::ffi;
        use std::ffi::c_void;

        let rows = 5usize;
        let cols = 256usize;
        let mut w = vec![0.0f32; rows * cols];
        let mut state = 0xdead_beefu32;
        for v in w.iter_mut() {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let u = ((state >> 8) as f32) / ((1u32 << 24) as f32);
            *v = (u - 0.5) * 0.5;
        }
        let (packed, gs) = f32_to_nvfp4_blocks(&w, rows, cols).unwrap();

        // 1) Row decode parity: C++ host decoder vs Rust nvfp4_dequant_row.
        let max_rel = std::thread::scope(|_| -> f32 {
            let mut worst = 0.0f32;
            for row in 0..rows {
                let rust_row = nvfp4_dequant_row(&packed, rows, cols, row, gs).unwrap();
                let mut cpp_row = vec![0.0f32; cols];
                let rc = unsafe {
                    ffi::dsv41_nvfp4_dequant_row_f32(
                        packed.as_ptr() as *const c_void,
                        rows as i32,
                        cols as i32,
                        row as i32,
                        gs,
                        cpp_row.as_mut_ptr(),
                    )
                };
                assert_eq!(rc, ffi::DSV41_NVFP4_OK);
                for (a, b) in rust_row.iter().zip(cpp_row.iter()) {
                    let den = a.abs().max(b.abs()).max(1e-6);
                    worst = worst.max((a - b).abs() / den);
                }
            }
            worst
        });
        assert!(max_rel < 1e-4, "C++ host decode max_rel {max_rel}");

        // 2) GEMM math parity: C++ host emulation of the duplicated-E2M1 dp4a
        //    kernel vs Rust decoded-weight x dequantized-Q8_1 reference.
        let r_rows = 3usize;
        let mut x = vec![0.0f32; r_rows * cols];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i as f32) * 0.037).sin() * 0.7;
        }
        let xq = quantize_q8_1_36b_rows(&x, r_rows, cols).unwrap();
        let x_deq = dequant_q8_1_36b_rows(&xq, r_rows, cols).unwrap();

        let mut cpp_out = vec![0.0f32; r_rows * rows];
        let rc = unsafe {
            ffi::dsv41_nvfp4_host_gemm_f32(
                packed.as_ptr() as *const c_void,
                gs,
                xq.as_ptr() as *const c_void,
                cpp_out.as_mut_ptr(),
                r_rows as i32,
                rows as i32,
                cols as i32,
            )
        };
        assert_eq!(rc, ffi::DSV41_NVFP4_OK);

        let w_deq = nvfp4_dequant_matrix(&packed, rows, cols, gs).unwrap();
        let mut worst = 0.0f32;
        for r in 0..r_rows {
            for o in 0..rows {
                let mut acc = 0.0f32;
                for c in 0..cols {
                    acc = x_deq[r * cols + c].mul_add(w_deq[o * cols + c], acc);
                }
                let got = cpp_out[r * rows + o];
                let den = acc.abs().max(got.abs()).max(1e-5);
                worst = worst.max((acc - got).abs() / den);
            }
        }
        assert!(worst < 1e-4, "C++ host gemm max_rel {worst}");
    }
    #[test]
    fn matches_python_packer_reference_bytes() {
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
}
