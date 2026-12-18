//! Exact CPU reference quantizer and dequantizer for Inkling 2's MoE expert formats:
//!
//! - **NVFP4 (`block_nvfp4`, layers 0..=19)**: 64 values per 36-byte block:
//!   - `d[4]`: four unsigned OCP FP8 E4M3 (`UE4M3`, bias 7, max 448.0, `0x7F` = NaN -> 0.0)
//!     sub-block scales for the four 16-element sub-blocks `s = 0..4`.
//!   - `qs[32]`: sub-block `s` occupies `qs[8*s .. 8*s + 8]`; byte `j` (`0..8`) stores
//!     element `16*s + j` in the low nibble (`& 0x0F`) and element `16*s + j + 8` in the
//!     high nibble (`>> 4`), encoded as signed E2M1 (`{0, 0.5, 1, 1.5, 2, 3, 4, 6}` with
//!     sign in bit 3).
//!   - Trailing 16-byte tail per expert blob: little-endian `FP32 { s_gate, s_up, s_down, 0.0 }`,
//!     where each outer scale multiplies its corresponding matrix's dequantized values.
//!   - Exact Inkling 2 expert blob size: `4,478,992` bytes.
//!
//! - **Q8_0 (`block_q8_0`, layers 20..=23)**: 32 values per 34-byte block:
//!   - `d`: 2-byte little-endian IEEE 754 binary16 (FP16) scale.
//!   - `qs[32]`: 32 signed `i8` quants.
//!   - Exact Inkling 2 expert blob size: `8,460,288` bytes.

use anyhow::{bail, ensure, Result};

/// Inkling 2 Mini physical layer count.
pub const NUM_LAYERS: usize = 24;
/// Inkling 2 Mini routed experts per layer.
pub const EXPERTS_PER_LAYER: usize = 128;
/// Inkling 2 Mini hidden dimension (`n_embd`).
pub const N_EMBD: usize = 2304;
/// Inkling 2 Mini routed expert intermediate width (`n_ff_exp`).
pub const N_FF_EXP: usize = 1152;
/// Exclusive upper layer index for NVFP4 experts (layers `0..=19` are NVFP4; `20..=23` are Q8_0).
pub const NVFP4_LAYER_END: usize = 20;

/// Number of scalar elements in one expert matrix (`gate`, `up`, or `down`).
pub const EXPERT_MATRIX_ELEMS: usize = N_FF_EXP * N_EMBD; // 2,654,208
/// Total scalar elements across `gate`, `up`, and `down` for one expert.
pub const EXPERT_TOTAL_ELEMS: usize = 3 * EXPERT_MATRIX_ELEMS; // 7,962,624

/// Elements per `block_nvfp4` super-block (4 sub-blocks of 16).
pub const QK_NVFP4: usize = 64;
/// Elements per NVFP4 sub-block (1 UE4M3 scale + 8 nibble bytes).
pub const QK_NVFP4_SUB: usize = 16;
/// Byte size of one `block_nvfp4` (`d[4]` + `qs[32]`).
pub const NVFP4_BLOCK_BYTES: usize = 36;
/// Trailing FP32 scale tail size (`{s_gate, s_up, s_down, 0.0}`).
pub const NVFP4_TAIL_BYTES: usize = 16;
/// Byte size of one NVFP4 expert matrix (`2,654,208 / 64 * 36 = 1,492,992`).
pub const NVFP4_MATRIX_BYTES: usize = (EXPERT_MATRIX_ELEMS / QK_NVFP4) * NVFP4_BLOCK_BYTES;
/// Exact byte size of one Inkling 2 NVFP4 expert blob (`4,478,992`).
pub const NVFP4_EXPERT_BLOB_BYTES: usize = 3 * NVFP4_MATRIX_BYTES + NVFP4_TAIL_BYTES;

/// Elements per `block_q8_0`.
pub const QK8_0: usize = 32;
/// Byte size of one `block_q8_0` (`f16 d` + `i8 qs[32]`).
pub const Q8_0_BLOCK_BYTES: usize = 34;
/// Byte size of one Q8_0 expert matrix (`2,654,208 / 32 * 34 = 2,820,096`).
pub const Q8_0_MATRIX_BYTES: usize = (EXPERT_MATRIX_ELEMS / QK8_0) * Q8_0_BLOCK_BYTES;
/// Exact byte size of one Inkling 2 Q8_0 expert blob (`8,460,288`).
pub const Q8_0_EXPERT_BLOB_BYTES: usize = 3 * Q8_0_MATRIX_BYTES;

/// Exact byte size of one uncompressed FP32 expert payload (`[gate | up | down]`).
pub const F32_EXPERT_BLOB_BYTES: usize = EXPERT_TOTAL_ELEMS * 4;

/// Maximum finite magnitude representable in OCP E4M3 (`1.75 * 2^8`).
pub const UE4M3_MAX: f32 = 448.0;
/// Maximum finite magnitude representable in E2M1.
pub const E2M1_MAX: f32 = 6.0;

/// Exact signed E2M1 lookup table (4-bit code -> float value).
/// Codes `0..8` are `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`; codes `8..16` carry the sign bit.
pub const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Compile-time lookup table of all 127 finite non-negative UE4M3 values (`0x00..=0x7E`).
pub const UE4M3_LUT: [f32; 127] = build_ue4m3_lut();

const fn build_ue4m3_lut() -> [f32; 127] {
    let mut lut = [0.0f32; 127];
    let mut c = 1usize;
    while c < 127 {
        let e = (c >> 3) & 0xF;
        let m = c & 0x7;
        lut[c] = if e == 0 {
            // Subnormal: m * 2^-9
            (m as f32) / 512.0
        } else {
            // Normal: (1 + m / 8) * 2^(e - 7)
            let mant = 1.0 + (m as f32) * 0.125;
            let shift = (e as i32) - 7;
            if shift >= 0 {
                mant * ((1u32 << (shift as u32)) as f32)
            } else {
                mant / ((1u32 << ((-shift) as u32)) as f32)
            }
        };
        c += 1;
    }
    lut
}

/// Convert IEEE 754 binary16 bit pattern to `f32`.
#[inline]
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal: normalize mantissa
        let mut m = mant;
        let mut e = 127i32 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        f32::from_bits(sign | ((e as u32) << 23) | (m << 13))
    } else if exp == 31 {
        if mant == 0 {
            f32::from_bits(sign | 0x7F80_0000)
        } else {
            f32::from_bits(sign | 0x7FC0_0000 | (mant << 13))
        }
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}

/// Convert `f32` to IEEE 754 binary16 bit pattern using round-to-nearest-even.
#[inline]
pub fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        if mant != 0 {
            let payload = ((mant >> 13) as u16).max(1);
            return sign | 0x7E00 | payload;
        }
        return sign | 0x7C00;
    }

    let mut he = exp - 112; // (exp - 127) + 15
    if he >= 31 {
        return sign | 0x7C00;
    }

    if he <= 0 {
        if he < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - he) as u32;
        let half = 1u32 << (shift - 1);
        let rem = m & ((1u32 << shift) - 1);
        let mut q = m >> shift;
        if rem > half || (rem == half && (q & 1) != 0) {
            q += 1;
        }
        return sign | (q as u16);
    }

    let rem = mant & 0x1FFF;
    let mut q = mant >> 13;
    if rem > 0x1000 || (rem == 0x1000 && (q & 1) != 0) {
        q += 1;
    }
    if q == 0x0400 {
        q = 0;
        he += 1;
        if he >= 31 {
            return sign | 0x7C00;
        }
    }
    sign | ((he as u16) << 10) | (q as u16)
}

/// Decode an OCP FP8 E4M3FN scale byte to `f32`, matching CUDA `cvt.rn.f16x2.e4m3x2`:
/// bit 7 is sign, `0x7F`/`0xFF` (NaN) decode to `0.0`.
#[inline]
pub fn ue4m3_to_f32(byte: u8) -> f32 {
    let mag = (byte & 0x7F) as usize;
    if mag >= 127 {
        0.0
    } else if (byte & 0x80) != 0 {
        -UE4M3_LUT[mag]
    } else {
        UE4M3_LUT[mag]
    }
}

/// Validate that all scale bytes in an NVFP4 matrix or full Inkling 2 expert blob are
/// valid non-negative finite UE4M3 codes (`0x00..=0x7E`, matching CUDA `cvt.rn.f16x2.e4m3x2`
/// without NaN or negative sign bit) and that any trailing FP32 outer scales are finite and >= 0.
pub fn validate_nvfp4_scales(blob: &[u8]) -> Result<()> {
    let blocks = if blob.len() == NVFP4_EXPERT_BLOB_BYTES {
        let tail = &blob[3 * NVFP4_MATRIX_BYTES..];
        for (idx, name) in [(0, "s_gate"), (4, "s_up"), (8, "s_down")] {
            let s = f32::from_le_bytes(tail[idx..idx + 4].try_into().unwrap());
            ensure!(
                s.is_finite() && s >= 0.0,
                "invalid NVFP4 outer scale {name}={s} (must be finite and >= 0)"
            );
        }
        &blob[..3 * NVFP4_MATRIX_BYTES]
    } else if blob.len().is_multiple_of(NVFP4_BLOCK_BYTES) {
        blob
    } else {
        bail!(
            "invalid NVFP4 buffer length {}: expected {NVFP4_EXPERT_BLOB_BYTES} or multiple of {NVFP4_BLOCK_BYTES}",
            blob.len()
        );
    };

    for (blk_idx, blk) in blocks.as_chunks::<NVFP4_BLOCK_BYTES>().0.iter().enumerate() {
        for (s, &code) in blk.iter().take(4).enumerate() {
            ensure!(
                code < 0x7F,
                "invalid NVFP4 UE4M3 scale byte 0x{code:02X} at block {blk_idx} sub-block {s} (must be < 0x7F)"
            );
        }
    }
    Ok(())
}

/// Validate that every 34-byte `block_q8_0` block in `blob` has a finite FP16 scale.
pub fn validate_q8_0_scales(blob: &[u8]) -> Result<()> {
    ensure!(
        blob.len().is_multiple_of(Q8_0_BLOCK_BYTES),
        "invalid Q8_0 buffer length {}: must be a multiple of {Q8_0_BLOCK_BYTES}",
        blob.len()
    );
    for (blk_idx, blk) in blob.as_chunks::<Q8_0_BLOCK_BYTES>().0.iter().enumerate() {
        let d_bits = u16::from_le_bytes([blk[0], blk[1]]);
        let d = f16_bits_to_f32(d_bits);
        ensure!(
            d.is_finite(),
            "non-finite Q8_0 FP16 scale 0x{d_bits:04X} at block {blk_idx}"
        );
    }
    Ok(())
}

/// Encode a non-negative `f32` to the nearest finite UE4M3 byte (`0x00..=0x7E`),
/// ties to even, saturating at `448.0`.
#[inline]
pub fn f32_to_ue4m3(v: f32) -> u8 {
    if v.is_nan() || v <= 0.0 {
        return 0;
    }
    if v >= UE4M3_MAX {
        return 126;
    }
    // Binary search for smallest index `hi` such that UE4M3_LUT[hi] >= v.
    let mut lo = 0usize;
    let mut hi = 126usize;
    while lo < hi {
        let mid = (lo + hi) >> 1;
        if UE4M3_LUT[mid] < v {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if hi == 0 {
        return 0;
    }
    let lower = UE4M3_LUT[hi - 1];
    let upper = UE4M3_LUT[hi];
    let dl = v - lower;
    let du = upper - v;
    if dl > du || (dl == du && (hi & 1) == 0) {
        hi as u8
    } else {
        (hi - 1) as u8
    }
}

/// Quantize a single scalar to its nearest 4-bit signed E2M1 code (ties to even, saturating at ±6.0).
#[inline]
pub fn quantize_e2m1(v: f32) -> u8 {
    let a = v.abs();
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
    if v < 0.0 && c > 0 {
        c | 0x08
    } else {
        c
    }
}

/// Fallible variant of [`quantize_q8_0`] that rejects non-finite inputs and bad lengths.
pub fn try_quantize_q8_0(src: &[f32]) -> Result<Vec<u8>> {
    ensure!(
        src.len().is_multiple_of(QK8_0),
        "quantize_q8_0 requires input length divisible by {QK8_0}, got {}",
        src.len()
    );
    for (idx, &v) in src.iter().enumerate() {
        ensure!(
            v.is_finite(),
            "quantize_q8_0 received non-finite input at index {idx}: {v}"
        );
    }
    let nb = src.len() / QK8_0;
    let mut out = vec![0u8; nb * Q8_0_BLOCK_BYTES];

    for b in 0..nb {
        let xb = &src[b * QK8_0..(b + 1) * QK8_0];
        let mut amax = 0.0f32;
        for &v in xb {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        // Clamp scale to max finite f16 so finite weights never produce Inf scale.
        let d = (amax / 127.0).min(65504.0);
        let d_bits = f32_to_f16_bits(d);
        // Compute inverse scale from the exact stored FP16 value (handling underflow to 0 cleanly).
        let d_stored = f16_bits_to_f32(d_bits);
        let id = if d_stored > 0.0 && d_stored.is_finite() {
            1.0 / d_stored
        } else {
            0.0
        };

        let dst = &mut out[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
        dst[0..2].copy_from_slice(&d_bits.to_le_bytes());
        for j in 0..QK8_0 {
            // Round ties to even to match CUDA `__float2int_rn`.
            let q = (xb[j] * id).round_ties_even().clamp(-127.0, 127.0) as i8;
            dst[2 + j] = q as u8;
        }
    }
    Ok(out)
}

/// Quantize `src` (length must be a multiple of 32) into exact 34-byte `block_q8_0` blocks.
///
/// Each 32-element block stores little-endian IEEE FP16 scale `d = amax / 127.0`
/// followed by 32 signed `i8` quants. Panics on non-finite inputs or invalid length.
pub fn quantize_q8_0(src: &[f32]) -> Vec<u8> {
    try_quantize_q8_0(src).expect("quantize_q8_0 invalid input")
}

/// Dequantize exact 34-byte `block_q8_0` blocks into `n` `f32` values (`n` divisible by 32).
pub fn dequantize_q8_0(src: &[u8], n: usize) -> Vec<f32> {
    assert_eq!(
        n % QK8_0,
        0,
        "dequantize_q8_0 requires n divisible by {QK8_0}, got {n}"
    );
    let nb = n / QK8_0;
    let expected_bytes = nb * Q8_0_BLOCK_BYTES;
    assert_eq!(
        src.len(),
        expected_bytes,
        "dequantize_q8_0 expected {expected_bytes} bytes for {n} elements, got {}",
        src.len()
    );

    let mut out = vec![0.0f32; n];
    for b in 0..nb {
        let blk = &src[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
        let d_bits = u16::from_le_bytes([blk[0], blk[1]]);
        let d = f16_bits_to_f32(d_bits);
        let yb = &mut out[b * QK8_0..(b + 1) * QK8_0];
        for j in 0..QK8_0 {
            yb[j] = (blk[2 + j] as i8) as f32 * d;
        }
    }
    out
}

/// Fallible variant of [`quantize_nvfp4_matrix`] that rejects non-finite inputs and bad lengths.
pub fn try_quantize_nvfp4_matrix(src: &[f32]) -> Result<(Vec<u8>, f32)> {
    ensure!(
        src.len().is_multiple_of(QK_NVFP4),
        "quantize_nvfp4_matrix requires input length divisible by {QK_NVFP4}, got {}",
        src.len()
    );
    let nb = src.len() / QK_NVFP4;
    let mut matrix_amax = 0.0f32;
    for (idx, &v) in src.iter().enumerate() {
        ensure!(
            v.is_finite(),
            "quantize_nvfp4_matrix received non-finite input at index {idx}: {v}"
        );
        let av = v.abs();
        if av > matrix_amax {
            matrix_amax = av;
        }
    }

    // Guard against zero / subnormal matrix_amax causing `inv_outer_six` overflow to Inf.
    if matrix_amax <= 1e-30f32 {
        return Ok((vec![0u8; nb * NVFP4_BLOCK_BYTES], 1.0));
    }

    let outer_scale = matrix_amax / (E2M1_MAX * UE4M3_MAX);
    let inv_outer_six = 1.0 / (E2M1_MAX * outer_scale);

    let mut out = vec![0u8; nb * NVFP4_BLOCK_BYTES];
    for b in 0..nb {
        let blk = &mut out[b * NVFP4_BLOCK_BYTES..(b + 1) * NVFP4_BLOCK_BYTES];
        let base = b * QK_NVFP4;
        for s in 0..4 {
            let xb = &src[base + s * QK_NVFP4_SUB..base + (s + 1) * QK_NVFP4_SUB];
            let mut sub_amax = 0.0f32;
            for &v in xb {
                let av = v.abs();
                if av > sub_amax {
                    sub_amax = av;
                }
            }
            let d_code = if sub_amax > 0.0 {
                f32_to_ue4m3(sub_amax * inv_outer_six)
            } else {
                0
            };
            blk[s] = d_code;

            let eff_scale = ue4m3_to_f32(d_code) * outer_scale;
            let inv = if eff_scale > 1e-35 && eff_scale.is_finite() {
                1.0 / eff_scale
            } else {
                0.0
            };
            let qs = &mut blk[4 + s * 8..4 + (s + 1) * 8];
            for j in 0..8 {
                let lo = quantize_e2m1(xb[j] * inv);
                let hi = quantize_e2m1(xb[j + 8] * inv);
                qs[j] = lo | (hi << 4);
            }
        }
    }
    Ok((out, outer_scale))
}

/// Quantize a weight matrix (`src.len() % 64 == 0`) into Inkling 2's exact 36-byte `block_nvfp4`
/// blocks plus its outer FP32 matrix scale (`s_matrix = matrix_amax / (6.0 * 448.0)`).
///
/// Layout per 64-element block (`36` bytes):
/// - `blk[0..4]`: four UE4M3 sub-block scales `d[0..4]`
/// - `blk[4..36]`: four 8-byte nibble slices; sub-block `s` stores element `16*s + j`
///   in the low nibble and `16*s + j + 8` in the high nibble of `blk[4 + 8*s + j]`.
pub fn quantize_nvfp4_matrix(src: &[f32]) -> (Vec<u8>, f32) {
    try_quantize_nvfp4_matrix(src).expect("quantize_nvfp4_matrix invalid input")
}

/// Dequantize Inkling 2 `block_nvfp4` blocks with their outer FP32 matrix scale (`outer_scale`).
pub fn dequantize_nvfp4_matrix(blocks: &[u8], outer_scale: f32, n: usize) -> Vec<f32> {
    assert_eq!(
        n % QK_NVFP4,
        0,
        "dequantize_nvfp4_matrix requires n divisible by {QK_NVFP4}, got {n}"
    );
    let nb = n / QK_NVFP4;
    let expected_bytes = nb * NVFP4_BLOCK_BYTES;
    assert_eq!(
        blocks.len(),
        expected_bytes,
        "dequantize_nvfp4_matrix expected {expected_bytes} bytes for {n} elements, got {}",
        blocks.len()
    );

    let mut out = vec![0.0f32; n];
    for b in 0..nb {
        let blk = &blocks[b * NVFP4_BLOCK_BYTES..(b + 1) * NVFP4_BLOCK_BYTES];
        let base = b * QK_NVFP4;
        for s in 0..4 {
            let eff_scale = ue4m3_to_f32(blk[s]) * outer_scale;
            let qs = &blk[4 + s * 8..4 + (s + 1) * 8];
            let yb = &mut out[base + s * QK_NVFP4_SUB..base + (s + 1) * QK_NVFP4_SUB];
            for j in 0..8 {
                let byte = qs[j];
                yb[j] = E2M1_LUT[(byte & 0x0F) as usize] * eff_scale;
                yb[j + 8] = E2M1_LUT[(byte >> 4) as usize] * eff_scale;
            }
        }
    }
    out
}

/// Pack Inkling 2 expert matrices `gate [1152, 2304]`, `up [1152, 2304]`, `down [2304, 1152]`
/// into the exact `4,478,992`-byte NVFP4 blob (`[gate | up | down | FP32 {s_gate, s_up, s_down, 0.0}]`).
pub fn pack_nvfp4_expert_blob(gate: &[f32], up: &[f32], down: &[f32]) -> Vec<u8> {
    assert_eq!(
        gate.len(),
        EXPERT_MATRIX_ELEMS,
        "gate must have {EXPERT_MATRIX_ELEMS} elements, got {}",
        gate.len()
    );
    assert_eq!(
        up.len(),
        EXPERT_MATRIX_ELEMS,
        "up must have {EXPERT_MATRIX_ELEMS} elements, got {}",
        up.len()
    );
    assert_eq!(
        down.len(),
        EXPERT_MATRIX_ELEMS,
        "down must have {EXPERT_MATRIX_ELEMS} elements, got {}",
        down.len()
    );

    let (g_blk, s_gate) = quantize_nvfp4_matrix(gate);
    let (u_blk, s_up) = quantize_nvfp4_matrix(up);
    let (d_blk, s_down) = quantize_nvfp4_matrix(down);

    let mut blob = Vec::with_capacity(NVFP4_EXPERT_BLOB_BYTES);
    blob.extend_from_slice(&g_blk);
    blob.extend_from_slice(&u_blk);
    blob.extend_from_slice(&d_blk);
    blob.extend_from_slice(&s_gate.to_le_bytes());
    blob.extend_from_slice(&s_up.to_le_bytes());
    blob.extend_from_slice(&s_down.to_le_bytes());
    blob.extend_from_slice(&0.0f32.to_le_bytes());
    debug_assert_eq!(blob.len(), NVFP4_EXPERT_BLOB_BYTES);
    blob
}

/// Unpacked Inkling 2 NVFP4 expert `(gate, up, down)` FP32 matrices plus outer scales `(s_gate, s_up, s_down)`.
pub type UnpackedNvfp4Expert = (Vec<f32>, Vec<f32>, Vec<f32>, [f32; 3]);

/// Unpack a `4,478,992`-byte Inkling 2 NVFP4 expert blob into `(gate, up, down)` FP32 vectors
/// plus the 3 outer scales `(s_gate, s_up, s_down)`.
pub fn unpack_nvfp4_expert_blob(blob: &[u8]) -> Result<UnpackedNvfp4Expert> {
    ensure!(
        blob.len() == NVFP4_EXPERT_BLOB_BYTES,
        "NVFP4 expert blob must be {NVFP4_EXPERT_BLOB_BYTES} bytes, got {}",
        blob.len()
    );
    let m = NVFP4_MATRIX_BYTES;
    let tail = &blob[3 * m..];
    let s_gate = f32::from_le_bytes(tail[0..4].try_into().unwrap());
    let s_up = f32::from_le_bytes(tail[4..8].try_into().unwrap());
    let s_down = f32::from_le_bytes(tail[8..12].try_into().unwrap());

    let gate = dequantize_nvfp4_matrix(&blob[0..m], s_gate, EXPERT_MATRIX_ELEMS);
    let up = dequantize_nvfp4_matrix(&blob[m..2 * m], s_up, EXPERT_MATRIX_ELEMS);
    let down = dequantize_nvfp4_matrix(&blob[2 * m..3 * m], s_down, EXPERT_MATRIX_ELEMS);
    Ok((gate, up, down, [s_gate, s_up, s_down]))
}

/// Pack Inkling 2 expert matrices `gate [1152, 2304]`, `up [1152, 2304]`, `down [2304, 1152]`
/// into the exact `8,460,288`-byte Q8_0 blob (`[gate | up | down]`).
pub fn pack_q8_0_expert_blob(gate: &[f32], up: &[f32], down: &[f32]) -> Vec<u8> {
    assert_eq!(
        gate.len(),
        EXPERT_MATRIX_ELEMS,
        "gate must have {EXPERT_MATRIX_ELEMS} elements, got {}",
        gate.len()
    );
    assert_eq!(
        up.len(),
        EXPERT_MATRIX_ELEMS,
        "up must have {EXPERT_MATRIX_ELEMS} elements, got {}",
        up.len()
    );
    assert_eq!(
        down.len(),
        EXPERT_MATRIX_ELEMS,
        "down must have {EXPERT_MATRIX_ELEMS} elements, got {}",
        down.len()
    );

    let g_blk = quantize_q8_0(gate);
    let u_blk = quantize_q8_0(up);
    let d_blk = quantize_q8_0(down);

    let mut blob = Vec::with_capacity(Q8_0_EXPERT_BLOB_BYTES);
    blob.extend_from_slice(&g_blk);
    blob.extend_from_slice(&u_blk);
    blob.extend_from_slice(&d_blk);
    debug_assert_eq!(blob.len(), Q8_0_EXPERT_BLOB_BYTES);
    blob
}

/// Unpack an `8,460,288`-byte Inkling 2 Q8_0 expert blob into `(gate, up, down)` FP32 vectors.
pub fn unpack_q8_0_expert_blob(blob: &[u8]) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    ensure!(
        blob.len() == Q8_0_EXPERT_BLOB_BYTES,
        "Q8_0 expert blob must be {Q8_0_EXPERT_BLOB_BYTES} bytes, got {}",
        blob.len()
    );
    let m = Q8_0_MATRIX_BYTES;
    let gate = dequantize_q8_0(&blob[0..m], EXPERT_MATRIX_ELEMS);
    let up = dequantize_q8_0(&blob[m..2 * m], EXPERT_MATRIX_ELEMS);
    let down = dequantize_q8_0(&blob[2 * m..3 * m], EXPERT_MATRIX_ELEMS);
    Ok((gate, up, down))
}

/// Pack concatenated FP32 `[gate | up | down]` bytes for the given Inkling 2 physical layer:
/// NVFP4 for layers `0..=19`, Q8_0 for layers `20..=23`.
pub fn pack_f32_expert_for_layer(layer: usize, f32_bytes: &[u8]) -> Result<Vec<u8>> {
    if layer >= NUM_LAYERS {
        bail!("layer {layer} out of range 0..{NUM_LAYERS}");
    }
    ensure!(
        f32_bytes.len() == F32_EXPERT_BLOB_BYTES,
        "FP32 expert payload must be {F32_EXPERT_BLOB_BYTES} bytes ({EXPERT_TOTAL_ELEMS} f32), got {}",
        f32_bytes.len()
    );
    let mut vals = Vec::with_capacity(EXPERT_TOTAL_ELEMS);
    for (idx, chunk) in f32_bytes.as_chunks::<4>().0.iter().enumerate() {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        ensure!(
            v.is_finite(),
            "non-finite FP32 weight at index {idx} for layer {layer}: {v}"
        );
        vals.push(v);
    }
    let m = EXPERT_MATRIX_ELEMS;
    let gate = &vals[0..m];
    let up = &vals[m..2 * m];
    let down = &vals[2 * m..3 * m];
    if layer < NVFP4_LAYER_END {
        Ok(pack_nvfp4_expert_blob(gate, up, down))
    } else {
        Ok(pack_q8_0_expert_blob(gate, up, down))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_weights(n: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            // xorshift64* -> approximate Gaussian via sum of 6 uniforms (CLT)
            let mut sum = 0.0f32;
            for _ in 0..6 {
                s ^= s >> 12;
                s ^= s << 25;
                s ^= s >> 27;
                let u =
                    ((s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32) / ((1u32 << 24) as f32);
                sum += u - 0.5;
            }
            out.push(sum * scale);
        }
        out
    }

    fn snr_and_mae(orig: &[f32], recon: &[f32]) -> (f64, f64) {
        assert_eq!(orig.len(), recon.len());
        let mut sig = 0.0f64;
        let mut err = 0.0f64;
        let mut mae = 0.0f64;
        for (&a, &b) in orig.iter().zip(recon.iter()) {
            let d = (a - b) as f64;
            sig += (a as f64) * (a as f64);
            err += d * d;
            mae += d.abs();
        }
        let snr_db = if err > 0.0 {
            10.0 * (sig / err).log10()
        } else {
            f64::INFINITY
        };
        (snr_db, mae / orig.len() as f64)
    }

    #[test]
    fn exact_inkling2_byte_constants() {
        assert_eq!(EXPERT_MATRIX_ELEMS, 2_654_208);
        assert_eq!(EXPERT_TOTAL_ELEMS, 7_962_624);
        assert_eq!(NVFP4_EXPERT_BLOB_BYTES, 4_478_992);
        assert_eq!(Q8_0_EXPERT_BLOB_BYTES, 8_460_288);
    }

    #[test]
    fn f16_roundtrip_special_and_normal_values() {
        let cases: &[(f32, u16)] = &[
            (0.0, 0x0000),
            (-0.0, 0x8000),
            (1.0, 0x3C00),
            (-2.0, 0xC000),
            (0.5, 0x3800),
            (65504.0, 0x7BFF),
            (2.0f32.powi(-14), 0x0400), // smallest normal
            (2.0f32.powi(-24), 0x0001), // smallest subnormal
        ];
        for &(val, expected_bits) in cases {
            let bits = f32_to_f16_bits(val);
            assert_eq!(bits, expected_bits, "f32_to_f16_bits({val})");
            let back = f16_bits_to_f32(bits);
            assert_eq!(
                back.to_bits(),
                val.to_bits(),
                "f16_bits_to_f32(0x{bits:04X})"
            );
        }
        assert!(f16_bits_to_f32(0x7C00).is_infinite());
        assert!(f16_bits_to_f32(0x7E00).is_nan());
    }

    #[test]
    fn ue4m3_lut_and_roundtrip() {
        assert_eq!(ue4m3_to_f32(0x00), 0.0);
        assert_eq!(ue4m3_to_f32(0x7E), 448.0);
        assert_eq!(ue4m3_to_f32(0x7F), 0.0);
        assert_eq!(ue4m3_to_f32(0xFF), 0.0);
        assert_eq!(ue4m3_to_f32(0x38), 1.0); // e=7, m=0 -> 1.0
        for c in 0u8..=126 {
            let v = ue4m3_to_f32(c);
            assert_eq!(
                f32_to_ue4m3(v),
                c,
                "exact roundtrip failed for code {c} ({v})"
            );
            if c > 0 {
                assert!(
                    v > ue4m3_to_f32(c - 1),
                    "UE4M3 table must be strictly monotonic"
                );
            }
        }
    }

    #[test]
    fn q8_0_quantize_dequantize_snr_and_mae() {
        let src = synthetic_weights(65_536, 0x1234_5678, 0.08);
        let q = quantize_q8_0(&src);
        assert_eq!(q.len(), (src.len() / 32) * 34);
        let recon = dequantize_q8_0(&q, src.len());
        let (snr, mae) = snr_and_mae(&src, &recon);
        assert!(snr > 38.0, "Q8_0 SNR too low: {snr:.2} dB");
        assert!(mae < 5e-4, "Q8_0 MAE too high: {mae:.6}");

        // All-zero block should stay exact zero.
        let zeros = vec![0.0f32; 64];
        let qz = quantize_q8_0(&zeros);
        assert_eq!(dequantize_q8_0(&qz, 64), zeros);
    }

    #[test]
    fn nvfp4_quantize_dequantize_snr_and_mae() {
        let src = synthetic_weights(65_536, 0xCAFE_BABE, 0.08);
        let (blocks, outer_scale) = quantize_nvfp4_matrix(&src);
        assert_eq!(blocks.len(), (src.len() / 64) * 36);
        assert!(outer_scale > 0.0 && outer_scale.is_finite());

        let recon = dequantize_nvfp4_matrix(&blocks, outer_scale, src.len());
        let (snr, mae) = snr_and_mae(&src, &recon);
        // 4-bit FP4 Gaussian SNR is typically ~17-20 dB.
        assert!(snr > 16.0, "NVFP4 SNR too low: {snr:.2} dB");
        assert!(mae < 0.01, "NVFP4 MAE too high: {mae:.6}");

        // Verify block_nvfp4 nibble placement (element j -> low nibble, j+8 -> high nibble).
        let mut exact = vec![0.0f32; 64];
        exact[0] = 6.0;
        exact[8] = -3.0;
        exact[16 + 3] = 1.5;
        exact[16 + 11] = -0.5;
        let (eb, es) = quantize_nvfp4_matrix(&exact);
        let er = dequantize_nvfp4_matrix(&eb, es, 64);
        assert!((er[0] - 6.0).abs() < 1e-4, "got {}", er[0]);
        assert!((er[8] + 3.0).abs() < 1e-4, "got {}", er[8]);
        assert!((er[19] - 1.5).abs() < 1e-4, "got {}", er[19]);
        assert!((er[27] + 0.5).abs() < 1e-4, "got {}", er[27]);
    }

    #[test]
    fn pack_full_inkling2_expert_blobs_exact_sizes() {
        // Use fast deterministic pattern across full [1152, 2304] matrices.
        let gate: Vec<f32> = (0..EXPERT_MATRIX_ELEMS)
            .map(|i| ((i % 97) as f32 - 48.0) * 0.002)
            .collect();
        let up: Vec<f32> = (0..EXPERT_MATRIX_ELEMS)
            .map(|i| ((i % 89) as f32 - 44.0) * 0.0015)
            .collect();
        let down: Vec<f32> = (0..EXPERT_MATRIX_ELEMS)
            .map(|i| ((i % 83) as f32 - 41.0) * 0.001)
            .collect();

        let nvfp4_blob = pack_nvfp4_expert_blob(&gate, &up, &down);
        assert_eq!(nvfp4_blob.len(), 4_478_992);
        // Trailing 4th float must be 0.0.
        let pad_f32 = f32::from_le_bytes(nvfp4_blob[4_478_988..4_478_992].try_into().unwrap());
        assert_eq!(pad_f32, 0.0);

        let (g_r, u_r, d_r, scales) = unpack_nvfp4_expert_blob(&nvfp4_blob).unwrap();
        assert!(scales.iter().all(|&s| s > 0.0 && s.is_finite()));
        assert!(snr_and_mae(&gate, &g_r).0 > 16.0);
        assert!(snr_and_mae(&up, &u_r).0 > 16.0);
        assert!(snr_and_mae(&down, &d_r).0 > 16.0);

        let q8_blob = pack_q8_0_expert_blob(&gate, &up, &down);
        assert_eq!(q8_blob.len(), 8_460_288);
        let (g_q, u_q, d_q) = unpack_q8_0_expert_blob(&q8_blob).unwrap();
        assert!(snr_and_mae(&gate, &g_q).0 > 38.0);
        assert!(snr_and_mae(&up, &u_q).0 > 38.0);
        assert!(snr_and_mae(&down, &d_q).0 > 38.0);
    }

    #[test]
    fn verify_dequant_against_live_inkling2_basalt_if_present() {
        use barbatos_loader::{BasaltContainer, ModelPack};
        use std::path::Path;

        let Ok(live_pack) = std::env::var("BARBATOS_TEST_PACK") else {
            return;
        };
        if !Path::new(&live_pack).exists() {
            return;
        }
        let pack = BasaltContainer::open(&live_pack).expect("open live BASALTMF pack");
        crate::registry::verify_model_pack_compatibility(&pack).expect("live pack compatibility");

        // Layer 0, Expert 0: NVFP4 (4,478,992 bytes)
        let mut nv_blob = vec![0u8; NVFP4_EXPERT_BLOB_BYTES];
        pack.read_expert_blob_into(0, 0, &mut nv_blob).unwrap();
        let (g, u, d, scales) = unpack_nvfp4_expert_blob(&nv_blob).unwrap();
        assert!(
            scales.iter().all(|&s| s > 0.0 && s.is_finite()),
            "bad tail scales: {scales:?}"
        );
        assert!(g.iter().all(|v| v.is_finite()));
        assert!(u.iter().all(|v| v.is_finite()));
        assert!(d.iter().all(|v| v.is_finite()));
        let g_rms =
            (g.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / g.len() as f64).sqrt();
        assert!(
            g_rms > 1e-4 && g_rms < 1.0,
            "unexpected L0E0 gate RMS: {g_rms}"
        );

        // Re-quantizing already-NVFP4 weights through our packer must preserve very high SNR.
        let repacked = pack_nvfp4_expert_blob(&g, &u, &d);
        assert_eq!(repacked.len(), NVFP4_EXPERT_BLOB_BYTES);
        let (g_re, _, _, _) = unpack_nvfp4_expert_blob(&repacked).unwrap();
        let (re_snr, _) = snr_and_mae(&g, &g_re);
        assert!(
            re_snr > 24.0,
            "NVFP4 re-quantize SNR unexpectedly low: {re_snr:.2} dB"
        );

        // Layer 20, Expert 0: Q8_0 (8,460,288 bytes)
        let mut q8_blob = vec![0u8; Q8_0_EXPERT_BLOB_BYTES];
        pack.read_expert_blob_into(20, 0, &mut q8_blob).unwrap();
        let (g20, u20, d20) = unpack_q8_0_expert_blob(&q8_blob).unwrap();
        assert!(g20.iter().all(|v| v.is_finite()));
        assert!(u20.iter().all(|v| v.is_finite()));
        assert!(d20.iter().all(|v| v.is_finite()));
        let g20_rms =
            (g20.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / g20.len() as f64).sqrt();
        assert!(
            g20_rms > 1e-4 && g20_rms < 1.0,
            "unexpected L20E0 gate RMS: {g20_rms}"
        );
    }

    #[test]
    fn quant_rejects_non_finite_handles_subnormal_and_validates_scales() {
        let mut bad = vec![0.0f32; 64];
        bad[7] = f32::NAN;
        assert!(try_quantize_q8_0(&bad).is_err());
        assert!(try_quantize_nvfp4_matrix(&bad).is_err());

        // Subnormal matrix_amax must not produce Inf/NaN scales or codes.
        let sub = vec![1e-40f32; 64];
        let (blks, outer) = try_quantize_nvfp4_matrix(&sub).unwrap();
        assert!(outer.is_finite() && outer > 0.0);
        assert!(validate_nvfp4_scales(&blks).is_ok());
        assert!(dequantize_nvfp4_matrix(&blks, outer, 64)
            .iter()
            .all(|&v| v == 0.0));

        // OCP E4M3FN sign bit parity + scale validation rejecting >= 0x7F.
        assert_eq!(ue4m3_to_f32(0xB8), -1.0);
        let mut bad_blk = vec![0u8; NVFP4_BLOCK_BYTES];
        bad_blk[0] = 0x7F;
        assert!(validate_nvfp4_scales(&bad_blk).is_err());
        bad_blk[0] = 0x80;
        assert!(validate_nvfp4_scales(&bad_blk).is_err());

        // Q8_0 scale validation rejects NaN/Inf f16 scales.
        let mut bad_q8 = vec![0u8; Q8_0_BLOCK_BYTES];
        bad_q8[0..2].copy_from_slice(&0x7C00u16.to_le_bytes()); // +Inf
        assert!(validate_q8_0_scales(&bad_q8).is_err());
    }
}
