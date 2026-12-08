//! CPU-side bit-exact reference mirrors of `cuda/include/barbatos_ptx_compat.cuh` software
//! fallbacks for OCP FP8 E4M3FN (`e4m3_to_f16_bits_sw`) and OCP FP4 E2M1 (`e2m1_to_f16_bits_sw`).
//!
//! Used by unit tests to verify all 256 E4M3FN byte values and all 16 E2M1 nibbles (plus packed
//! `fp4x2` bytes) against exact IEEE arithmetic on CPU without touching GPU VRAM.

/// Bit-exact mirror of `barbatos_ptx::e4m3_to_f16_bits_sw` (OCP FP8 E4M3FN -> IEEE FP16 bits).
#[inline]
pub const fn e4m3_to_f16_bits_sw(b: u8) -> u16 {
    let sign = ((b & 0x80) as u16) << 8;
    let exp = ((b >> 3) & 0x0F) as u32;
    let mant = (b & 0x07) as u32;
    if exp == 0 {
        if mant == 0 {
            return sign;
        }
        if mant < 2 {
            return sign | (6u16 << 10);
        } else if mant < 4 {
            return sign | (7u16 << 10) | (((mant - 2) as u16) << 9);
        } else {
            return sign | (8u16 << 10) | (((mant - 4) as u16) << 8);
        }
    }
    if exp == 15 && mant == 7 {
        return sign | 0x7E00;
    }
    sign | (((exp + 8) as u16) << 10) | ((mant as u16) << 7)
}

/// Bit-exact mirror of `barbatos_ptx::e2m1_to_f16_bits_sw` (OCP FP4 E2M1 nibble -> IEEE FP16 bits).
#[inline]
pub const fn e2m1_to_f16_bits_sw(nib: u8) -> u16 {
    const MAG_LUT: [u16; 8] = [
        0x0000, // 0.0
        0x3800, // 0.5
        0x3C00, // 1.0
        0x3E00, // 1.5
        0x4000, // 2.0
        0x4200, // 3.0
        0x4400, // 4.0
        0x4600, // 6.0
    ];
    let sign = ((nib & 0x08) as u16) << 12;
    sign | MAG_LUT[(nib & 0x07) as usize]
}

/// Unpack a packed FP4 E2M1x2 byte into `(lo_f16_bits, hi_f16_bits)` matching `__nv_cvt_fp4x2_to_halfraw2`.
#[inline]
pub const fn fp4x2_to_f16x2_bits_sw(byte: u8) -> (u16, u16) {
    (
        e2m1_to_f16_bits_sw(byte & 0x0F),
        e2m1_to_f16_bits_sw((byte >> 4) & 0x0F),
    )
}

/// Exact IEEE 754 binary16 (FP16) bits -> f32 conversion for verification.
#[inline]
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x3FF) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            (sign << 31) | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 0x1F {
        (sign << 31) | (0xFF << 23) | (mant << 13)
    } else {
        (sign << 31) | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_e4m3_f32(b: u8) -> f32 {
        let neg = (b & 0x80) != 0;
        let exp = (b >> 3) & 0x0F;
        let mant = b & 0x07;
        if exp == 15 && mant == 7 {
            return f32::NAN;
        }
        let mag = if exp == 0 {
            (mant as f32) * 2.0f32.powi(-9)
        } else {
            (1.0 + (mant as f32) / 8.0) * 2.0f32.powi((exp as i32) - 7)
        };
        if neg {
            -mag
        } else {
            mag
        }
    }

    #[test]
    fn software_e4m3_decode_matches_exact_ieee_for_all_256_bytes() {
        for b in 0u8..=255u8 {
            let f16_bits = e4m3_to_f16_bits_sw(b);
            let got = f16_bits_to_f32(f16_bits);
            let expected = reference_e4m3_f32(b);
            if expected.is_nan() {
                assert!(
                    got.is_nan(),
                    "byte 0x{b:02X}: expected NaN, got {got} (f16=0x{f16_bits:04X})"
                );
            } else {
                assert_eq!(
                    got.to_bits(),
                    expected.to_bits(),
                    "byte 0x{b:02X}: expected {expected} (0x{:08X}), got {got} (0x{:08X}, f16=0x{f16_bits:04X})",
                    expected.to_bits(),
                    got.to_bits()
                );
            }
        }
    }

    #[test]
    fn software_e2m1_decode_matches_exact_values_for_all_16_nibbles_and_256_bytes() {
        let expected_table: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        for nib in 0u8..16u8 {
            let f16_bits = e2m1_to_f16_bits_sw(nib);
            let got = f16_bits_to_f32(f16_bits);
            let expected = expected_table[nib as usize];
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "nibble 0x{nib:X}: expected {expected}, got {got} (f16=0x{f16_bits:04X})"
            );
        }
        // Verify packed fp4x2 lo/hi nibble ordering across all 256 byte combinations
        for byte in 0u8..=255u8 {
            let (lo, hi) = fp4x2_to_f16x2_bits_sw(byte);
            assert_eq!(
                f16_bits_to_f32(lo).to_bits(),
                expected_table[(byte & 0x0F) as usize].to_bits()
            );
            assert_eq!(
                f16_bits_to_f32(hi).to_bits(),
                expected_table[((byte >> 4) & 0x0F) as usize].to_bits()
            );
        }
    }
}
