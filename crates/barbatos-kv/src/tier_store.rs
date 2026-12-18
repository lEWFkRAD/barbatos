//! 3-Tier KV storage backends (`GpuTierBackend`, `RamTierPool`, `NvmeSlabStore`),
//! integrity checksumming, and cross-loop ResidualQuant / LoopAnchor compaction codec.

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

#[cfg(unix)]
fn open_slab_file(path: &Path) -> io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(true)
        .mode(0o600)
        .custom_flags(O_NOFOLLOW_FLAG)
        .open(path)
}

#[cfg(not(unix))]
fn open_slab_file(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(true)
        .open(path)
}

#[cfg(unix)]
#[inline]
fn file_read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(buf, offset)
}

#[cfg(windows)]
fn file_read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        match file.seek_read(buf, offset) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "failed to fill buffer via seek_read",
                ));
            }
            Ok(n) => {
                buf = &mut buf[n..];
                offset = offset.checked_add(n as u64).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "offset overflow")
                })?;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(unix)]
#[inline]
fn file_write_all_at(file: &File, buf: &[u8], offset: u64) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.write_all_at(buf, offset)
}

#[cfg(windows)]
fn file_write_all_at(file: &File, mut buf: &[u8], mut offset: u64) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        match file.seek_write(buf, offset) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "failed to write whole buffer via seek_write",
                ));
            }
            Ok(n) => {
                buf = &buf[n..];
                offset = offset.checked_add(n as u64).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "offset overflow")
                })?;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

use barbatos_cuda_sys::{CudaStream, DeviceBuf, PinnedBuf};
use serde::{Deserialize, Serialize};
use tracing::warn;

use crate::{KvError, PageEncoding, PageId, Result, NVME_ALIGNMENT};

#[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
const O_NOFOLLOW_FLAG: i32 = 0o100000;
#[cfg(all(
    target_os = "linux",
    not(any(target_arch = "aarch64", target_arch = "arm"))
))]
const O_NOFOLLOW_FLAG: i32 = 0o400000;
#[cfg(target_os = "macos")]
const O_NOFOLLOW_FLAG: i32 = 0x0100;
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
const O_NOFOLLOW_FLAG: i32 = 0;

/// Aligns `n` upward to the next multiple of `align` (which must be a power of two).
///
/// Saturates at the largest multiple of `align` representable in `usize` on overflow.
#[inline]
pub const fn align_up(n: usize, align: usize) -> usize {
    assert!(align.is_power_of_two(), "align must be a power of two");
    let mask = align - 1;
    match n.checked_add(mask) {
        Some(sum) => sum & !mask,
        None => usize::MAX & !mask,
    }
}

#[inline]
fn checked_align_up(n: usize, align: usize) -> Result<usize> {
    if !align.is_power_of_two() {
        return Err(KvError::InvalidConfig(format!(
            "alignment ({align}) must be a power of two"
        )));
    }
    let mask = align - 1;
    n.checked_add(mask)
        .map(|sum| sum & !mask)
        .ok_or_else(|| KvError::InvalidConfig(format!("align_up overflow for {n} (align={align})")))
}

/// Computes a fast 64-bit integrity checksum combining IEEE CRC32 (upper 32 bits)
/// and FNV-1a 32-bit (lower 32 bits) to detect both burst bit-flips and byte reordering.
pub fn page_checksum(data: &[u8]) -> u64 {
    static CRC32_TABLE: OnceLock<[u32; 256]> = OnceLock::new();
    let table = CRC32_TABLE.get_or_init(|| {
        let mut tbl = [0u32; 256];
        for (i, slot) in tbl.iter_mut().enumerate() {
            let mut c = i as u32;
            for _ in 0..8 {
                if (c & 1) != 0 {
                    c = 0xedb8_8320 ^ (c >> 1);
                } else {
                    c >>= 1;
                }
            }
            *slot = c;
        }
        tbl
    });

    let mut crc = 0xffff_ffffu32;
    let mut fnv = 0x811c_9dc5u32;
    for &b in data {
        crc = table[((crc ^ b as u32) & 0xff) as usize] ^ (crc >> 8);
        fnv ^= b as u32;
        fnv = fnv.wrapping_mul(0x0100_0193);
    }
    crc ^= 0xffff_ffffu32;
    ((crc as u64) << 32) | (fnv as u64)
}

// ============================================================================
// Cross-loop Compaction Layout & Hadamard INT2 Residual Codec
// ============================================================================

/// Describes the exact per-page byte layout for cross-loop KV compaction.
///
/// For Inkling 2 Mini (8 full-attention visits: L5, L11-p0, L17-p0, L11-p1, L17-p1,
/// L11-p2, L17-p2, L23; 16 tokens/page; 2 KiB/token/visit):
/// - `visit_bytes = 32,768` (32 KiB)
/// - `Fp8Exact`: `8 * 32 KiB = 256 KiB`
/// - `LoopResidualInt2`: `4 * 32 KiB (128 KiB) + 4 * 8 KiB INT2 (32 KiB) + 4 * 1 KiB scales (4 KiB) = 164 KiB`
/// - `LoopAnchorShared`: `4 * 32 KiB = 128 KiB`
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactionLayout {
    pub num_full_visits: usize,
    pub visit_bytes: usize,
    /// Full-visit indices retained verbatim in FP8 (e.g. `[0, 5, 6, 7]` for L5, L11-p2, L17-p2, L23).
    pub anchor_visits: Vec<usize>,
    /// `(residual_visit_idx, anchor_visit_idx)` pairs encoded as Hadamard-rotated INT2 residuals.
    pub residual_pairs: Vec<(usize, usize)>,
    /// Power-of-two Hadamard transform / per-head scale group length in FP8 elements.
    pub hadamard_group: usize,
}

impl CompactionLayout {
    /// Inkling 2 Mini default layout: 256 KiB FP8 -> 164 KiB LoopResidualInt2 -> 128 KiB LoopAnchorShared.
    pub fn inkling2_mini() -> Self {
        Self {
            num_full_visits: 8,
            visit_bytes: 32 * 1024,
            anchor_visits: vec![0, 5, 6, 7],
            residual_pairs: vec![(1, 5), (2, 6), (3, 5), (4, 6)],
            hadamard_group: 128,
        }
    }

    /// Creates a custom scaled layout (e.g., for compact unit/fuzz tests) while preserving
    /// the exact Inkling 2 Mini 4-anchor + 4-residual topology.
    pub fn custom_inkling_scaled(visit_bytes: usize, hadamard_group: usize) -> Result<Self> {
        if visit_bytes == 0
            || !hadamard_group.is_power_of_two()
            || !visit_bytes.is_multiple_of(hadamard_group)
            || !visit_bytes.is_multiple_of(4)
        {
            return Err(KvError::InvalidConfig(format!(
                "visit_bytes ({visit_bytes}) must be non-zero, divisible by 4 and by power-of-two hadamard_group ({hadamard_group})"
            )));
        }
        Ok(Self {
            num_full_visits: 8,
            visit_bytes,
            anchor_visits: vec![0, 5, 6, 7],
            residual_pairs: vec![(1, 5), (2, 6), (3, 5), (4, 6)],
            hadamard_group,
        })
    }

    /// Derives a compaction layout directly from [`barbatos_loader::LoopModelGeometry`].
    pub fn from_geometry(
        geom: &barbatos_loader::LoopModelGeometry,
        page_tokens: usize,
    ) -> Result<Self> {
        let num_full_visits = geom.num_full_visits;
        if num_full_visits == 0 {
            return Err(KvError::InvalidConfig(
                "model geometry has zero full-attention visits".into(),
            ));
        }
        let visit_bytes = page_tokens * 2 * geom.n_head_kv * geom.head_dim;
        let mut anchor_visits = Vec::new();
        let mut residual_pairs = Vec::new();
        for v in &geom.visits {
            if let Some(fidx) = v.full_visit_idx {
                if let Some(anchor) = v.anchor_full_visit_idx {
                    residual_pairs.push((fidx, anchor));
                } else {
                    anchor_visits.push(fidx);
                }
            }
        }
        let hadamard_group = geom.head_dim.next_power_of_two().min(visit_bytes).max(4);
        if !visit_bytes.is_multiple_of(hadamard_group) || !visit_bytes.is_multiple_of(4) {
            return Err(KvError::InvalidConfig(format!(
                "visit_bytes ({visit_bytes}) incompatible with hadamard_group ({hadamard_group})"
            )));
        }
        Ok(Self {
            num_full_visits,
            visit_bytes,
            anchor_visits,
            residual_pairs,
            hadamard_group,
        })
    }

    pub fn fp8_page_bytes(&self) -> usize {
        self.num_full_visits * self.visit_bytes
    }

    pub fn anchor_shared_page_bytes(&self) -> usize {
        self.anchor_visits.len() * self.visit_bytes
    }

    pub fn residual_packed_bytes_per_visit(&self) -> usize {
        self.visit_bytes / 4
    }

    pub fn residual_scale_bytes_per_visit(&self) -> usize {
        (self.visit_bytes / self.hadamard_group) * std::mem::size_of::<f32>()
    }

    pub fn residual_int2_page_bytes(&self) -> usize {
        self.anchor_shared_page_bytes()
            + self.residual_pairs.len()
                * (self.residual_packed_bytes_per_visit() + self.residual_scale_bytes_per_visit())
    }

    pub fn page_bytes(&self, encoding: PageEncoding) -> usize {
        match encoding {
            PageEncoding::Fp8Exact => self.fp8_page_bytes(),
            PageEncoding::LoopResidualInt2 => self.residual_int2_page_bytes(),
            PageEncoding::LoopAnchorShared => self.anchor_shared_page_bytes(),
        }
    }

    /// Transforms a page payload from `from` encoding to a more compact `to` encoding.
    pub fn compact_payload(
        &self,
        src: &[u8],
        from: PageEncoding,
        to: PageEncoding,
    ) -> Result<Vec<u8>> {
        if from == to {
            return Ok(src.to_vec());
        }
        if !from.can_compact_to(to) {
            return Err(KvError::InvalidCompaction { from, to });
        }
        let expected = self.page_bytes(from);
        if src.len() != expected {
            return Err(KvError::PayloadSizeMismatch {
                expected,
                actual: src.len(),
            });
        }

        match (from, to) {
            (PageEncoding::Fp8Exact, PageEncoding::LoopResidualInt2) => {
                Ok(self.encode_fp8_to_res2(src))
            }
            (PageEncoding::LoopResidualInt2, PageEncoding::LoopAnchorShared) => {
                // Anchor visits sit contiguously in the prefix of LoopResidualInt2.
                Ok(src[..self.anchor_shared_page_bytes()].to_vec())
            }
            (PageEncoding::Fp8Exact, PageEncoding::LoopAnchorShared) => {
                let mut out = Vec::with_capacity(self.anchor_shared_page_bytes());
                for &anchor_idx in &self.anchor_visits {
                    let start = anchor_idx * self.visit_bytes;
                    out.extend_from_slice(&src[start..start + self.visit_bytes]);
                }
                Ok(out)
            }
            _ => Err(KvError::InvalidCompaction { from, to }),
        }
    }

    fn encode_fp8_to_res2(&self, src: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.residual_int2_page_bytes());

        // 1. Copy anchor visits verbatim in FP8.
        for &anchor_idx in &self.anchor_visits {
            let start = anchor_idx * self.visit_bytes;
            out.extend_from_slice(&src[start..start + self.visit_bytes]);
        }

        // 2. Encode each looped residual visit as Rademacher-Hadamard INT2 + per-head f32 scales.
        let mut group_buf = vec![0.0f32; self.hadamard_group];
        let mut q_buf = vec![0u8; self.hadamard_group];
        let num_groups = self.visit_bytes / self.hadamard_group;
        let mut scales = Vec::with_capacity(num_groups);
        let mut packed = Vec::with_capacity(self.residual_packed_bytes_per_visit());

        for &(res_idx, anchor_idx) in &self.residual_pairs {
            scales.clear();
            packed.clear();

            let res_slice = &src[res_idx * self.visit_bytes..(res_idx + 1) * self.visit_bytes];
            let anc_slice =
                &src[anchor_idx * self.visit_bytes..(anchor_idx + 1) * self.visit_bytes];

            for g in 0..num_groups {
                let base = g * self.hadamard_group;
                for i in 0..self.hadamard_group {
                    let rv = fp8_e4m3_to_f32_finite(res_slice[base + i]);
                    let av = fp8_e4m3_to_f32_finite(anc_slice[base + i]);
                    group_buf[i] = (rv - av) * rht_sign(g, i);
                }

                // Orthogonal Walsh-Hadamard rotation spreads outlier spikes across the head.
                fwht_inplace(&mut group_buf);

                let max_abs = group_buf.iter().fold(0.0f32, |acc, &x| acc.max(x.abs()));
                if max_abs <= 1e-8 || !max_abs.is_finite() {
                    // Exact zero residual: emit scale = 0.0 and zero codes to avoid +0.5*scale bias.
                    scales.push(0.0f32);
                    packed.resize(packed.len() + self.hadamard_group / 4, 0u8);
                    continue;
                }

                // Initial uniform scale, followed by least-squares optimal alpha refinement.
                let mut scale = max_abs / 1.5;
                for _ in 0..2 {
                    let inv_scale = 1.0 / scale;
                    let mut num = 0.0f64;
                    let mut den = 0.0f64;
                    for (idx, &val) in group_buf.iter().enumerate() {
                        let q = ((val * inv_scale) + 1.5).round().clamp(0.0, 3.0) as u8;
                        q_buf[idx] = q;
                        let c = (q as f64) - 1.5;
                        num += (val as f64) * c;
                        den += c * c;
                    }
                    if den > 1e-12 && num > 1e-12 {
                        let alpha = (num / den) as f32;
                        if alpha.is_finite() && alpha > 1e-8 {
                            scale = alpha;
                        }
                    }
                }
                let inv_scale = 1.0 / scale;
                for (idx, &val) in group_buf.iter().enumerate() {
                    q_buf[idx] = ((val * inv_scale) + 1.5).round().clamp(0.0, 3.0) as u8;
                }
                scales.push(scale);

                for chunk in q_buf.as_chunks::<4>().0 {
                    let mut byte = 0u8;
                    for (bit_idx, &q) in chunk.iter().enumerate() {
                        byte |= (q & 0x03) << (bit_idx * 2);
                    }
                    packed.push(byte);
                }
            }

            out.extend_from_slice(&packed);
            for &s in &scales {
                out.extend_from_slice(&s.to_le_bytes());
            }
        }

        debug_assert_eq!(out.len(), self.residual_int2_page_bytes());
        out
    }

    /// Reconstructs a residual visit as `f32` values from a `LoopResidualInt2` page payload
    /// using OCP FP8 E4M3FN anchors and Rademacher-Hadamard INT2 residuals.
    pub fn dequantize_res2_visit_f32(
        &self,
        res2_payload: &[u8],
        pair_index: usize,
    ) -> Result<Vec<f32>> {
        if res2_payload.len() != self.residual_int2_page_bytes() {
            return Err(KvError::PayloadSizeMismatch {
                expected: self.residual_int2_page_bytes(),
                actual: res2_payload.len(),
            });
        }
        let &(_res_visit, anchor_visit) = self.residual_pairs.get(pair_index).ok_or_else(|| {
            KvError::Internal(format!("invalid residual pair index {pair_index}"))
        })?;
        let anchor_pos = self
            .anchor_visits
            .iter()
            .position(|&a| a == anchor_visit)
            .ok_or_else(|| KvError::Internal("anchor visit missing from layout".into()))?;
        let anchor_bytes =
            &res2_payload[anchor_pos * self.visit_bytes..(anchor_pos + 1) * self.visit_bytes];

        let packed_len = self.residual_packed_bytes_per_visit();
        let scale_len = self.residual_scale_bytes_per_visit();
        let pair_stride = packed_len + scale_len;
        let pair_offset = self.anchor_shared_page_bytes() + pair_index * pair_stride;

        let packed = &res2_payload[pair_offset..pair_offset + packed_len];
        let scale_bytes = &res2_payload[pair_offset + packed_len..pair_offset + pair_stride];

        let num_groups = self.visit_bytes / self.hadamard_group;
        let mut out = vec![0.0f32; self.visit_bytes];
        let mut group_buf = vec![0.0f32; self.hadamard_group];

        for g in 0..num_groups {
            let s_off = g * 4;
            let scale = f32::from_le_bytes([
                scale_bytes[s_off],
                scale_bytes[s_off + 1],
                scale_bytes[s_off + 2],
                scale_bytes[s_off + 3],
            ]);
            let base = g * self.hadamard_group;
            if scale == 0.0 || !scale.is_finite() {
                for i in 0..self.hadamard_group {
                    out[base + i] = fp8_e4m3_to_f32_finite(anchor_bytes[base + i]);
                }
                continue;
            }

            let p_base = (g * self.hadamard_group) / 4;
            for (c_idx, &b) in packed[p_base..p_base + self.hadamard_group / 4]
                .iter()
                .enumerate()
            {
                for k in 0..4 {
                    let q = ((b >> (k * 2)) & 0x03) as f32;
                    group_buf[c_idx * 4 + k] = (q - 1.5) * scale;
                }
            }

            // Normalized FWHT is involutory (H * H = I).
            fwht_inplace(&mut group_buf);

            for i in 0..self.hadamard_group {
                let anc = fp8_e4m3_to_f32_finite(anchor_bytes[base + i]);
                out[base + i] = anc + group_buf[i] * rht_sign(g, i);
            }
        }
        Ok(out)
    }

    /// Reconstructs a residual visit from a `LoopResidualInt2` page payload (re-encoded as FP8 E4M3FN bits in `i8`).
    pub fn dequantize_res2_visit(&self, res2_payload: &[u8], pair_index: usize) -> Result<Vec<i8>> {
        let vals = self.dequantize_res2_visit_f32(res2_payload, pair_index)?;
        Ok(vals.into_iter().map(|v| f32_to_fp8_e4m3(v) as i8).collect())
    }
}

/// Deterministic Rademacher sign (`±1.0`) for randomized Hadamard transform (RHT).
#[inline]
pub fn rht_sign(group: usize, idx: usize) -> f32 {
    let mut x = ((group as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
        ^ ((idx as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9))
        ^ 0x517c_c1b7_2722_0a95;
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    if (x & 1) == 0 {
        1.0
    } else {
        -1.0
    }
}

/// Decodes an OCP FP8 E4M3FN byte (`s=1, e=4 bias 7, m=3; 0x7F/0xFF = NaN`) to `f32`.
#[inline]
pub fn fp8_e4m3_to_f32(bits: u8) -> f32 {
    let sign = if (bits & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (bits >> 3) & 0x0f;
    let mant = bits & 0x07;
    if exp == 0x0f && mant == 0x07 {
        return f32::NAN;
    }
    if exp == 0 {
        // Subnormal: (-1)^s * 2^-6 * (mant / 8) = (-1)^s * mant * 2^-9
        sign * (mant as f32) * (1.0f32 / 512.0f32)
    } else {
        let exp_val = (exp as i32) - 7;
        let scale = if exp_val >= 0 {
            (1u32 << (exp_val as u32)) as f32
        } else {
            1.0f32 / ((1u32 << ((-exp_val) as u32)) as f32)
        };
        sign * scale * (1.0f32 + (mant as f32) * 0.125f32)
    }
}

#[inline]
fn fp8_e4m3_to_f32_finite(bits: u8) -> f32 {
    let v = fp8_e4m3_to_f32(bits);
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

/// Encodes an `f32` to OCP FP8 E4M3FN with exact round-to-nearest-ties-to-even (saturating finite).
pub fn f32_to_fp8_e4m3(val: f32) -> u8 {
    static MAG_LUT: OnceLock<[f32; 127]> = OnceLock::new();
    let lut = MAG_LUT.get_or_init(|| {
        let mut t = [0.0f32; 127];
        for (i, slot) in t.iter_mut().enumerate() {
            *slot = fp8_e4m3_to_f32(i as u8);
        }
        t
    });

    if val.is_nan() {
        return 0x7f;
    }
    let sign = if val.is_sign_negative() { 0x80u8 } else { 0u8 };
    let a = val.abs();
    if a == 0.0 {
        return sign;
    }
    if a >= 448.0 {
        return sign | 0x7e;
    }

    // Binary search for largest idx in 0..126 with lut[idx] <= a < lut[idx + 1].
    let mut lo = 0usize;
    let mut hi = 126usize;
    while lo + 1 < hi {
        let mid = (lo + hi) / 2;
        if lut[mid] <= a {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let d_lo = a - lut[lo];
    let d_hi = lut[hi] - a;
    let code = if d_lo < d_hi {
        lo as u8
    } else if d_hi < d_lo {
        hi as u8
    } else if (lo & 1) == 0 {
        lo as u8
    } else {
        hi as u8
    };
    sign | code
}

/// Normalized in-place Fast Walsh-Hadamard Transform (`H * H = I`).
pub fn fwht_inplace(v: &mut [f32]) {
    let n = v.len();
    debug_assert!(n.is_power_of_two());
    let mut h = 1usize;
    while h < n {
        let step = h * 2;
        for i in (0..n).step_by(step) {
            for j in i..(i + h) {
                let x = v[j];
                let y = v[j + h];
                v[j] = x + y;
                v[j + h] = x - y;
            }
        }
        h = step;
    }
    let inv_sqrt_n = (n as f32).sqrt().recip();
    for x in v.iter_mut() {
        *x *= inv_sqrt_n;
    }
}

// ============================================================================
// Tier 2: Pinned Host RAM Pool (`RamTierPool`)
// ============================================================================

/// Opaque handle to a slot inside [`RamTierPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct RamSlotId(pub u32);

enum RamBacking {
    Pinned(PinnedBuf),
    Heap(Vec<u8>),
}

impl RamBacking {
    fn as_slice(&self) -> &[u8] {
        match self {
            RamBacking::Pinned(buf) => buf.as_slice(),
            RamBacking::Heap(vec) => vec.as_slice(),
        }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        match self {
            RamBacking::Pinned(buf) => buf.as_mut_slice(),
            RamBacking::Heap(vec) => vec.as_mut_slice(),
        }
    }

    fn is_pinned(&self) -> bool {
        matches!(self, RamBacking::Pinned(_))
    }
}

#[derive(Debug, Clone, Copy)]
struct RamSlotMeta {
    page_id: PageId,
    byte_len: usize,
    encoding: PageEncoding,
    checksum: u64,
}

/// Host RAM tier pool backed by `barbatos_cuda_sys::PinnedBuf` (with automatic `Vec<u8>` fallback
/// in CPU-only test environments).
pub struct RamTierPool {
    backing: RamBacking,
    slot_stride: usize,
    capacity: usize,
    free_slots: Vec<u32>,
    occupied: HashMap<RamSlotId, RamSlotMeta>,
    used_bytes: u64,
}

impl std::fmt::Debug for RamTierPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RamTierPool")
            .field("is_pinned", &self.is_pinned())
            .field("slot_stride", &self.slot_stride)
            .field("capacity", &self.capacity)
            .field("used_slots", &self.occupied.len())
            .field("used_bytes", &self.used_bytes)
            .finish()
    }
}

impl RamTierPool {
    /// Allocates a RAM tier pool. When `prefer_pinned` is true, attempts `PinnedBuf::alloc`
    /// and transparently falls back to a heap `Vec<u8>` if CUDA pinned memory is unavailable.
    pub fn new(max_pages: usize, max_page_bytes: usize, prefer_pinned: bool) -> Result<Self> {
        if max_pages > u32::MAX as usize {
            return Err(KvError::InvalidConfig(format!(
                "RamTierPool max_pages ({max_pages}) exceeds u32::MAX"
            )));
        }
        let slot_stride = checked_align_up(max_page_bytes.max(1), NVME_ALIGNMENT)?;
        let total_bytes = max_pages
            .checked_mul(slot_stride)
            .ok_or_else(|| KvError::InvalidConfig("RamTierPool total bytes overflow".into()))?;

        let backing = if prefer_pinned && total_bytes > 0 {
            match PinnedBuf::alloc(total_bytes) {
                Ok(mut pinned) => {
                    pinned.as_mut_slice().fill(0);
                    RamBacking::Pinned(pinned)
                }
                Err(err) => {
                    warn!(
                        error = %err,
                        bytes = total_bytes,
                        "PinnedBuf::alloc unavailable; falling back to heap Vec<u8> for RamTierPool"
                    );
                    RamBacking::Heap(vec![0u8; total_bytes])
                }
            }
        } else {
            RamBacking::Heap(vec![0u8; total_bytes])
        };

        let mut free_slots: Vec<u32> = (0..max_pages as u32).rev().collect();
        free_slots.shrink_to_fit();

        Ok(Self {
            backing,
            slot_stride,
            capacity: max_pages,
            free_slots,
            occupied: HashMap::with_capacity(max_pages),
            used_bytes: 0,
        })
    }

    /// Strict constructor requiring real CUDA page-locked host memory (`PinnedBuf`).
    pub fn new_pinned(max_pages: usize, max_page_bytes: usize) -> Result<Self> {
        if max_pages > u32::MAX as usize {
            return Err(KvError::InvalidConfig(format!(
                "RamTierPool max_pages ({max_pages}) exceeds u32::MAX"
            )));
        }
        let slot_stride = checked_align_up(max_page_bytes.max(1), NVME_ALIGNMENT)?;
        let total_bytes = max_pages
            .checked_mul(slot_stride)
            .ok_or_else(|| KvError::InvalidConfig("RamTierPool total bytes overflow".into()))?;
        let mut pinned = PinnedBuf::alloc(total_bytes.max(NVME_ALIGNMENT))?;
        pinned.as_mut_slice().fill(0);
        let free_slots: Vec<u32> = (0..max_pages as u32).rev().collect();
        Ok(Self {
            backing: RamBacking::Pinned(pinned),
            slot_stride,
            capacity: max_pages,
            free_slots,
            occupied: HashMap::with_capacity(max_pages),
            used_bytes: 0,
        })
    }

    /// Explicit heap-backed pool for deterministic CPU unit tests.
    pub fn new_heap(max_pages: usize, max_page_bytes: usize) -> Result<Self> {
        Self::new(max_pages, max_page_bytes, false)
    }

    pub fn is_pinned(&self) -> bool {
        self.backing.is_pinned()
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn slot_stride(&self) -> usize {
        self.slot_stride
    }

    pub fn used_slots(&self) -> usize {
        self.occupied.len()
    }

    pub fn free_slots(&self) -> usize {
        self.free_slots.len()
    }

    pub fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    /// Allocates a RAM slot, copies `data` into it, and returns `(RamSlotId, checksum)`.
    pub fn write_page(
        &mut self,
        page_id: PageId,
        encoding: PageEncoding,
        data: &[u8],
    ) -> Result<(RamSlotId, u64)> {
        if data.len() > self.slot_stride {
            return Err(KvError::PayloadSizeMismatch {
                expected: self.slot_stride,
                actual: data.len(),
            });
        }
        let raw_slot = self.free_slots.pop().ok_or(KvError::OutOfRamPages)?;
        let slot = RamSlotId(raw_slot);
        let offset = (raw_slot as usize) * self.slot_stride;
        self.backing.as_mut_slice()[offset..offset + data.len()].copy_from_slice(data);

        let checksum = page_checksum(data);
        self.occupied.insert(
            slot,
            RamSlotMeta {
                page_id,
                byte_len: data.len(),
                encoding,
                checksum,
            },
        );
        self.used_bytes += data.len() as u64;
        Ok((slot, checksum))
    }

    /// Overwrites an already-allocated RAM slot in place (used during in-tier compaction).
    pub fn overwrite_slot(
        &mut self,
        slot: RamSlotId,
        encoding: PageEncoding,
        data: &[u8],
    ) -> Result<u64> {
        if data.len() > self.slot_stride {
            return Err(KvError::PayloadSizeMismatch {
                expected: self.slot_stride,
                actual: data.len(),
            });
        }
        let meta = self
            .occupied
            .get_mut(&slot)
            .ok_or_else(|| KvError::Internal(format!("RAM slot {:?} not allocated", slot)))?;
        let offset = (slot.0 as usize) * self.slot_stride;
        self.backing.as_mut_slice()[offset..offset + data.len()].copy_from_slice(data);

        let checksum = page_checksum(data);
        self.used_bytes = self.used_bytes - meta.byte_len as u64 + data.len() as u64;
        meta.byte_len = data.len();
        meta.encoding = encoding;
        meta.checksum = checksum;
        Ok(checksum)
    }

    /// Reads and verifies the payload stored in `slot`.
    pub fn read_page(&self, slot: RamSlotId) -> Result<Vec<u8>> {
        let meta = self
            .occupied
            .get(&slot)
            .ok_or_else(|| KvError::Internal(format!("RAM slot {:?} not allocated", slot)))?;
        let offset = (slot.0 as usize) * self.slot_stride;
        let slice = &self.backing.as_slice()[offset..offset + meta.byte_len];
        let actual = page_checksum(slice);
        if actual != meta.checksum {
            return Err(KvError::ChecksumMismatch {
                page_id: meta.page_id,
                expected: meta.checksum,
                actual,
            });
        }
        Ok(slice.to_vec())
    }

    /// Borrows the verified contiguous byte slice of `slot` (zero-copy for H2D CUDA DMA).
    pub fn verified_slice(&self, slot: RamSlotId) -> Result<&[u8]> {
        let meta = self
            .occupied
            .get(&slot)
            .ok_or_else(|| KvError::Internal(format!("RAM slot {:?} not allocated", slot)))?;
        let offset = (slot.0 as usize) * self.slot_stride;
        let slice = &self.backing.as_slice()[offset..offset + meta.byte_len];
        let actual = page_checksum(slice);
        if actual != meta.checksum {
            return Err(KvError::ChecksumMismatch {
                page_id: meta.page_id,
                expected: meta.checksum,
                actual,
            });
        }
        Ok(slice)
    }

    /// Releases `slot` back to the free list.
    pub fn free_slot(&mut self, slot: RamSlotId) -> Result<()> {
        let meta = self
            .occupied
            .remove(&slot)
            .ok_or_else(|| KvError::Internal(format!("double-free of RAM slot {:?}", slot)))?;
        self.used_bytes -= meta.byte_len as u64;
        self.free_slots.push(slot.0);
        Ok(())
    }
}

// ============================================================================
// Tier 3: 4 KiB-Aligned Disk Slab Store (`NvmeSlabStore`)
// ============================================================================

/// Opaque handle to a 4 KiB-aligned slab slot inside [`NvmeSlabStore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct NvmeSlabId(pub u32);

const SLAB_MAGIC: [u8; 8] = *b"BARBSLB1";
const SLAB_VERSION: u32 = 1;
const SLAB_HEADER_BYTES: usize = 64;

#[derive(Debug, Clone, Copy)]
struct NvmeSlabMeta {
    page_id: PageId,
    byte_len: usize,
    encoding: PageEncoding,
    checksum: u64,
}

/// Real 4 KiB-aligned NVMe slab file store using positional I/O (`FileExt::read_exact_at` /
/// `write_all_at`), free-list slab recycling, and header + payload CRC32/FNV-1a verification.
pub struct NvmeSlabStore {
    path: PathBuf,
    file: File,
    slab_stride: usize,
    max_payload_bytes: usize,
    capacity: usize,
    next_fresh_slab: u32,
    free_slabs: Vec<u32>,
    occupied: HashMap<NvmeSlabId, NvmeSlabMeta>,
    used_bytes: u64,
    remove_on_drop: bool,
}

impl std::fmt::Debug for NvmeSlabStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NvmeSlabStore")
            .field("path", &self.path)
            .field("slab_stride", &self.slab_stride)
            .field("capacity", &self.capacity)
            .field("used_slabs", &self.occupied.len())
            .field("recycled_free_slabs", &self.free_slabs.len())
            .field("used_bytes", &self.used_bytes)
            .finish()
    }
}

impl NvmeSlabStore {
    /// Opens or creates a 4 KiB-aligned NVMe slab file at `path`.
    pub fn open(
        path: impl Into<PathBuf>,
        max_slabs: usize,
        max_page_bytes: usize,
        remove_on_drop: bool,
    ) -> Result<Self> {
        if max_slabs > u32::MAX as usize {
            return Err(KvError::InvalidConfig(format!(
                "NvmeSlabStore max_slabs ({max_slabs}) exceeds u32::MAX"
            )));
        }
        if max_page_bytes > u32::MAX as usize {
            return Err(KvError::InvalidConfig(format!(
                "NvmeSlabStore max_page_bytes ({max_page_bytes}) exceeds u32::MAX"
            )));
        }
        let header_plus_payload = SLAB_HEADER_BYTES
            .checked_add(max_page_bytes.max(1))
            .ok_or_else(|| KvError::InvalidConfig("NvmeSlabStore slab size overflow".into()))?;
        let slab_stride = checked_align_up(header_plus_payload, NVME_ALIGNMENT)?;
        debug_assert_eq!(slab_stride % NVME_ALIGNMENT, 0);

        let path = path.into();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let file = open_slab_file(&path)?;

        Ok(Self {
            path,
            file,
            slab_stride,
            max_payload_bytes: max_page_bytes,
            capacity: max_slabs,
            next_fresh_slab: 0,
            free_slabs: Vec::new(),
            occupied: HashMap::new(),
            used_bytes: 0,
            remove_on_drop,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn slab_stride(&self) -> usize {
        self.slab_stride
    }

    pub fn slab_offset(&self, slab: NvmeSlabId) -> u64 {
        (slab.0 as u64) * (self.slab_stride as u64)
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn used_slabs(&self) -> usize {
        self.occupied.len()
    }

    pub fn free_slabs(&self) -> usize {
        self.capacity - self.occupied.len()
    }

    pub fn recycled_free_slabs(&self) -> usize {
        self.free_slabs.len()
    }

    pub fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    pub fn sync_data(&self) -> Result<()> {
        self.file.sync_data()?;
        Ok(())
    }

    /// Allocates a slab (preferring recycled free-list slabs) and writes a 4 KiB-aligned
    /// header + payload block to disk.
    pub fn write_page(
        &mut self,
        page_id: PageId,
        encoding: PageEncoding,
        data: &[u8],
    ) -> Result<(NvmeSlabId, u64)> {
        if data.len() > self.max_payload_bytes || data.len() > u32::MAX as usize {
            return Err(KvError::PayloadSizeMismatch {
                expected: self.max_payload_bytes.min(u32::MAX as usize),
                actual: data.len(),
            });
        }

        let (raw_slab, was_fresh) = if let Some(recycled) = self.free_slabs.pop() {
            (recycled, false)
        } else if (self.next_fresh_slab as usize) < self.capacity {
            let id = self.next_fresh_slab;
            self.next_fresh_slab += 1;
            (id, true)
        } else {
            return Err(KvError::OutOfNvmeSlabs);
        };

        let slab = NvmeSlabId(raw_slab);
        let payload_checksum = match self.write_slab_raw(slab, page_id, encoding, data) {
            Ok(crc) => crc,
            Err(err) => {
                if was_fresh && self.next_fresh_slab == raw_slab + 1 {
                    self.next_fresh_slab -= 1;
                } else {
                    self.free_slabs.push(raw_slab);
                }
                return Err(err);
            }
        };

        self.occupied.insert(
            slab,
            NvmeSlabMeta {
                page_id,
                byte_len: data.len(),
                encoding,
                checksum: payload_checksum,
            },
        );
        self.used_bytes += data.len() as u64;
        Ok((slab, payload_checksum))
    }

    /// Overwrites an occupied slab in place (e.g. after in-tier compaction).
    pub fn overwrite_slab(
        &mut self,
        slab: NvmeSlabId,
        encoding: PageEncoding,
        data: &[u8],
    ) -> Result<u64> {
        if data.len() > self.max_payload_bytes || data.len() > u32::MAX as usize {
            return Err(KvError::PayloadSizeMismatch {
                expected: self.max_payload_bytes.min(u32::MAX as usize),
                actual: data.len(),
            });
        }
        let page_id = self
            .occupied
            .get(&slab)
            .ok_or_else(|| KvError::Internal(format!("NVMe slab {:?} not allocated", slab)))?
            .page_id;

        let payload_checksum = self.write_slab_raw(slab, page_id, encoding, data)?;
        let meta = self.occupied.get_mut(&slab).expect("validated slab");
        self.used_bytes = self.used_bytes - meta.byte_len as u64 + data.len() as u64;
        meta.byte_len = data.len();
        meta.encoding = encoding;
        meta.checksum = payload_checksum;
        Ok(payload_checksum)
    }

    fn write_slab_raw(
        &self,
        slab: NvmeSlabId,
        page_id: PageId,
        encoding: PageEncoding,
        data: &[u8],
    ) -> Result<u64> {
        let payload_len_u32 =
            u32::try_from(data.len()).map_err(|_| KvError::PayloadSizeMismatch {
                expected: u32::MAX as usize,
                actual: data.len(),
            })?;
        let payload_checksum = page_checksum(data);
        let total_len = SLAB_HEADER_BYTES
            .checked_add(data.len())
            .ok_or_else(|| KvError::Internal("NVMe slab length overflow".into()))?;
        let aligned_len = checked_align_up(total_len, NVME_ALIGNMENT)?;
        let mut buf = vec![0u8; aligned_len];

        // Header layout (64 bytes, little-endian):
        //  [0..8]   magic ("BARBSLB1")
        //  [8..12]  version (u32)
        //  [12]     encoding (u8)
        //  [13..16] reserved pad
        //  [16..20] page_id (u32)
        //  [20..24] payload_len (u32)
        //  [24..32] payload_checksum (u64)
        //  [32..40] header_checksum (u64 over bytes 0..32)
        //  [40..64] reserved zero
        buf[0..8].copy_from_slice(&SLAB_MAGIC);
        buf[8..12].copy_from_slice(&SLAB_VERSION.to_le_bytes());
        buf[12] = encoding.as_u8();
        buf[16..20].copy_from_slice(&page_id.as_u32().to_le_bytes());
        buf[20..24].copy_from_slice(&payload_len_u32.to_le_bytes());
        buf[24..32].copy_from_slice(&payload_checksum.to_le_bytes());
        let header_checksum = page_checksum(&buf[0..32]);
        buf[32..40].copy_from_slice(&header_checksum.to_le_bytes());

        buf[SLAB_HEADER_BYTES..SLAB_HEADER_BYTES + data.len()].copy_from_slice(data);

        let offset = self.slab_offset(slab);
        debug_assert_eq!(offset % NVME_ALIGNMENT as u64, 0);
        debug_assert_eq!(buf.len() % NVME_ALIGNMENT, 0);
        file_write_all_at(&self.file, &buf, offset)?;
        Ok(payload_checksum)
    }

    /// Reads and verifies a slab from disk using 4 KiB-aligned positional I/O.
    pub fn read_page(&self, slab: NvmeSlabId) -> Result<Vec<u8>> {
        let meta = self
            .occupied
            .get(&slab)
            .ok_or_else(|| KvError::Internal(format!("NVMe slab {:?} not allocated", slab)))?;

        let aligned_len = align_up(SLAB_HEADER_BYTES + meta.byte_len, NVME_ALIGNMENT);
        let mut buf = vec![0u8; aligned_len];
        let offset = self.slab_offset(slab);
        debug_assert_eq!(offset % NVME_ALIGNMENT as u64, 0);
        file_read_exact_at(&self.file, &mut buf, offset)?;

        // Validate header magic, version, header checksum, metadata, and payload checksum.
        if buf[0..8] != SLAB_MAGIC {
            return Err(KvError::ChecksumMismatch {
                page_id: meta.page_id,
                expected: meta.checksum,
                actual: 0,
            });
        }
        let version = u32::from_le_bytes(buf[8..12].try_into().unwrap());
        if version != SLAB_VERSION {
            return Err(KvError::Internal(format!(
                "unsupported NVMe slab version {version}"
            )));
        }
        let stored_hdr_crc = u64::from_le_bytes(buf[32..40].try_into().unwrap());
        let actual_hdr_crc = page_checksum(&buf[0..32]);
        if stored_hdr_crc != actual_hdr_crc {
            return Err(KvError::ChecksumMismatch {
                page_id: meta.page_id,
                expected: stored_hdr_crc,
                actual: actual_hdr_crc,
            });
        }

        let stored_page_id = PageId(u32::from_le_bytes(buf[16..20].try_into().unwrap()));
        let stored_len = u32::from_le_bytes(buf[20..24].try_into().unwrap()) as usize;
        let stored_payload_crc = u64::from_le_bytes(buf[24..32].try_into().unwrap());
        let stored_encoding = PageEncoding::from_u8(buf[12]);

        if stored_page_id != meta.page_id
            || stored_len != meta.byte_len
            || stored_encoding != Some(meta.encoding)
            || stored_payload_crc != meta.checksum
        {
            return Err(KvError::ChecksumMismatch {
                page_id: meta.page_id,
                expected: meta.checksum,
                actual: stored_payload_crc,
            });
        }

        let payload = &buf[SLAB_HEADER_BYTES..SLAB_HEADER_BYTES + stored_len];
        let actual_payload_crc = page_checksum(payload);
        if actual_payload_crc != meta.checksum {
            return Err(KvError::ChecksumMismatch {
                page_id: meta.page_id,
                expected: meta.checksum,
                actual: actual_payload_crc,
            });
        }

        Ok(payload.to_vec())
    }

    /// Releases `slab` back to the free-list for immediate recycling.
    pub fn free_slab(&mut self, slab: NvmeSlabId) -> Result<()> {
        let meta = self
            .occupied
            .remove(&slab)
            .ok_or_else(|| KvError::Internal(format!("double-free of NVMe slab {:?}", slab)))?;
        self.used_bytes -= meta.byte_len as u64;
        self.free_slabs.push(slab.0);
        Ok(())
    }
}

impl Drop for NvmeSlabStore {
    fn drop(&mut self) {
        if self.remove_on_drop {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

// ============================================================================
// Tier 1: GPU VRAM Backend (Simulated CPU Pool + Real CUDA `DeviceBuf` Pool)
// ============================================================================

/// Contiguous GPU VRAM page pool backed either by real `barbatos_cuda_sys::DeviceBuf`
/// or by an exact byte-level CPU simulation for tests and fuzzing.
pub enum GpuTierBackend {
    Simulated(SimulatedGpuPool),
    ExternalMetaOnly(ExternalMetaGpuPool),
    Cuda(CudaGpuPool),
}

impl std::fmt::Debug for GpuTierBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GpuTierBackend::Simulated(p) => f.debug_tuple("Simulated").field(p).finish(),
            GpuTierBackend::ExternalMetaOnly(p) => {
                f.debug_tuple("ExternalMetaOnly").field(p).finish()
            }
            GpuTierBackend::Cuda(p) => f.debug_tuple("Cuda").field(p).finish(),
        }
    }
}

#[derive(Debug)]
pub struct ExternalMetaGpuPool {
    capacity: usize,
    page_stride: usize,
    free_slots: Vec<u32>,
    occupied_lens: Vec<Option<usize>>,
    /// Queued `(src_slot, dst_slot, byte_len)` D2D clones for external GPU arenas (fixes partial-page CoW).
    pending_d2d_clones: Vec<(u32, u32, usize)>,
}

#[derive(Debug)]
pub struct SimulatedGpuPool {
    capacity: usize,
    page_stride: usize,
    free_slots: Vec<u32>,
    slots: Vec<Option<Vec<u8>>>,
}

pub struct CudaGpuPool {
    capacity: usize,
    page_stride: usize,
    free_slots: Vec<u32>,
    occupied_lens: Vec<Option<usize>>,
    device_buf: DeviceBuf,
    stream: CudaStream,
}

impl std::fmt::Debug for CudaGpuPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaGpuPool")
            .field("capacity", &self.capacity)
            .field("page_stride", &self.page_stride)
            .field("free_slots", &self.free_slots.len())
            .field("device_addr", &self.device_buf.device_addr())
            .finish()
    }
}

impl GpuTierBackend {
    pub fn new_simulated(max_pages: usize, max_page_bytes: usize) -> Self {
        let free_slots = (0..max_pages as u32).rev().collect();
        GpuTierBackend::Simulated(SimulatedGpuPool {
            capacity: max_pages,
            page_stride: max_page_bytes,
            free_slots,
            slots: vec![None; max_pages],
        })
    }

    /// Zero-CPU-allocation metadata-only GPU slot tracker for when real CUDA VRAM is owned externally
    /// (e.g. `PagedKvArenaGpu` in `BarbatosEngine`), eliminating per-token simulated RAM writes & checksums!
    pub fn new_external_meta(max_pages: usize, max_page_bytes: usize) -> Self {
        let free_slots = (0..max_pages as u32).rev().collect();
        GpuTierBackend::ExternalMetaOnly(ExternalMetaGpuPool {
            capacity: max_pages,
            page_stride: max_page_bytes,
            free_slots,
            occupied_lens: vec![None; max_pages],
            pending_d2d_clones: Vec::new(),
        })
    }

    pub fn new_cuda(max_pages: usize, max_page_bytes: usize) -> Result<Self> {
        let total_bytes = max_pages
            .checked_mul(max_page_bytes)
            .ok_or_else(|| KvError::InvalidConfig("CUDA GPU KV pool size overflow".into()))?;
        let mut device_buf = DeviceBuf::alloc(total_bytes.max(NVME_ALIGNMENT))?;
        let stream = CudaStream::new()?;
        device_buf.zero_async(&stream)?;
        stream.sync()?;

        let free_slots = (0..max_pages as u32).rev().collect();
        Ok(GpuTierBackend::Cuda(CudaGpuPool {
            capacity: max_pages,
            page_stride: max_page_bytes,
            free_slots,
            occupied_lens: vec![None; max_pages],
            device_buf,
            stream,
        }))
    }

    pub fn is_cuda(&self) -> bool {
        matches!(self, GpuTierBackend::Cuda(_))
    }

    pub fn is_external_meta(&self) -> bool {
        matches!(self, GpuTierBackend::ExternalMetaOnly(_))
    }

    /// Drain queued `(src_slot, dst_slot, byte_len)` partial-page CoW D2D copies for external GPU arenas.
    pub fn drain_pending_d2d_clones(&mut self) -> Vec<(u32, u32, usize)> {
        match self {
            GpuTierBackend::ExternalMetaOnly(e) => std::mem::take(&mut e.pending_d2d_clones),
            _ => Vec::new(),
        }
    }

    /// Returns the base CUDA device pointer of the contiguous VRAM KV pool (or `None` in simulated mode).
    pub fn device_base_addr(&self) -> Option<u64> {
        match self {
            GpuTierBackend::Simulated(_) | GpuTierBackend::ExternalMetaOnly(_) => None,
            GpuTierBackend::Cuda(c) => Some(c.device_buf.device_addr()),
        }
    }

    pub fn capacity(&self) -> usize {
        match self {
            GpuTierBackend::Simulated(s) => s.capacity,
            GpuTierBackend::ExternalMetaOnly(e) => e.capacity,
            GpuTierBackend::Cuda(c) => c.capacity,
        }
    }

    pub fn page_stride(&self) -> usize {
        match self {
            GpuTierBackend::Simulated(s) => s.page_stride,
            GpuTierBackend::ExternalMetaOnly(e) => e.page_stride,
            GpuTierBackend::Cuda(c) => c.page_stride,
        }
    }

    pub fn free_slots(&self) -> usize {
        match self {
            GpuTierBackend::Simulated(s) => s.free_slots.len(),
            GpuTierBackend::ExternalMetaOnly(e) => e.free_slots.len(),
            GpuTierBackend::Cuda(c) => c.free_slots.len(),
        }
    }

    pub fn alloc_zeroed(&mut self, byte_len: usize) -> Result<u32> {
        match self {
            GpuTierBackend::Simulated(s) => {
                if byte_len > s.page_stride {
                    return Err(KvError::PayloadSizeMismatch {
                        expected: s.page_stride,
                        actual: byte_len,
                    });
                }
                let slot = s.free_slots.pop().ok_or(KvError::OutOfGpuPages {
                    requested: 1,
                    available: 0,
                })?;
                s.slots[slot as usize] = Some(vec![0u8; byte_len]);
                Ok(slot)
            }
            GpuTierBackend::ExternalMetaOnly(e) => {
                if byte_len > e.page_stride {
                    return Err(KvError::PayloadSizeMismatch {
                        expected: e.page_stride,
                        actual: byte_len,
                    });
                }
                let slot = e.free_slots.pop().ok_or(KvError::OutOfGpuPages {
                    requested: 1,
                    available: 0,
                })?;
                e.occupied_lens[slot as usize] = Some(byte_len);
                Ok(slot)
            }
            GpuTierBackend::Cuda(c) => {
                if byte_len > c.page_stride {
                    return Err(KvError::PayloadSizeMismatch {
                        expected: c.page_stride,
                        actual: byte_len,
                    });
                }
                let slot = c.free_slots.pop().ok_or(KvError::OutOfGpuPages {
                    requested: 1,
                    available: 0,
                })?;
                let offset = (slot as usize) * c.page_stride;
                let res: std::result::Result<(), barbatos_cuda_sys::CudaError> = (|| {
                    unsafe {
                        let dst = (c.device_buf.as_mut_ptr() as *mut u8).add(offset)
                            as *mut std::ffi::c_void;
                        barbatos_cuda_sys::check(
                            barbatos_cuda_sys::ffi::barbatos_cuda_memset_async(
                                dst,
                                0,
                                byte_len,
                                c.stream.raw(),
                            ),
                        )?;
                    }
                    c.stream.sync()?;
                    Ok(())
                })(
                );
                if let Err(err) = res {
                    c.free_slots.push(slot);
                    return Err(err.into());
                }
                c.occupied_lens[slot as usize] = Some(byte_len);
                Ok(slot)
            }
        }
    }

    pub fn alloc_with_payload(&mut self, data: &[u8]) -> Result<u32> {
        let slot = self.alloc_zeroed(data.len())?;
        if let Err(err) = self.write_slot(slot, data) {
            let _ = self.free_slot(slot);
            return Err(err);
        }
        Ok(slot)
    }

    pub fn write_slot(&mut self, slot: u32, data: &[u8]) -> Result<()> {
        match self {
            GpuTierBackend::Simulated(s) => {
                if data.len() > s.page_stride {
                    return Err(KvError::PayloadSizeMismatch {
                        expected: s.page_stride,
                        actual: data.len(),
                    });
                }
                let entry = s
                    .slots
                    .get_mut(slot as usize)
                    .and_then(|o| o.as_mut())
                    .ok_or_else(|| KvError::Internal(format!("GPU slot {slot} not allocated")))?;
                entry.resize(data.len(), 0);
                entry.copy_from_slice(data);
                Ok(())
            }
            GpuTierBackend::ExternalMetaOnly(e) => {
                if data.len() > e.page_stride {
                    return Err(KvError::PayloadSizeMismatch {
                        expected: e.page_stride,
                        actual: data.len(),
                    });
                }
                if e.occupied_lens
                    .get(slot as usize)
                    .and_then(|o| *o)
                    .is_none()
                {
                    return Err(KvError::Internal(format!("GPU slot {slot} not allocated")));
                }
                e.occupied_lens[slot as usize] = Some(data.len());
                Ok(())
            }
            GpuTierBackend::Cuda(c) => {
                if data.len() > c.page_stride {
                    return Err(KvError::PayloadSizeMismatch {
                        expected: c.page_stride,
                        actual: data.len(),
                    });
                }
                if c.occupied_lens
                    .get(slot as usize)
                    .and_then(|o| *o)
                    .is_none()
                {
                    return Err(KvError::Internal(format!(
                        "CUDA GPU slot {slot} not allocated"
                    )));
                }
                let offset = (slot as usize) * c.page_stride;
                unsafe {
                    let dst =
                        (c.device_buf.as_mut_ptr() as *mut u8).add(offset) as *mut std::ffi::c_void;
                    barbatos_cuda_sys::check(
                        barbatos_cuda_sys::ffi::barbatos_cuda_memcpy_h2d_async(
                            dst,
                            data.as_ptr() as *const std::ffi::c_void,
                            data.len(),
                            c.stream.raw(),
                        ),
                    )?;
                }
                c.stream.sync()?;
                c.occupied_lens[slot as usize] = Some(data.len());
                Ok(())
            }
        }
    }

    pub fn read_slot(&self, slot: u32) -> Result<Vec<u8>> {
        match self {
            GpuTierBackend::Simulated(s) => {
                let entry = s
                    .slots
                    .get(slot as usize)
                    .and_then(|o| o.as_ref())
                    .ok_or_else(|| KvError::Internal(format!("GPU slot {slot} not allocated")))?;
                Ok(entry.clone())
            }
            GpuTierBackend::ExternalMetaOnly(e) => {
                let len = e
                    .occupied_lens
                    .get(slot as usize)
                    .and_then(|o| *o)
                    .ok_or_else(|| KvError::Internal(format!("GPU slot {slot} not allocated")))?;
                Ok(vec![0u8; len])
            }
            GpuTierBackend::Cuda(c) => {
                let len = c
                    .occupied_lens
                    .get(slot as usize)
                    .and_then(|o| *o)
                    .ok_or_else(|| {
                        KvError::Internal(format!("CUDA GPU slot {slot} not allocated"))
                    })?;
                let mut out = vec![0u8; len];
                let offset = (slot as usize) * c.page_stride;
                unsafe {
                    let src =
                        (c.device_buf.as_ptr() as *const u8).add(offset) as *const std::ffi::c_void;
                    barbatos_cuda_sys::check(
                        barbatos_cuda_sys::ffi::barbatos_cuda_memcpy_d2h_async(
                            out.as_mut_ptr() as *mut std::ffi::c_void,
                            src,
                            len,
                            c.stream.raw(),
                        ),
                    )?;
                }
                c.stream.sync()?;
                Ok(out)
            }
        }
    }

    /// Performs a device-to-device copy from `src_slot` into a newly allocated GPU slot (for CoW splits).
    pub fn clone_slot_d2d(&mut self, src_slot: u32) -> Result<u32> {
        match self {
            GpuTierBackend::Simulated(s) => {
                let data = s
                    .slots
                    .get(src_slot as usize)
                    .and_then(|o| o.as_ref())
                    .ok_or_else(|| KvError::Internal(format!("GPU slot {src_slot} not allocated")))?
                    .clone();
                let dst_slot = s.free_slots.pop().ok_or(KvError::OutOfGpuPages {
                    requested: 1,
                    available: 0,
                })?;
                s.slots[dst_slot as usize] = Some(data);
                Ok(dst_slot)
            }
            GpuTierBackend::ExternalMetaOnly(e) => {
                let len = e
                    .occupied_lens
                    .get(src_slot as usize)
                    .and_then(|o| *o)
                    .ok_or_else(|| {
                        KvError::Internal(format!("GPU slot {src_slot} not allocated"))
                    })?;
                let dst_slot = e.free_slots.pop().ok_or(KvError::OutOfGpuPages {
                    requested: 1,
                    available: 0,
                })?;
                e.occupied_lens[dst_slot as usize] = Some(len);
                e.pending_d2d_clones.push((src_slot, dst_slot, len));
                Ok(dst_slot)
            }
            GpuTierBackend::Cuda(c) => {
                let len = c
                    .occupied_lens
                    .get(src_slot as usize)
                    .and_then(|o| *o)
                    .ok_or_else(|| {
                        KvError::Internal(format!("CUDA GPU slot {src_slot} not allocated"))
                    })?;
                let dst_slot = c.free_slots.pop().ok_or(KvError::OutOfGpuPages {
                    requested: 1,
                    available: 0,
                })?;
                let src_off = (src_slot as usize) * c.page_stride;
                let dst_off = (dst_slot as usize) * c.page_stride;
                let res: std::result::Result<(), barbatos_cuda_sys::CudaError> = (|| {
                    unsafe {
                        let src = (c.device_buf.as_ptr() as *const u8).add(src_off)
                            as *const std::ffi::c_void;
                        let dst = (c.device_buf.as_mut_ptr() as *mut u8).add(dst_off)
                            as *mut std::ffi::c_void;
                        barbatos_cuda_sys::check(
                            barbatos_cuda_sys::ffi::barbatos_cuda_memcpy_d2d_async(
                                dst,
                                src,
                                len,
                                c.stream.raw(),
                            ),
                        )?;
                    }
                    c.stream.sync()?;
                    Ok(())
                })(
                );
                if let Err(err) = res {
                    c.free_slots.push(dst_slot);
                    return Err(err.into());
                }
                c.occupied_lens[dst_slot as usize] = Some(len);
                Ok(dst_slot)
            }
        }
    }

    /// Stamps deterministic token-derived bytes into a simulated GPU slot at `token_pos`
    /// so every token appended produces verifiable, unique KV page contents.
    pub fn stamp_simulated_token(
        &mut self,
        slot: u32,
        token_pos: usize,
        page_tokens: usize,
        token: u32,
        overlay_id: u64,
    ) -> Result<Option<u64>> {
        match self {
            GpuTierBackend::Simulated(s) => {
                let buf = s
                    .slots
                    .get_mut(slot as usize)
                    .and_then(|o| o.as_mut())
                    .ok_or_else(|| KvError::Internal(format!("GPU slot {slot} not allocated")))?;
                if !buf.is_empty() && token_pos < page_tokens {
                    let bytes_per_tok = (buf.len() / page_tokens).max(1);
                    let start = (token_pos * bytes_per_tok).min(buf.len());
                    let end = (start + bytes_per_tok).min(buf.len());
                    let mut state = (token as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                        ^ overlay_id.rotate_left(13)
                        ^ (token_pos as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    for b in &mut buf[start..end] {
                        state = state
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        // Keep values in a mild signed range so residual tests are clean.
                        *b = ((state >> 56) as i8 / 2) as u8;
                    }
                }
                Ok(Some(page_checksum(buf)))
            }
            GpuTierBackend::Cuda(_) | GpuTierBackend::ExternalMetaOnly(_) => Ok(None),
        }
    }

    pub fn free_slot(&mut self, slot: u32) -> Result<()> {
        match self {
            GpuTierBackend::Simulated(s) => {
                let entry = s
                    .slots
                    .get_mut(slot as usize)
                    .ok_or_else(|| KvError::Internal(format!("GPU slot {slot} out of range")))?;
                if entry.take().is_none() {
                    return Err(KvError::Internal(format!("double-free of GPU slot {slot}")));
                }
                s.free_slots.push(slot);
                Ok(())
            }
            GpuTierBackend::ExternalMetaOnly(e) => {
                let entry = e
                    .occupied_lens
                    .get_mut(slot as usize)
                    .ok_or_else(|| KvError::Internal(format!("GPU slot {slot} out of range")))?;
                if entry.take().is_none() {
                    return Err(KvError::Internal(format!("double-free of GPU slot {slot}")));
                }
                e.free_slots.push(slot);
                Ok(())
            }
            GpuTierBackend::Cuda(c) => {
                let entry = c.occupied_lens.get_mut(slot as usize).ok_or_else(|| {
                    KvError::Internal(format!("CUDA GPU slot {slot} out of range"))
                })?;
                if entry.take().is_none() {
                    return Err(KvError::Internal(format!(
                        "double-free of CUDA GPU slot {slot}"
                    )));
                }
                c.free_slots.push(slot);
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn unique_tmp_path(tag: &str) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "barbatos_kv_test_{}_{}_{}.slab",
            std::process::id(),
            tag,
            id
        ))
    }

    #[test]
    fn inkling2_mini_compaction_sizes_and_hadamard_roundtrip() {
        let layout = CompactionLayout::inkling2_mini();
        assert_eq!(layout.fp8_page_bytes(), 256 * 1024);
        assert_eq!(layout.residual_int2_page_bytes(), 164 * 1024);
        assert_eq!(layout.anchor_shared_page_bytes(), 128 * 1024);

        // Build a synthetic OCP FP8 E4M3FN page where pass 0/1 are close to pass 2 anchors (small residuals).
        let mut fp8 = vec![0u8; layout.fp8_page_bytes()];
        for v in [0usize, 5, 6, 7] {
            let base = v * layout.visit_bytes;
            for i in 0..layout.visit_bytes {
                let val = (((i * 7 + v * 13) % 80) as f32 - 40.0) * 0.25;
                fp8[base + i] = f32_to_fp8_e4m3(val);
            }
        }
        // Residual visits = anchor + small delta in [-0.5, 0.5]
        for &(res_v, anc_v) in &layout.residual_pairs {
            let r_base = res_v * layout.visit_bytes;
            let a_base = anc_v * layout.visit_bytes;
            for i in 0..layout.visit_bytes {
                let anc = fp8_e4m3_to_f32(fp8[a_base + i]);
                let delta = (((i % 5) as f32) - 2.0) * 0.25;
                fp8[r_base + i] = f32_to_fp8_e4m3(anc + delta);
            }
        }

        let res2 = layout
            .compact_payload(&fp8, PageEncoding::Fp8Exact, PageEncoding::LoopResidualInt2)
            .unwrap();
        assert_eq!(res2.len(), 164 * 1024);

        // Verify Rademacher-Hadamard INT2 reconstruction stays tightly accurate in real FP8 E4M3FN domain.
        let recon_f32 = layout.dequantize_res2_visit_f32(&res2, 0).unwrap();
        let orig_base = layout.residual_pairs[0].0 * layout.visit_bytes;
        let mut abs_err_sum = 0.0f64;
        for i in 0..layout.visit_bytes {
            let orig = fp8_e4m3_to_f32(fp8[orig_base + i]);
            abs_err_sum += (orig - recon_f32[i]).abs() as f64;
        }
        let mae = abs_err_sum / layout.visit_bytes as f64;
        assert!(mae < 0.35, "expected low Hadamard INT2 MAE, got {mae}");

        // Compact further to LoopAnchorShared (128 KiB) and verify anchors are bit-exact.
        let shared = layout
            .compact_payload(
                &res2,
                PageEncoding::LoopResidualInt2,
                PageEncoding::LoopAnchorShared,
            )
            .unwrap();
        assert_eq!(shared.len(), 128 * 1024);

        let direct_shared = layout
            .compact_payload(&fp8, PageEncoding::Fp8Exact, PageEncoding::LoopAnchorShared)
            .unwrap();
        assert_eq!(shared, direct_shared);

        // Reverse compaction must fail.
        assert!(matches!(
            layout.compact_payload(
                &shared,
                PageEncoding::LoopAnchorShared,
                PageEncoding::Fp8Exact
            ),
            Err(KvError::InvalidCompaction { .. })
        ));
    }

    #[test]
    fn zero_residual_compaction_reconstructs_exact_without_bias() {
        let layout = CompactionLayout::custom_inkling_scaled(256, 64).unwrap();
        let mut fp8 = vec![0u8; layout.fp8_page_bytes()];
        for v in [0usize, 5, 6, 7] {
            let base = v * layout.visit_bytes;
            for i in 0..layout.visit_bytes {
                fp8[base + i] = f32_to_fp8_e4m3(((i % 17) as f32 - 8.0) * 0.5);
            }
        }
        // Make residual visits identical to their anchors (exact zero residual).
        for &(res_v, anc_v) in &layout.residual_pairs {
            let r_base = res_v * layout.visit_bytes;
            let a_base = anc_v * layout.visit_bytes;
            let anc_copy = fp8[a_base..a_base + layout.visit_bytes].to_vec();
            fp8[r_base..r_base + layout.visit_bytes].copy_from_slice(&anc_copy);
        }

        let res2 = layout
            .compact_payload(&fp8, PageEncoding::Fp8Exact, PageEncoding::LoopResidualInt2)
            .unwrap();
        for pair_idx in 0..layout.residual_pairs.len() {
            let recon = layout.dequantize_res2_visit_f32(&res2, pair_idx).unwrap();
            let anc_v = layout.residual_pairs[pair_idx].1;
            let a_base = anc_v * layout.visit_bytes;
            for i in 0..layout.visit_bytes {
                let expected = fp8_e4m3_to_f32(fp8[a_base + i]);
                assert_eq!(
                    recon[i], expected,
                    "zero residual corrupted element {i} in pair {pair_idx}"
                );
            }
        }
    }

    #[test]
    fn fp8_e4m3_roundtrip_special_and_normal_values() {
        assert_eq!(fp8_e4m3_to_f32(0x00), 0.0);
        assert_eq!(fp8_e4m3_to_f32(0x38), 1.0);
        assert_eq!(fp8_e4m3_to_f32(0xb8), -1.0);
        assert_eq!(fp8_e4m3_to_f32(0x7e), 448.0);
        assert_eq!(fp8_e4m3_to_f32(0xfe), -448.0);
        assert!(fp8_e4m3_to_f32(0x7f).is_nan());
        assert!(fp8_e4m3_to_f32(0xff).is_nan());
        for bits in 0u8..=255 {
            if (bits & 0x7f) == 0x7f {
                continue;
            }
            let f = fp8_e4m3_to_f32(bits);
            let rt = f32_to_fp8_e4m3(f);
            assert_eq!(
                rt, bits,
                "FP8 E4M3FN roundtrip failed for {bits:#04x} ({f})"
            );
        }
    }

    #[test]
    fn ram_pool_roundtrip_and_free_list() {
        let mut pool = RamTierPool::new_heap(4, 4096).unwrap();
        assert!(!pool.is_pinned());
        assert_eq!(pool.free_slots(), 4);

        let payload: Vec<u8> = (0..4096).map(|i| (i * 37 % 251) as u8).collect();
        let (s0, crc) = pool
            .write_page(PageId(1), PageEncoding::Fp8Exact, &payload)
            .unwrap();
        assert_eq!(crc, page_checksum(&payload));
        assert_eq!(pool.read_page(s0).unwrap(), payload);
        assert_eq!(pool.used_slots(), 1);
        assert_eq!(pool.used_bytes(), 4096);

        pool.free_slot(s0).unwrap();
        assert_eq!(pool.used_slots(), 0);
        assert_eq!(pool.used_bytes(), 0);
        assert_eq!(pool.free_slots(), 4);
    }

    #[test]
    fn nvme_slab_store_aligned_roundtrip_recycling_and_corruption_detection() {
        let path = unique_tmp_path("nvme_integrity");
        let mut store = NvmeSlabStore::open(&path, 8, 8192, true).unwrap();
        assert_eq!(store.slab_stride() % NVME_ALIGNMENT, 0);

        let p1: Vec<u8> = (0..8192).map(|i| ((i * 19 + 3) & 0xff) as u8).collect();
        let p2: Vec<u8> = (0..4096).map(|i| ((i * 53 + 11) & 0xff) as u8).collect();

        let (slab0, _) = store
            .write_page(PageId(10), PageEncoding::Fp8Exact, &p1)
            .unwrap();
        let (slab1, _) = store
            .write_page(PageId(11), PageEncoding::LoopAnchorShared, &p2)
            .unwrap();
        assert_eq!(store.slab_offset(slab0) % NVME_ALIGNMENT as u64, 0);
        assert_eq!(store.slab_offset(slab1) % NVME_ALIGNMENT as u64, 0);

        assert_eq!(store.read_page(slab0).unwrap(), p1);
        assert_eq!(store.read_page(slab1).unwrap(), p2);

        // Free slab0 and verify immediate free-list recycling on next write.
        store.free_slab(slab0).unwrap();
        assert_eq!(store.recycled_free_slabs(), 1);
        let (slab_reused, _) = store
            .write_page(PageId(12), PageEncoding::LoopResidualInt2, &p2)
            .unwrap();
        assert_eq!(
            slab_reused, slab0,
            "freed slab should be recycled immediately"
        );
        assert_eq!(store.read_page(slab_reused).unwrap(), p2);

        // Corrupt a single payload byte on disk and assert ChecksumMismatch is caught.
        let corrupt_offset = store.slab_offset(slab1) + SLAB_HEADER_BYTES as u64 + 123;
        let mut byte = [0u8; 1];
        file_read_exact_at(&store.file, &mut byte, corrupt_offset).unwrap();
        byte[0] ^= 0x80;
        file_write_all_at(&store.file, &byte, corrupt_offset).unwrap();

        assert!(matches!(
            store.read_page(slab1),
            Err(KvError::ChecksumMismatch {
                page_id: PageId(11),
                ..
            })
        ));
    }
}
