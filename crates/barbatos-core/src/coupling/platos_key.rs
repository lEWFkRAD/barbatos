//! Level 3 (Gated Research Track): Semi-Orthogonal Partial-Isometry Plato's Key Bridge
//! (`2304 <-> 2048`) with Diversity-Preserving Zero-Init Injection Gate + Version-Pinned `.pkey`
//! Binary Format + Blackwell GPU Runtime.
//!
//! Trained strictly offline via closed-form Orthogonal Procrustes on shared-vocabulary subspaces
//! and version-pinned paired journals (`RequestJournalEntry`), never via online weight mutation:
//!   `W_{A->B} in R^{d_B x d_A}` is a semi-orthogonal partial isometry:
//!     `W_{A->B} W_{A->B}^T = I_{min(d_A, d_B)}` (for `d_B <= d_A`, else `W^T W = I`),
//!     `W_{B->A} = W_{A->B}^T`
//!   `g(h, h_tilde) = g_max * sigmoid(gate_logit + b_g) * max(0, 1 - lambda_div * max(0, cos(h, h_tilde))^2)`
//!   `h_out = h + g(h, h_tilde) * h_tilde`
//!
//! Binary `.pkey` layout (little-endian):
//!   [0..8]     magic = b"PKEY0001"
//!   [8..12]    dim_a: u32
//!   [12..16]   dim_b: u32
//!   [16..20]   g_max: f32
//!   [20..24]   bias_g: f32
//!   [24..28]   lambda_div: f32
//!   [28..32]   flags: u32 (bit 0 = BF16 weights on disk, else FP32)
//!   [32..96]   pack_sha256_a: [u8; 64] (ASCII hex, zero-padded)
//!   [96..160]  pack_sha256_b: [u8; 64] (ASCII hex, zero-padded)
//!   [160..]    w_a_to_b[dim_b * dim_a] (f32 or bf16), w_b_to_a[dim_a * dim_b] (f32 or bf16)
//!   [last 32]  SHA-256 digest of all preceding bytes

use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

use anyhow::{anyhow, bail, Result};
use barbatos_cuda_sys::{check, ffi, CudaStream, DeviceBuf, PinnedBuf};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const PKEY_MAGIC: &[u8; 8] = b"PKEY0001";
pub const PKEY_FLAG_BF16: u32 = 1;

#[inline]
fn f32_to_bf16_bits(v: f32) -> u16 {
    if v.is_nan() {
        return 0x7FC0;
    }
    let bits = v.to_bits();
    let round_bias = 0x7FFF + ((bits >> 16) & 1);
    ((bits.wrapping_add(round_bias)) >> 16) as u16
}

#[inline]
fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlatosKeyBridge {
    pub dim_a: usize, // 2304 (Inkling 2 Mini)
    pub dim_b: usize, // 2048 (Qwen4-35B-A3B)
    /// Row-major semi-orthogonal partial isometry `W_{A->B}` (`[dim_b, dim_a]`, `W W^T = I_{min(d_A, d_B)}`)
    pub w_a_to_b: Vec<f32>,
    /// Row-major semi-orthogonal partial isometry `W_{B->A} = W_{A->B}^T` (`[dim_a, dim_b]`)
    pub w_b_to_a: Vec<f32>,
    pub g_max: f32,
    pub bias_g: f32,
    pub lambda_div: f32,
    pub pack_sha256_a: String,
    pub pack_sha256_b: String,
}

impl PlatosKeyBridge {
    /// Construct a zero-init identity-safe semi-orthogonal partial-isometry bridge
    /// (truncated identity `I_{min(d_A, d_B)}`, satisfying `W W^T = I_{min(d_A, d_B)}`).
    pub fn identity_init(dim_a: usize, dim_b: usize, sha_a: String, sha_b: String) -> Self {
        let mut w_a_to_b = vec![0.0f32; dim_b * dim_a];
        let mut w_b_to_a = vec![0.0f32; dim_a * dim_b];
        let m = dim_a.min(dim_b);
        for i in 0..m {
            w_a_to_b[i * dim_a + i] = 1.0;
            w_b_to_a[i * dim_b + i] = 1.0;
        }
        Self {
            dim_a,
            dim_b,
            w_a_to_b,
            w_b_to_a,
            g_max: 0.25,
            bias_g: -6.0,
            lambda_div: 0.75,
            pack_sha256_a: sha_a,
            pack_sha256_b: sha_b,
        }
    }

    pub fn project_a_to_b(&self, h_a: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.dim_b];
        for r in 0..self.dim_b {
            let row = &self.w_a_to_b[r * self.dim_a..(r + 1) * self.dim_a];
            let mut acc = 0.0f32;
            for c in 0..self.dim_a {
                acc += row[c] * h_a[c];
            }
            out[r] = acc;
        }
        out
    }

    pub fn project_b_to_a(&self, h_b: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.dim_a];
        for r in 0..self.dim_a {
            let row = &self.w_b_to_a[r * self.dim_b..(r + 1) * self.dim_b];
            let mut acc = 0.0f32;
            for c in 0..self.dim_b {
                acc += row[c] * h_b[c];
            }
            out[r] = acc;
        }
        out
    }

    /// Compute diversity-preserving injection gate scalar `g` and inject `h_inout += g * peer_proj`.
    pub fn inject_cpu(&self, h_inout: &mut [f32], peer_proj: &[f32], gate_logit: f32) -> f32 {
        self.inject_cpu_with_rms_match(h_inout, peer_proj, gate_logit, false)
    }

    /// Diversity-preserving gated residual injection on CPU with optional RMS norm matching
    /// (`rms_match = true` rescales `peer_proj` to match `h_inout`'s RMS norm before adding `g * peer`).
    pub fn inject_cpu_with_rms_match(
        &self,
        h_inout: &mut [f32],
        peer_proj: &[f32],
        gate_logit: f32,
        rms_match: bool,
    ) -> f32 {
        if !gate_logit.is_finite() {
            return 0.0;
        }
        let n = h_inout.len().min(peer_proj.len());
        if n == 0 {
            return 0.0;
        }
        let mut dot = 0.0f64;
        let mut nh = 0.0f64;
        let mut np = 0.0f64;
        for i in 0..n {
            let hv = h_inout[i] as f64;
            let pv = peer_proj[i] as f64;
            if !hv.is_finite() || !pv.is_finite() {
                return 0.0;
            }
            dot += hv * pv;
            nh += hv * hv;
            np += pv * pv;
        }
        let cos_sim = (dot / (nh * np).max(1e-12).sqrt()) as f32;
        if !cos_sim.is_finite() {
            return 0.0;
        }
        // Anti-aligned / contradictory peer vectors (cos < 0) must NOT be injected,
        // while orthogonal complementary vectors (cos == 0) retain full injection weight!
        if cos_sim < -1e-4 {
            return 0.0;
        }
        let pos_cos = cos_sim.max(0.0);
        let div_damp = (1.0 - self.lambda_div * pos_cos * pos_cos).max(0.0);
        let sig = 1.0 / (1.0 + (-(gate_logit + self.bias_g)).exp());
        let g = self.g_max * sig * div_damp;
        let scale = if rms_match {
            if np > 1e-12 {
                (nh / np).sqrt() as f32
            } else {
                0.0
            }
        } else {
            1.0
        };
        let eff_g = g * scale;
        for i in 0..n {
            h_inout[i] += eff_g * peer_proj[i];
        }
        g
    }

    /// Project Motor A state `h_a[dim_a]` into Motor B's space and inject into `h_b_inout[dim_b]`
    /// with optional RMS norm matching (`rms_match`).
    pub fn inject_a_into_b(
        &self,
        h_b_inout: &mut [f32],
        h_a: &[f32],
        gate_logit: f32,
        rms_match: bool,
    ) -> f32 {
        let proj = self.project_a_to_b(h_a);
        self.inject_cpu_with_rms_match(h_b_inout, &proj, gate_logit, rms_match)
    }

    /// Project Motor B state `h_b[dim_b]` into Motor A's space and inject into `h_a_inout[dim_a]`
    /// with optional RMS norm matching (`rms_match`).
    pub fn inject_b_into_a(
        &self,
        h_a_inout: &mut [f32],
        h_b: &[f32],
        gate_logit: f32,
        rms_match: bool,
    ) -> f32 {
        let proj = self.project_b_to_a(h_b);
        self.inject_cpu_with_rms_match(h_a_inout, &proj, gate_logit, rms_match)
    }

    /// Save bridge to version-pinned `.pkey` binary format with SHA-256 integrity trailer.
    pub fn save_file(&self, path: &Path, use_bf16: bool) -> Result<()> {
        if self.dim_a == 0 || self.dim_b == 0 {
            bail!("PlatosKeyBridge dimensions must be > 0");
        }
        if !self.g_max.is_finite() || self.g_max < 0.0 {
            bail!(
                "PlatosKeyBridge g_max must be finite and >= 0, got {}",
                self.g_max
            );
        }
        if !self.bias_g.is_finite() {
            bail!("PlatosKeyBridge bias_g must be finite, got {}", self.bias_g);
        }
        if !self.lambda_div.is_finite() || self.lambda_div < 0.0 {
            bail!(
                "PlatosKeyBridge lambda_div must be finite and >= 0, got {}",
                self.lambda_div
            );
        }
        let n_elems = self
            .dim_a
            .checked_mul(self.dim_b)
            .ok_or_else(|| anyhow!("PlatosKeyBridge dim overflow"))?;
        if self.w_a_to_b.len() != n_elems || self.w_b_to_a.len() != n_elems {
            bail!("PlatosKeyBridge weight dimensions mismatch");
        }
        let mut buf = Vec::with_capacity(
            160 + 32 + (self.w_a_to_b.len() + self.w_b_to_a.len()) * if use_bf16 { 2 } else { 4 },
        );
        buf.extend_from_slice(PKEY_MAGIC);
        buf.extend_from_slice(&(self.dim_a as u32).to_le_bytes());
        buf.extend_from_slice(&(self.dim_b as u32).to_le_bytes());
        buf.extend_from_slice(&self.g_max.to_le_bytes());
        buf.extend_from_slice(&self.bias_g.to_le_bytes());
        buf.extend_from_slice(&self.lambda_div.to_le_bytes());
        let flags: u32 = if use_bf16 { PKEY_FLAG_BF16 } else { 0 };
        buf.extend_from_slice(&flags.to_le_bytes());

        let mut sha_a = [0u8; 64];
        let a_bytes = self.pack_sha256_a.as_bytes();
        sha_a[..a_bytes.len().min(64)].copy_from_slice(&a_bytes[..a_bytes.len().min(64)]);
        buf.extend_from_slice(&sha_a);

        let mut sha_b = [0u8; 64];
        let b_bytes = self.pack_sha256_b.as_bytes();
        sha_b[..b_bytes.len().min(64)].copy_from_slice(&b_bytes[..b_bytes.len().min(64)]);
        buf.extend_from_slice(&sha_b);

        if use_bf16 {
            for &v in &self.w_a_to_b {
                buf.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
            }
            for &v in &self.w_b_to_a {
                buf.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
            }
        } else {
            for &v in &self.w_a_to_b {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            for &v in &self.w_b_to_a {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }

        let digest = Sha256::digest(&buf);
        buf.extend_from_slice(&digest);

        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let mut f = File::create(path)?;
        f.write_all(&buf)?;
        Ok(())
    }

    /// Load a `.pkey` file, verifying SHA-256 integrity, header invariants, and optional pack SHA-256 pinning.
    pub fn load_file(
        path: &Path,
        expected_sha_a: Option<&str>,
        expected_sha_b: Option<&str>,
    ) -> Result<Self> {
        let mut raw = Vec::new();
        File::open(path)?.read_to_end(&mut raw)?;
        if raw.len() < 160 + 32 {
            bail!(
                "{} is too small to be a valid .pkey file ({} bytes)",
                path.display(),
                raw.len()
            );
        }
        let payload = &raw[..raw.len() - 32];
        let footer = &raw[raw.len() - 32..];
        let computed = Sha256::digest(payload);
        if computed.as_slice() != footer {
            bail!("{} failed SHA-256 integrity check", path.display());
        }
        if &payload[0..8] != PKEY_MAGIC {
            bail!(
                "{} has invalid magic header (expected PKEY0001)",
                path.display()
            );
        }
        let rd_u32 =
            |off: usize| -> u32 { u32::from_le_bytes(payload[off..off + 4].try_into().unwrap()) };
        let rd_f32 =
            |off: usize| -> f32 { f32::from_le_bytes(payload[off..off + 4].try_into().unwrap()) };
        let dim_a = rd_u32(8) as usize;
        let dim_b = rd_u32(12) as usize;
        let g_max = rd_f32(16);
        let bias_g = rd_f32(20);
        let lambda_div = rd_f32(24);
        let flags = rd_u32(28);

        if dim_a == 0 || dim_b == 0 {
            bail!(
                "{} has invalid zero dimensions: dim_a={dim_a}, dim_b={dim_b}",
                path.display()
            );
        }
        if !g_max.is_finite() || g_max < 0.0 {
            bail!(
                "{} has invalid g_max={g_max} (must be finite and >= 0)",
                path.display()
            );
        }
        if !bias_g.is_finite() {
            bail!("{} has non-finite bias_g={bias_g}", path.display());
        }
        if !lambda_div.is_finite() || lambda_div < 0.0 {
            bail!(
                "{} has invalid lambda_div={lambda_div} (must be finite and >= 0)",
                path.display()
            );
        }

        let parse_sha = |slice: &[u8]| -> String {
            let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
            String::from_utf8_lossy(&slice[..end]).to_string()
        };
        let pack_sha256_a = parse_sha(&payload[32..96]);
        let pack_sha256_b = parse_sha(&payload[96..160]);

        // Strict pack SHA pinning: when a non-empty expected SHA is provided, the file's SHA must
        // match it exactly (an empty SHA in the `.pkey` header is rejected, never bypassed!).
        if let Some(exp_a) = expected_sha_a {
            if !exp_a.is_empty() && pack_sha256_a != exp_a {
                bail!("Plato's Key pack_sha256_a mismatch: file has '{pack_sha256_a}', live pack has '{exp_a}'");
            }
        }
        if let Some(exp_b) = expected_sha_b {
            if !exp_b.is_empty() && pack_sha256_b != exp_b {
                bail!("Plato's Key pack_sha256_b mismatch: file has '{pack_sha256_b}', live pack has '{exp_b}'");
            }
        }

        let n_elems = dim_a
            .checked_mul(dim_b)
            .ok_or_else(|| anyhow!("dim overflow"))?;
        let use_bf16 = (flags & PKEY_FLAG_BF16) != 0;
        let elem_bytes: usize = if use_bf16 { 2 } else { 4 };
        let expected_data_bytes = n_elems
            .checked_mul(2)
            .and_then(|x| x.checked_mul(elem_bytes))
            .ok_or_else(|| anyhow!("weight payload byte-size overflow"))?;
        let data = &payload[160..];
        if data.len() != expected_data_bytes {
            bail!(
                "{} weight payload size mismatch: got {}, expected {}",
                path.display(),
                data.len(),
                expected_data_bytes
            );
        }

        let mut w_a_to_b = Vec::with_capacity(n_elems);
        let mut w_b_to_a = Vec::with_capacity(n_elems);
        let split = n_elems
            .checked_mul(elem_bytes)
            .ok_or_else(|| anyhow!("weight split overflow"))?;
        if use_bf16 {
            for ch in data[..split].as_chunks::<2>().0 {
                w_a_to_b.push(bf16_bits_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
            }
            for ch in data[split..].as_chunks::<2>().0 {
                w_b_to_a.push(bf16_bits_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
            }
        } else {
            for ch in data[..split].as_chunks::<4>().0 {
                w_a_to_b.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
            }
            for ch in data[split..].as_chunks::<4>().0 {
                w_b_to_a.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
            }
        }

        Ok(Self {
            dim_a,
            dim_b,
            w_a_to_b,
            w_b_to_a,
            g_max,
            bias_g,
            lambda_div,
            pack_sha256_a,
            pack_sha256_b,
        })
    }
}

/// GPU-resident Plato's Key Bridge (`~18.9 MiB` VRAM in BF16 for `2304 <-> 2048`).
pub struct PlatosKeyGpu {
    pub dim_a: usize,
    pub dim_b: usize,
    pub g_max: f32,
    pub bias_g: f32,
    pub lambda_div: f32,
    pub pack_sha256_a: String,
    pub pack_sha256_b: String,
    w_a_to_b_bf16: DeviceBuf,
    w_b_to_a_bf16: DeviceBuf,
    scratch_proj: DeviceBuf,
    scratch_gate: DeviceBuf,
    pinned_gate: PinnedBuf,
}

impl PlatosKeyGpu {
    pub fn upload(bridge: &PlatosKeyBridge, stream: &CudaStream) -> Result<Self> {
        if bridge.dim_a == 0 || bridge.dim_b == 0 {
            bail!("PlatosKeyGpu requires non-zero dimensions");
        }
        let a2b_u16: Vec<u16> = bridge
            .w_a_to_b
            .iter()
            .map(|&v| f32_to_bf16_bits(v))
            .collect();
        let b2a_u16: Vec<u16> = bridge
            .w_b_to_a
            .iter()
            .map(|&v| f32_to_bf16_bits(v))
            .collect();
        let mut w_a_to_b_bf16 = DeviceBuf::alloc(a2b_u16.len() * 2)?;
        let mut w_b_to_a_bf16 = DeviceBuf::alloc(b2a_u16.len() * 2)?;
        let a2b_bytes =
            unsafe { std::slice::from_raw_parts(a2b_u16.as_ptr() as *const u8, a2b_u16.len() * 2) };
        let b2a_bytes =
            unsafe { std::slice::from_raw_parts(b2a_u16.as_ptr() as *const u8, b2a_u16.len() * 2) };
        w_a_to_b_bf16.copy_from_host_async(a2b_bytes, stream)?;
        w_b_to_a_bf16.copy_from_host_async(b2a_bytes, stream)?;
        let max_dim = bridge.dim_a.max(bridge.dim_b);
        let scratch_proj = DeviceBuf::alloc(max_dim * 4)?;
        let scratch_gate = DeviceBuf::alloc(4)?;
        let pinned_gate = PinnedBuf::alloc(4)?;
        stream.sync()?;
        Ok(Self {
            dim_a: bridge.dim_a,
            dim_b: bridge.dim_b,
            g_max: bridge.g_max,
            bias_g: bridge.bias_g,
            lambda_div: bridge.lambda_div,
            pack_sha256_a: bridge.pack_sha256_a.clone(),
            pack_sha256_b: bridge.pack_sha256_b.clone(),
            w_a_to_b_bf16,
            w_b_to_a_bf16,
            scratch_proj,
            scratch_gate,
            pinned_gate,
        })
    }

    pub fn vram_bytes(&self) -> usize {
        self.w_a_to_b_bf16.bytes()
            + self.w_b_to_a_bf16.bytes()
            + self.scratch_proj.bytes()
            + self.scratch_gate.bytes()
    }

    /// Project a single row `h_a[dim_a]` into Motor B's space (`dim_b`) and apply diversity-preserving
    /// gated residual injection into `h_b_inout[dim_b]` on GPU.
    pub fn inject_a_into_b_gpu(
        &mut self,
        h_b_inout: &mut DeviceBuf,
        h_a_in: &DeviceBuf,
        gate_logit: f32,
        stream: &CudaStream,
    ) -> Result<()> {
        if !gate_logit.is_finite() {
            bail!("inject_a_into_b_gpu: gate_logit must be finite, got {gate_logit}");
        }
        let req_a = self
            .dim_a
            .checked_mul(4)
            .ok_or_else(|| anyhow!("dim_a byte size overflow"))?;
        let req_b = self
            .dim_b
            .checked_mul(4)
            .ok_or_else(|| anyhow!("dim_b byte size overflow"))?;
        if h_a_in.bytes() < req_a {
            bail!(
                "inject_a_into_b_gpu: h_a_in too small ({} bytes < required {})",
                h_a_in.bytes(),
                req_a
            );
        }
        if h_b_inout.bytes() < req_b {
            bail!(
                "inject_a_into_b_gpu: h_b_inout too small ({} bytes < required {})",
                h_b_inout.bytes(),
                req_b
            );
        }
        let st = stream.raw();
        self.pinned_gate.as_mut_slice()[..4].copy_from_slice(&gate_logit.to_le_bytes());
        self.scratch_gate
            .copy_from_host_async(self.pinned_gate.as_slice(), stream)?;
        // Complete the 4-byte pinned H2D transfer before launching kernels so `pinned_gate` can
        // never be overwritten or dropped while DMA is still in flight.
        stream.sync()?;
        check(unsafe {
            ffi::barbatos_bf16_gemm_f32(
                self.w_a_to_b_bf16.as_ptr() as *const u16,
                h_a_in.as_ptr() as *const f32,
                self.scratch_proj.as_mut_ptr() as *mut f32,
                1,
                self.dim_b as i32,
                self.dim_a as i32,
                st,
            )
        })?;
        check(unsafe {
            ffi::barbatos_platos_key_inject_f32(
                h_b_inout.as_mut_ptr() as *mut f32,
                self.scratch_proj.as_ptr() as *const f32,
                self.scratch_gate.as_ptr() as *const f32,
                1,
                self.dim_b as i32,
                self.g_max,
                self.bias_g,
                self.lambda_div,
                st,
            )
        })?;
        Ok(())
    }

    /// Project a single row `h_b[dim_b]` into Motor A's space (`dim_a`) and apply diversity-preserving
    /// gated residual injection into `h_a_inout[dim_a]` on GPU.
    pub fn inject_b_into_a_gpu(
        &mut self,
        h_a_inout: &mut DeviceBuf,
        h_b_in: &DeviceBuf,
        gate_logit: f32,
        stream: &CudaStream,
    ) -> Result<()> {
        if !gate_logit.is_finite() {
            bail!("inject_b_into_a_gpu: gate_logit must be finite, got {gate_logit}");
        }
        let req_a = self
            .dim_a
            .checked_mul(4)
            .ok_or_else(|| anyhow!("dim_a byte size overflow"))?;
        let req_b = self
            .dim_b
            .checked_mul(4)
            .ok_or_else(|| anyhow!("dim_b byte size overflow"))?;
        if h_b_in.bytes() < req_b {
            bail!(
                "inject_b_into_a_gpu: h_b_in too small ({} bytes < required {})",
                h_b_in.bytes(),
                req_b
            );
        }
        if h_a_inout.bytes() < req_a {
            bail!(
                "inject_b_into_a_gpu: h_a_inout too small ({} bytes < required {})",
                h_a_inout.bytes(),
                req_a
            );
        }
        let st = stream.raw();
        self.pinned_gate.as_mut_slice()[..4].copy_from_slice(&gate_logit.to_le_bytes());
        self.scratch_gate
            .copy_from_host_async(self.pinned_gate.as_slice(), stream)?;
        stream.sync()?;
        check(unsafe {
            ffi::barbatos_bf16_gemm_f32(
                self.w_b_to_a_bf16.as_ptr() as *const u16,
                h_b_in.as_ptr() as *const f32,
                self.scratch_proj.as_mut_ptr() as *mut f32,
                1,
                self.dim_a as i32,
                self.dim_b as i32,
                st,
            )
        })?;
        check(unsafe {
            ffi::barbatos_platos_key_inject_f32(
                h_a_inout.as_mut_ptr() as *mut f32,
                self.scratch_proj.as_ptr() as *const f32,
                self.scratch_gate.as_ptr() as *const f32,
                1,
                self.dim_a as i32,
                self.g_max,
                self.bias_g,
                self.lambda_div,
                st,
            )
        })?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_init_is_near_identity_and_diversity_damps_redundant_agreement() {
        let br = PlatosKeyBridge::identity_init(16, 12, "shaA".into(), "shaB".into());
        let mut h_agree = vec![1.0f32; 12];
        let peer_same = vec![1.0f32; 12];
        let g_init = br.inject_cpu(&mut h_agree, &peer_same, 0.0);
        assert!(g_init < 0.001, "expected near-zero init gate, got {g_init}");

        // With active gate_logit=8.0, orthogonal complementary peer gets 4x stronger gate than identical peer!
        let mut h1 = vec![1.0f32, 0.0, 0.0, 0.0];
        let mut h2 = vec![1.0f32, 0.0, 0.0, 0.0];
        let p_same = vec![1.0f32, 0.0, 0.0, 0.0];
        let p_orth = vec![0.0f32, 1.0, 0.0, 0.0];
        let g_same = br.inject_cpu(&mut h1, &p_same, 8.0);
        let g_orth = br.inject_cpu(&mut h2, &p_orth, 8.0);
        assert!(g_orth > g_same * 3.5, "g_orth={g_orth} vs g_same={g_same}");

        // Anti-aligned peer (cos = -1.0) MUST be gated to 0.0 so it never cancels h!
        let mut h3 = vec![1.0f32, 0.0, 0.0, 0.0];
        let p_opp = vec![-1.0f32, 0.0, 0.0, 0.0];
        let g_opp = br.inject_cpu(&mut h3, &p_opp, 8.0);
        assert_eq!(
            g_opp, 0.0,
            "anti-aligned peer should be blocked, got g_opp={g_opp}"
        );
        assert_eq!(h3, vec![1.0f32, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn pkey_binary_roundtrip_sha_pinning_and_corruption_detection() {
        let br = PlatosKeyBridge::identity_init(64, 32, "aabbcc11".into(), "ddeeff22".into());
        let tmp = std::env::temp_dir().join("barbatos_test_platos_key.pkey");
        br.save_file(&tmp, true).expect("save bf16 pkey");

        let loaded = PlatosKeyBridge::load_file(&tmp, Some("aabbcc11"), Some("ddeeff22"))
            .expect("load pinned pkey");
        assert_eq!(loaded.dim_a, 64);
        assert_eq!(loaded.dim_b, 32);
        assert_eq!(loaded.w_a_to_b[0], 1.0);
        assert_eq!(loaded.w_b_to_a[0], 1.0);

        // Wrong pack SHA must be rejected!
        assert!(PlatosKeyBridge::load_file(&tmp, Some("WRONG_SHA"), Some("ddeeff22")).is_err());

        // Bit-flip corruption must fail SHA-256 integrity check!
        let mut bytes = std::fs::read(&tmp).unwrap();
        bytes[170] ^= 0x55;
        std::fs::write(&tmp, &bytes).unwrap();
        assert!(PlatosKeyBridge::load_file(&tmp, None, None).is_err());
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn platos_key_gpu_matches_cpu_on_blackwell() {
        let stream = match CudaStream::new() {
            Ok(s) => s,
            Err(_) => return,
        };
        let br = PlatosKeyBridge::identity_init(64, 32, "shaA".into(), "shaB".into());
        let mut gpu = PlatosKeyGpu::upload(&br, &stream).expect("upload PlatosKeyGpu");

        let h_a: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.13).sin()).collect();
        let h_b0: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.27).cos()).collect();
        let mut h_b_cpu = h_b0.clone();
        let proj_cpu = br.project_a_to_b(&h_a);
        let _ = br.inject_cpu(&mut h_b_cpu, &proj_cpu, 7.5);

        let mut d_ha = DeviceBuf::alloc(64 * 4).unwrap();
        let mut d_hb = DeviceBuf::alloc(32 * 4).unwrap();
        d_ha.copy_from_host_async(
            unsafe { std::slice::from_raw_parts(h_a.as_ptr() as *const u8, 64 * 4) },
            &stream,
        )
        .unwrap();
        d_hb.copy_from_host_async(
            unsafe { std::slice::from_raw_parts(h_b0.as_ptr() as *const u8, 32 * 4) },
            &stream,
        )
        .unwrap();

        gpu.inject_a_into_b_gpu(&mut d_hb, &d_ha, 7.5, &stream)
            .unwrap();
        let mut h_b_gpu = vec![0.0f32; 32];
        d_hb.copy_to_host_async(
            unsafe { std::slice::from_raw_parts_mut(h_b_gpu.as_mut_ptr() as *mut u8, 32 * 4) },
            &stream,
        )
        .unwrap();
        stream.sync().unwrap();

        let max_err = h_b_cpu
            .iter()
            .zip(h_b_gpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 2e-3, "PlatosKeyGpu vs CPU max_err={max_err}");
    }

    #[test]
    fn live_trained_platos_key_v1_loads_and_uploads_to_blackwell_if_present() {
        let p = Path::new("/home/jeffrey-watts/barbatos/platos_key_v1.pkey");
        if !p.exists() {
            return;
        }
        let br =
            PlatosKeyBridge::load_file(p, None, None).expect("load trained platos_key_v1.pkey");
        assert_eq!(br.dim_a, 2304);
        assert_eq!(br.dim_b, 2048);
        assert_eq!(br.pack_sha256_a.len(), 64);
        assert_eq!(br.pack_sha256_b.len(), 64);
        // Spot-check row-0 unit norm (Stiefel isometry!)
        let norm0: f32 = br.w_a_to_b[..2304]
            .iter()
            .map(|v| v * v)
            .sum::<f32>()
            .sqrt();
        assert!(
            (norm0 - 1.0).abs() < 0.02,
            "expected unit-norm row, got {norm0}"
        );
        if let Ok(stream) = CudaStream::new() {
            let gpu = PlatosKeyGpu::upload(&br, &stream).expect("upload 18 MiB PlatosKeyGpu");
            assert!(gpu.vram_bytes() < 20 * 1024 * 1024);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn write_crafted_pkey(
        path: &Path,
        dim_a: u32,
        dim_b: u32,
        g_max: f32,
        bias_g: f32,
        lambda_div: f32,
        flags: u32,
        sha_a: &str,
        sha_b: &str,
        body: &[u8],
    ) {
        let mut buf = Vec::with_capacity(160 + body.len() + 32);
        buf.extend_from_slice(PKEY_MAGIC);
        buf.extend_from_slice(&dim_a.to_le_bytes());
        buf.extend_from_slice(&dim_b.to_le_bytes());
        buf.extend_from_slice(&g_max.to_le_bytes());
        buf.extend_from_slice(&bias_g.to_le_bytes());
        buf.extend_from_slice(&lambda_div.to_le_bytes());
        buf.extend_from_slice(&flags.to_le_bytes());
        let mut sa = [0u8; 64];
        let ab = sha_a.as_bytes();
        sa[..ab.len().min(64)].copy_from_slice(&ab[..ab.len().min(64)]);
        buf.extend_from_slice(&sa);
        let mut sb = [0u8; 64];
        let bb = sha_b.as_bytes();
        sb[..bb.len().min(64)].copy_from_slice(&bb[..bb.len().min(64)]);
        buf.extend_from_slice(&sb);
        buf.extend_from_slice(body);
        let digest = Sha256::digest(&buf);
        buf.extend_from_slice(&digest);
        std::fs::write(path, &buf).unwrap();
    }

    #[test]
    fn pkey_rejects_overflow_and_invalid_header_params() {
        let tmp = std::env::temp_dir().join("barbatos_test_platos_key_overflow.pkey");
        // dim_a * dim_b fits in u64, but * 2 * 4 overflows usize on 64-bit!
        write_crafted_pkey(&tmp, u32::MAX, u32::MAX, 0.25, -6.0, 0.75, 0, "a", "b", &[]);
        assert!(PlatosKeyBridge::load_file(&tmp, None, None).is_err());

        // Zero dimensions rejected
        write_crafted_pkey(&tmp, 0, 16, 0.25, -6.0, 0.75, 0, "a", "b", &[]);
        assert!(PlatosKeyBridge::load_file(&tmp, None, None).is_err());

        // Non-finite or negative g_max / bias_g / lambda_div rejected
        let valid_body = vec![0u8; 4 * 4 * 2 * 4];
        write_crafted_pkey(&tmp, 4, 4, f32::NAN, -6.0, 0.75, 0, "a", "b", &valid_body);
        assert!(PlatosKeyBridge::load_file(&tmp, None, None).is_err());
        write_crafted_pkey(&tmp, 4, 4, -0.1, -6.0, 0.75, 0, "a", "b", &valid_body);
        assert!(PlatosKeyBridge::load_file(&tmp, None, None).is_err());
        write_crafted_pkey(
            &tmp,
            4,
            4,
            0.25,
            f32::INFINITY,
            0.75,
            0,
            "a",
            "b",
            &valid_body,
        );
        assert!(PlatosKeyBridge::load_file(&tmp, None, None).is_err());
        write_crafted_pkey(&tmp, 4, 4, 0.25, -6.0, -0.5, 0, "a", "b", &valid_body);
        assert!(PlatosKeyBridge::load_file(&tmp, None, None).is_err());
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn pkey_rejects_empty_sha_when_pinning_requested() {
        let tmp = std::env::temp_dir().join("barbatos_test_platos_key_empty_sha.pkey");
        let br = PlatosKeyBridge::identity_init(8, 4, String::new(), String::new());
        br.save_file(&tmp, false).unwrap();

        // Unpinned load succeeds
        assert!(PlatosKeyBridge::load_file(&tmp, None, None).is_ok());
        // Pinning against non-empty expected SHA MUST reject an empty SHA in the `.pkey` header!
        assert!(PlatosKeyBridge::load_file(&tmp, Some("live_sha_a"), None).is_err());
        assert!(PlatosKeyBridge::load_file(&tmp, None, Some("live_sha_b")).is_err());
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn snan_and_qnan_convert_to_quiet_bf16_nan() {
        let pos_snan = f32::from_bits(0x7F80_0001);
        let neg_snan = f32::from_bits(0xFF80_0001);
        let qnan = f32::NAN;
        for v in [pos_snan, neg_snan, qnan] {
            let bits = f32_to_bf16_bits(v);
            assert_eq!(
                bits, 0x7FC0,
                "NaN must map to quiet BF16 NaN 0x7FC0, got 0x{bits:04X}"
            );
            assert!(bf16_bits_to_f32(bits).is_nan());
        }
        // Infinities must remain infinities
        assert!(bf16_bits_to_f32(f32_to_bf16_bits(f32::INFINITY)).is_infinite());
        assert!(bf16_bits_to_f32(f32_to_bf16_bits(f32::NEG_INFINITY)).is_infinite());
    }

    #[test]
    fn cpu_inject_a_into_b_supports_rms_matching() {
        let br = PlatosKeyBridge::identity_init(4, 4, "a".into(), "b".into());
        let h_a = vec![0.0f32, 100.0, 0.0, 0.0]; // orthogonal to h_b, 100x larger norm
        let mut h_b_raw = vec![1.0f32, 0.0, 0.0, 0.0];
        let mut h_b_rms = vec![1.0f32, 0.0, 0.0, 0.0];
        let g_raw = br.inject_a_into_b(&mut h_b_raw, &h_a, 8.0, false);
        let g_rms = br.inject_a_into_b(&mut h_b_rms, &h_a, 8.0, true);
        assert!((g_raw - g_rms).abs() < 1e-6);
        assert!((h_b_raw[1] - 100.0 * g_raw).abs() < 1e-4);
        assert!((h_b_rms[1] - 1.0 * g_rms).abs() < 1e-4);
    }
}
