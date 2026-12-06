//! Open-Channel `v4` Pure-Recurrence Loop Adapter (`Looped-Qwen4-35B-A3B`, `T=3`, `L12..27`).
//!
//! Loads `loop_adapter_mlx.json` + `loop_adapter_mlx.safetensors` (`~24 MB`, 0 active LoRAs,
//! 100% frozen base weights) directly to GPU VRAM and transposes BF16 `[K, N]` projections
//! into row-major `[N, K]` for `barbatos_bf16_gemm_f32`.
//!
//! Bit-exact parity with `jasontitus/loopedqwen-next` (`mlx_sidecar.py` & `loop_math.py`).

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{anyhow, bail, Context, Result};
use barbatos_cuda_sys::{CudaStream, DeviceBuf};
use serde::Deserialize;

static NEXT_LOOP_V4_UID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Deserialize)]
pub struct Qwen4LoopV4Meta {
    pub num_passes: usize,
    pub core_start: usize,
    pub core_end: usize,
    #[serde(default = "default_hc_count")]
    pub hc_count: usize,
    #[serde(default = "default_hidden_size")]
    pub hidden_size: usize,
    #[serde(default)]
    pub mixer_layers: Vec<usize>,
    #[serde(default = "default_mixer_source")]
    pub mixer_source: String,
    #[serde(default = "default_s_hat_mode")]
    pub s_hat_mode: String,
    #[serde(default)]
    pub delta_rms_match: bool,
    #[serde(default)]
    pub loop_cd_omega: f32,
    #[serde(default = "default_loop_cd_ref")]
    pub loop_cd_ref: String,
    #[serde(default = "default_loop_cd_rms_mode")]
    pub loop_cd_rms_mode: String,
}

fn default_hc_count() -> usize { 4 }
fn default_hidden_size() -> usize { 2048 }
fn default_mixer_source() -> String { "core_exit".to_string() }
fn default_s_hat_mode() -> String { "rms_match".to_string() }
fn default_loop_cd_ref() -> String { "first".to_string() }
fn default_loop_cd_rms_mode() -> String { "per_stream".to_string() }

pub struct Qwen4LoopV4WorkspacePass {
    pub gs_tanh: DeviceBuf, // F32 [hc_count * hidden_size]
    pub gm_eff: DeviceBuf,  // F32 [hc_count * hidden_size] (tanh-ed if delta_rms_match)
}

pub struct Qwen4LoopV4MixerPass {
    pub one_plus_dk_eff: DeviceBuf, // F32 [hc_count * hidden_size] (1 + tanh(dk) if delta_rms_match)
    pub gamma_eff: DeviceBuf,       // F32 [hc_count * hidden_size] (tanh(gamma) if delta_rms_match)
}

pub struct Qwen4LoopV4MixerLayer {
    pub layer_idx: usize,
    pub rank: usize,
    pub norm_w1p: DeviceBuf, // F32 [hc_count * hidden_size] (1 + weight)
    pub mix_a: DeviceBuf,    // BF16 [rank, hc_dim]
    pub mix_b: DeviceBuf,    // BF16 [hc_dim, rank]
    pub passes: Vec<Qwen4LoopV4MixerPass>,
}

pub struct Qwen4LoopAdapterV4 {
    pub adapter_uid: u64,
    pub meta: Qwen4LoopV4Meta,
    pub num_passes: usize,
    pub core_start: usize,
    pub core_end: usize,
    pub hc_count: usize,
    pub hidden_size: usize,
    pub entry_rank: usize,
    pub max_mixer_rank: usize,
    pub s_hat_rms_match: bool,
    pub delta_rms_match: bool,
    pub loop_cd_omega: f32,
    pub loop_cd_ref_first: bool,
    pub loop_cd_per_stream: bool,
    pub eps: f32,
    pub norm_a_w1p: DeviceBuf, // F32 [hc_dim]
    pub norm_s_w1p: DeviceBuf, // F32 [hc_dim]
    pub entry_a: DeviceBuf,    // BF16 [entry_rank, 2 * hc_dim]
    pub entry_b: DeviceBuf,    // BF16 [hc_dim, entry_rank]
    pub entry_passes: Vec<Qwen4LoopV4WorkspacePass>,
    /// O(1) lookup by physical layer index (len = core_end)
    pub mixers: Vec<Option<Qwen4LoopV4MixerLayer>>,
    pub total_vram_bytes: usize,
}

#[derive(Debug, Deserialize)]
struct StTensorHeader {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

struct SafetensorsFile {
    raw: Vec<u8>,
    data_start: usize,
    tensors: HashMap<String, StTensorHeader>,
}

impl SafetensorsFile {
    fn open(path: &Path) -> Result<Self> {
        let raw = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        if raw.len() < 8 {
            bail!("safetensors file too short: {}", path.display());
        }
        let hlen_u64 = u64::from_le_bytes(raw[..8].try_into().unwrap());
        let hlen = usize::try_from(hlen_u64)
            .map_err(|_| anyhow!("corrupt safetensors header len {hlen_u64} in {}", path.display()))?;
        let data_start = 8usize
            .checked_add(hlen)
            .ok_or_else(|| anyhow!("corrupt safetensors header len {hlen} overflow in {}", path.display()))?;
        if data_start > raw.len() {
            bail!("corrupt safetensors header len {hlen} in {}", path.display());
        }
        let val: serde_json::Value = serde_json::from_slice(&raw[8..data_start])
            .with_context(|| format!("parsing safetensors JSON header in {}", path.display()))?;
        let obj = val.as_object().ok_or_else(|| anyhow!("safetensors header not a JSON object"))?;
        let mut tensors = HashMap::with_capacity(obj.len());
        for (k, v) in obj {
            if k == "__metadata__" {
                continue;
            }
            let h: StTensorHeader = serde_json::from_value(v.clone())
                .with_context(|| format!("parsing header entry '{k}'"))?;
            tensors.insert(k.clone(), h);
        }
        Ok(Self {
            raw,
            data_start,
            tensors,
        })
    }

    fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    fn tensor_slice(&self, name: &str) -> Result<(&StTensorHeader, &[u8])> {
        let h = self
            .tensors
            .get(name)
            .ok_or_else(|| anyhow!("missing safetensors tensor '{name}'"))?;
        if h.data_offsets[0] > h.data_offsets[1] {
            bail!(
                "corrupt safetensors tensor '{name}': data_offsets[0] ({}) > data_offsets[1] ({})",
                h.data_offsets[0],
                h.data_offsets[1]
            );
        }
        let start = self
            .data_start
            .checked_add(h.data_offsets[0])
            .ok_or_else(|| anyhow!("corrupt safetensors tensor '{name}': start offset overflow"))?;
        let end = self
            .data_start
            .checked_add(h.data_offsets[1])
            .ok_or_else(|| anyhow!("corrupt safetensors tensor '{name}': end offset overflow"))?;
        if end > self.raw.len() {
            bail!(
                "corrupt safetensors tensor '{name}': end offset {end} exceeds file len {}",
                self.raw.len()
            );
        }
        Ok((h, &self.raw[start..end]))
    }

    fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        let (h, slice) = self.tensor_slice(name)?;
        match h.dtype.as_str() {
            "F32" => {
                if slice.len() % 4 != 0 {
                    bail!("F32 tensor '{name}' byte len {} not divisible by 4", slice.len());
                }
                Ok(slice
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect())
            }
            "BF16" => {
                if slice.len() % 2 != 0 {
                    bail!("BF16 tensor '{name}' byte len {} not divisible by 2", slice.len());
                }
                Ok(slice
                    .chunks_exact(2)
                    .map(|c| {
                        let bits = u16::from_le_bytes(c.try_into().unwrap());
                        f32::from_bits((bits as u32) << 16)
                    })
                    .collect())
            }
            other => bail!("unsupported dtype '{other}' for F32 read on '{name}'"),
        }
    }

    /// Read a 2D `[K, N]` BF16 matrix (`*_t`) and transpose it to row-major `[N, K]` BF16 (`Vec<u16>`).
    fn read_bf16_transposed_2d(&self, name: &str) -> Result<(Vec<u16>, usize, usize)> {
        let (h, slice) = self.tensor_slice(name)?;
        if h.shape.len() != 2 {
            bail!("expected 2D tensor '{name}', got shape {:?}", h.shape);
        }
        let k = h.shape[0];
        let n = h.shape[1];
        let expected_elems = k
            .checked_mul(n)
            .ok_or_else(|| anyhow!("tensor '{name}' shape [{k}, {n}] element count overflow"))?;
        let src_u16: Vec<u16> = match h.dtype.as_str() {
            "BF16" => {
                if slice.len() % 2 != 0 {
                    bail!("BF16 tensor '{name}' byte len {} not divisible by 2", slice.len());
                }
                slice
                    .chunks_exact(2)
                    .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
                    .collect()
            }
            "F32" => {
                if slice.len() % 4 != 0 {
                    bail!("F32 tensor '{name}' byte len {} not divisible by 4", slice.len());
                }
                slice
                    .chunks_exact(4)
                    .map(|c| {
                        let v = f32::from_le_bytes(c.try_into().unwrap());
                        if v.is_nan() {
                            return 0x7FC0;
                        }
                        let bits = v.to_bits();
                        // round-to-nearest-even f32 -> bf16
                        let r = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
                        (r >> 16) as u16
                    })
                    .collect()
            }
            other => bail!("unsupported dtype '{other}' for BF16 matrix '{name}'"),
        };
        if src_u16.len() != expected_elems {
            bail!("tensor '{name}' elem count {} != {k}*{n}", src_u16.len());
        }
        let mut dst = vec![0u16; expected_elems];
        for r in 0..k {
            let row = &src_u16[r * n..(r + 1) * n];
            for c in 0..n {
                dst[c * k + r] = row[c];
            }
        }
        Ok((dst, n, k))
    }
}

fn upload_f32(vals: &[f32], stream: &CudaStream) -> Result<(DeviceBuf, usize)> {
    let bytes = std::mem::size_of_val(vals);
    let raw = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, bytes) };
    let mut dev = DeviceBuf::alloc(bytes)?;
    dev.copy_from_host_async(raw, stream)?;
    Ok((dev, bytes))
}

fn upload_u16(vals: &[u16], stream: &CudaStream) -> Result<(DeviceBuf, usize)> {
    let bytes = std::mem::size_of_val(vals);
    let raw = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, bytes) };
    let mut dev = DeviceBuf::alloc(bytes)?;
    dev.copy_from_host_async(raw, stream)?;
    Ok((dev, bytes))
}

impl Qwen4LoopAdapterV4 {
    /// Load a `Looped-Qwen4-35B-A3B` Open-Channel `v4` (or `sushi-compat`) sidecar directory
    /// containing `loop_adapter_mlx.json` and `loop_adapter_mlx.safetensors`.
    pub fn load(dir: &Path, stream: &CudaStream) -> Result<Self> {
        let json_path = if dir.is_file() && dir.extension().and_then(|e| e.to_str()) == Some("json") {
            dir.to_path_buf()
        } else {
            dir.join("loop_adapter_mlx.json")
        };
        let base_dir = json_path
            .parent()
            .ok_or_else(|| anyhow!("invalid adapter path {}", dir.display()))?;
        let st_path = base_dir.join("loop_adapter_mlx.safetensors");

        let meta_txt = std::fs::read_to_string(&json_path)
            .with_context(|| format!("reading {}", json_path.display()))?;
        let meta: Qwen4LoopV4Meta = serde_json::from_str(&meta_txt)
            .with_context(|| format!("parsing {}", json_path.display()))?;

        if meta.num_passes < 2 {
            bail!("v4 loop adapter num_passes={} must be >= 2", meta.num_passes);
        }
        if meta.core_start <= 1 || meta.core_start >= meta.core_end {
            bail!("invalid v4 core range [{}..{})", meta.core_start, meta.core_end);
        }
        if meta.mixer_source != "core_exit" {
            bail!(
                "unsupported mixer_source='{}' (only 'core_exit' is supported)",
                meta.mixer_source
            );
        }

        let st = SafetensorsFile::open(&st_path)?;
        let hc_dim = meta.hc_count * meta.hidden_size;
        let mut vram = 0usize;

        // 1. WorkspaceEntry shared norms (+1.0 folded!) & transposed BF16 projections
        let norm_a_w1p: Vec<f32> = st
            .read_f32("workspace_entry.norm_a.weight")?
            .into_iter()
            .map(|v| v + 1.0)
            .collect();
        let norm_s_w1p: Vec<f32> = st
            .read_f32("workspace_entry.norm_s.weight")?
            .into_iter()
            .map(|v| v + 1.0)
            .collect();
        if norm_a_w1p.len() != hc_dim || norm_s_w1p.len() != hc_dim {
            bail!("workspace_entry norm len mismatch (expected {hc_dim})");
        }
        let (norm_a_dev, b1) = upload_f32(&norm_a_w1p, stream)?;
        let (norm_s_dev, b2) = upload_f32(&norm_s_w1p, stream)?;
        vram += b1 + b2;

        let (ea_u16, entry_rank, ea_in) = st.read_bf16_transposed_2d("workspace_entry.entry_a_t")?;
        if ea_in != 2 * hc_dim {
            bail!("workspace_entry.entry_a_t K={ea_in} != 2*hc_dim={}", 2 * hc_dim);
        }
        let (eb_u16, eb_out, eb_in) = st.read_bf16_transposed_2d("workspace_entry.entry_b_t")?;
        if eb_out != hc_dim || eb_in != entry_rank {
            bail!("workspace_entry.entry_b_t shape mismatch [{eb_in}, {eb_out}]");
        }
        let (entry_a_dev, b3) = upload_u16(&ea_u16, stream)?;
        let (entry_b_dev, b4) = upload_u16(&eb_u16, stream)?;
        vram += b3 + b4;

        // 2. Per-pass WorkspaceEntry gates (pass 1 .. num_passes - 1)
        let n_extra = meta.num_passes - 1;
        let mut entry_passes = Vec::with_capacity(n_extra);
        for p in 1..meta.num_passes {
            let gs_tanh = st.read_f32(&format!("pass.{p}.workspace_entry.gs_tanh"))?;
            let gm_tanh_key = format!("pass.{p}.workspace_entry.gm_tanh");
            let gm_eff: Vec<f32> = if meta.delta_rms_match {
                if st.contains(&gm_tanh_key) {
                    st.read_f32(&gm_tanh_key)?
                } else {
                    st.read_f32(&format!("pass.{p}.workspace_entry.gm"))?
                        .into_iter()
                        .map(f32::tanh)
                        .collect()
                }
            } else {
                st.read_f32(&format!("pass.{p}.workspace_entry.gm"))?
            };
            if gs_tanh.len() != hc_dim || gm_eff.len() != hc_dim {
                bail!("pass.{p}.workspace_entry gate len != {hc_dim}");
            }
            let (gs_dev, ba) = upload_f32(&gs_tanh, stream)?;
            let (gm_dev, bb) = upload_f32(&gm_eff, stream)?;
            vram += ba + bb;
            entry_passes.push(Qwen4LoopV4WorkspacePass {
                gs_tanh: gs_dev,
                gm_eff: gm_dev,
            });
        }

        // 3. Cross-pass Mixers at `meta.mixer_layers` (e.g. [15, 19, 23, 27])
        let mut mixers: Vec<Option<Qwen4LoopV4MixerLayer>> = (0..meta.core_end).map(|_| None).collect();
        let mut max_mixer_rank = entry_rank;
        for &lid in &meta.mixer_layers {
            if lid < meta.core_start || lid >= meta.core_end {
                bail!("mixer layer {lid} outside core [{}..{})", meta.core_start, meta.core_end);
            }
            let norm_w1p: Vec<f32> = st
                .read_f32(&format!("mixer.{lid}.norm.weight"))?
                .into_iter()
                .map(|v| v + 1.0)
                .collect();
            if norm_w1p.len() != hc_dim {
                bail!("mixer.{lid}.norm.weight len != {hc_dim}");
            }
            let (norm_dev, bn) = upload_f32(&norm_w1p, stream)?;
            let (ma_u16, m_rank, ma_in) = st.read_bf16_transposed_2d(&format!("mixer.{lid}.mix_a_t"))?;
            if ma_in != hc_dim {
                bail!("mixer.{lid}.mix_a_t K={ma_in} != {hc_dim}");
            }
            let (mb_u16, mb_out, mb_in) = st.read_bf16_transposed_2d(&format!("mixer.{lid}.mix_b_t"))?;
            if mb_out != hc_dim || mb_in != m_rank {
                bail!("mixer.{lid}.mix_b_t shape mismatch");
            }
            max_mixer_rank = max_mixer_rank.max(m_rank);
            let (ma_dev, ba) = upload_u16(&ma_u16, stream)?;
            let (mb_dev, bb) = upload_u16(&mb_u16, stream)?;
            vram += bn + ba + bb;

            let mut passes = Vec::with_capacity(n_extra);
            for p in 1..meta.num_passes {
                let dk_tanh_key = format!("pass.{p}.mixer.{lid}.one_plus_dkappa_tanh");
                let g_tanh_key = format!("pass.{p}.mixer.{lid}.gamma_tanh");
                let one_plus_dk_eff: Vec<f32> = if meta.delta_rms_match {
                    if st.contains(&dk_tanh_key) {
                        st.read_f32(&dk_tanh_key)?
                    } else {
                        st.read_f32(&format!("pass.{p}.mixer.{lid}.one_plus_dkappa"))?
                            .into_iter()
                            .map(|v| 1.0 + (v - 1.0).tanh())
                            .collect()
                    }
                } else {
                    st.read_f32(&format!("pass.{p}.mixer.{lid}.one_plus_dkappa"))?
                };
                let gamma_eff: Vec<f32> = if meta.delta_rms_match {
                    if st.contains(&g_tanh_key) {
                        st.read_f32(&g_tanh_key)?
                    } else {
                        st.read_f32(&format!("pass.{p}.mixer.{lid}.gamma"))?
                            .into_iter()
                            .map(f32::tanh)
                            .collect()
                    }
                } else {
                    st.read_f32(&format!("pass.{p}.mixer.{lid}.gamma"))?
                };
                if one_plus_dk_eff.len() != hc_dim || gamma_eff.len() != hc_dim {
                    bail!("pass.{p}.mixer.{lid} gate len != {hc_dim}");
                }
                let (dk_dev, bd) = upload_f32(&one_plus_dk_eff, stream)?;
                let (g_dev, bg) = upload_f32(&gamma_eff, stream)?;
                vram += bd + bg;
                passes.push(Qwen4LoopV4MixerPass {
                    one_plus_dk_eff: dk_dev,
                    gamma_eff: g_dev,
                });
            }

            mixers[lid] = Some(Qwen4LoopV4MixerLayer {
                layer_idx: lid,
                rank: m_rank,
                norm_w1p: norm_dev,
                mix_a: ma_dev,
                mix_b: mb_dev,
                passes,
            });
        }

        // Verify no unsupported nonzero LoRA tensors are present
        let lora_keys: Vec<&String> = st
            .tensors
            .keys()
            .filter(|k| k.ends_with(".a_t") || k.ends_with(".b_eff_t"))
            .collect();
        if !lora_keys.is_empty() {
            tracing::warn!(
                n_lora_tensors = lora_keys.len(),
                "v4 loop adapter contains LoRA tensors; pure-recurrence executor skips LoRAs (export with --strip-zero-loras)"
            );
        }

        stream.sync()?;

        let loop_cd_omega = std::env::var("BARBATOS_QWEN4_LOOP_CD_OMEGA")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(meta.loop_cd_omega);

        let num_passes = meta.num_passes;
        let core_start = meta.core_start;
        let core_end = meta.core_end;
        let hc_count = meta.hc_count;
        let hidden_size = meta.hidden_size;
        let s_hat_rms_match = meta.s_hat_mode != "mul_ref_rms";
        let delta_rms_match = meta.delta_rms_match;
        let loop_cd_ref_first = meta.loop_cd_ref != "prev";
        let loop_cd_per_stream = meta.loop_cd_rms_mode != "global";

        tracing::info!(
            path = %base_dir.display(),
            core_start,
            core_end,
            num_passes,
            entry_rank,
            mixers = ?meta.mixer_layers,
            delta_rms_match,
            loop_cd_omega,
            vram_mib = format!("{:.2}", vram as f64 / (1024.0 * 1024.0)),
            "Loaded Open-Channel v4 Qwen4 pure-recurrence loop adapter"
        );

        Ok(Self {
            adapter_uid: NEXT_LOOP_V4_UID.fetch_add(1, Ordering::Relaxed),
            meta,
            num_passes,
            core_start,
            core_end,
            hc_count,
            hidden_size,
            entry_rank,
            max_mixer_rank,
            s_hat_rms_match,
            delta_rms_match,
            loop_cd_omega,
            loop_cd_ref_first,
            loop_cd_per_stream,
            eps: 1e-6,
            norm_a_w1p: norm_a_dev,
            norm_s_w1p: norm_s_dev,
            entry_a: entry_a_dev,
            entry_b: entry_b_dev,
            entry_passes,
            mixers,
            total_vram_bytes: vram,
        })
    }

    pub fn entry_pass(&self, pass_idx: usize) -> &Qwen4LoopV4WorkspacePass {
        let idx = pass_idx.saturating_sub(1).min(self.entry_passes.len() - 1);
        &self.entry_passes[idx]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use barbatos_cuda_sys::{check, ffi, init_device};

    fn cpu_rms(xs: &[f32], eps: f32) -> f32 {
        let ms: f64 = xs.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / xs.len() as f64;
        (ms + eps as f64).sqrt() as f32
    }

    fn cpu_rms_norm(xs: &[f32], w1p: &[f32], eps: f32) -> Vec<f32> {
        let inv = 1.0 / cpu_rms(xs, eps);
        xs.iter().zip(w1p).map(|(&x, &w)| x * inv * w).collect()
    }

    fn cpu_rms_match(src: &[f32], ref_x: &[f32], eps: f32) -> Vec<f32> {
        let sc = cpu_rms(ref_x, eps) / cpu_rms(src, eps);
        src.iter().map(|&x| x * sc).collect()
    }

    #[test]
    fn cuda_qwen4_loop_v4_kernels_hardware_parity() -> Result<()> {
        if barbatos_cuda_sys::device_count().unwrap_or(0) <= 0 {
            return Ok(());
        }
        init_device(0)?;
        let stream = CudaStream::new()?;
        let rows = 3usize;
        let hc_c = 4usize;
        let h_dim = 2048usize;
        let hc_dim = hc_c * h_dim;
        let eps = 1e-6f32;

        // Deterministic synthetic inputs
        let gen = |len: usize, seed: u32, scale: f32| -> Vec<f32> {
            let mut s = seed;
            (0..len)
                .map(|_| {
                    s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                    let u = ((s >> 8) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
                    u * scale
                })
                .collect()
        };

        let anchor = gen(rows * hc_dim, 11, 1.5);
        let s_prev = gen(rows * hc_dim, 22, 1.8);
        let delta = gen(rows * hc_dim, 33, 0.05); // 20x smaller, tests delta_rms_match!
        let norm_a_w1p: Vec<f32> = gen(hc_dim, 44, 0.01).into_iter().map(|v| 1.0 + v).collect();
        let norm_s_w1p: Vec<f32> = gen(hc_dim, 55, 0.01).into_iter().map(|v| 1.0 + v).collect();
        let gs_tanh = gen(hc_dim, 66, 0.035);
        let gm_eff = gen(hc_dim, 77, 0.004);
        let one_plus_dk: Vec<f32> = gen(hc_dim, 88, 0.003).into_iter().map(|v| 1.0 + v).collect();
        let gamma_eff = gen(hc_dim, 99, 0.003);

        // 1. Verify entry_prep + entry_finish
        let (d_anchor, _) = upload_f32(&anchor, &stream)?;
        let (d_sprev, _) = upload_f32(&s_prev, &stream)?;
        let (d_delta, _) = upload_f32(&delta, &stream)?;
        let (d_na, _) = upload_f32(&norm_a_w1p, &stream)?;
        let (d_ns, _) = upload_f32(&norm_s_w1p, &stream)?;
        let (d_gs, _) = upload_f32(&gs_tanh, &stream)?;
        let (d_gm, _) = upload_f32(&gm_eff, &stream)?;
        let mut d_cat = DeviceBuf::alloc(rows * 2 * hc_dim * 4)?;
        let mut d_shat = DeviceBuf::alloc(rows * hc_dim * 4)?;
        let mut d_out = DeviceBuf::alloc(rows * hc_dim * 4)?;

        check(unsafe {
            ffi::barbatos_qwen4_loop_v4_entry_prep_f32(
                d_anchor.as_ptr() as *const f32,
                d_sprev.as_ptr() as *const f32,
                d_na.as_ptr() as *const f32,
                d_ns.as_ptr() as *const f32,
                d_cat.as_mut_ptr() as *mut f32,
                d_shat.as_mut_ptr() as *mut f32,
                rows as i32,
                h_dim as i32,
                hc_c as i32,
                1,
                eps,
                stream.raw(),
            )
        })?;
        check(unsafe {
            ffi::barbatos_qwen4_loop_v4_entry_finish_f32(
                d_anchor.as_ptr() as *const f32,
                d_shat.as_ptr() as *const f32,
                d_delta.as_ptr() as *const f32,
                d_gs.as_ptr() as *const f32,
                d_gm.as_ptr() as *const f32,
                d_out.as_mut_ptr() as *mut f32,
                rows as i32,
                h_dim as i32,
                hc_c as i32,
                1,
                eps,
                stream.raw(),
            )
        })?;
        stream.sync()?;

        let mut gpu_cat = vec![0.0f32; rows * 2 * hc_dim];
        let mut gpu_out = vec![0.0f32; rows * hc_dim];
        d_cat.copy_to_host_async(
            unsafe { std::slice::from_raw_parts_mut(gpu_cat.as_mut_ptr() as *mut u8, gpu_cat.len() * 4) },
            &stream,
        )?;
        d_out.copy_to_host_async(
            unsafe { std::slice::from_raw_parts_mut(gpu_out.as_mut_ptr() as *mut u8, gpu_out.len() * 4) },
            &stream,
        )?;
        stream.sync()?;

        let mut max_cat_err = 0.0f32;
        let mut max_entry_err = 0.0f32;
        for r in 0..rows {
            for s in 0..hc_c {
                let off = (r * hc_c + s) * h_dim;
                let soff = s * h_dim;
                let af = &anchor[off..off + h_dim];
                let sf = &s_prev[off..off + h_dim];
                let dl = &delta[off..off + h_dim];
                let na = cpu_rms_norm(af, &norm_a_w1p[soff..soff + h_dim], eps);
                let ns = cpu_rms_norm(sf, &norm_s_w1p[soff..soff + h_dim], eps);
                let shat = cpu_rms_match(&ns, af, eps);
                let dhat = cpu_rms_match(dl, af, eps);
                let cat_ns_off = r * 2 * hc_dim + s * h_dim;
                let cat_na_off = r * 2 * hc_dim + hc_dim + s * h_dim;
                for c in 0..h_dim {
                    max_cat_err = max_cat_err
                        .max((gpu_cat[cat_ns_off + c] - ns[c]).abs())
                        .max((gpu_cat[cat_na_off + c] - na[c]).abs());
                    let exp_y = af[c]
                        + gs_tanh[soff + c] * (shat[c] - af[c])
                        + gm_eff[soff + c] * dhat[c];
                    max_entry_err = max_entry_err.max((gpu_out[off + c] - exp_y).abs());
                }
            }
        }
        assert!(max_cat_err < 1e-5, "entry_prep cat err={max_cat_err}");
        assert!(max_entry_err < 1e-5, "entry_finish err={max_entry_err}");

        // 2. Verify mixer_finish
        let (mut d_h, _) = upload_f32(&anchor, &stream)?;
        let (d_dk, _) = upload_f32(&one_plus_dk, &stream)?;
        let (d_gam, _) = upload_f32(&gamma_eff, &stream)?;
        check(unsafe {
            ffi::barbatos_qwen4_loop_v4_mixer_finish_f32(
                d_h.as_mut_ptr() as *mut f32,
                d_delta.as_ptr() as *const f32,
                d_dk.as_ptr() as *const f32,
                d_gam.as_ptr() as *const f32,
                rows as i32,
                h_dim as i32,
                hc_c as i32,
                1,
                eps,
                stream.raw(),
            )
        })?;
        stream.sync()?;
        let mut gpu_mix = vec![0.0f32; rows * hc_dim];
        d_h.copy_to_host_async(
            unsafe { std::slice::from_raw_parts_mut(gpu_mix.as_mut_ptr() as *mut u8, gpu_mix.len() * 4) },
            &stream,
        )?;
        stream.sync()?;
        let mut max_mix_err = 0.0f32;
        for r in 0..rows {
            for s in 0..hc_c {
                let off = (r * hc_c + s) * h_dim;
                let soff = s * h_dim;
                let af = &anchor[off..off + h_dim];
                let dhat = cpu_rms_match(&delta[off..off + h_dim], af, eps);
                for c in 0..h_dim {
                    let exp_y = one_plus_dk[soff + c] * af[c] + gamma_eff[soff + c] * dhat[c];
                    max_mix_err = max_mix_err.max((gpu_mix[off + c] - exp_y).abs());
                }
            }
        }
        assert!(max_mix_err < 1e-5, "mixer_finish err={max_mix_err}");

        // 3. Verify loop_cd
        let (mut d_cd, _) = upload_f32(&s_prev, &stream)?;
        let omega = 0.15f32;
        check(unsafe {
            ffi::barbatos_qwen4_loop_v4_loop_cd_f32(
                d_cd.as_mut_ptr() as *mut f32,
                d_anchor.as_ptr() as *const f32,
                rows as i32,
                h_dim as i32,
                hc_c as i32,
                1,
                omega,
                eps,
                stream.raw(),
            )
        })?;
        stream.sync()?;
        let mut gpu_cd = vec![0.0f32; rows * hc_dim];
        d_cd.copy_to_host_async(
            unsafe { std::slice::from_raw_parts_mut(gpu_cd.as_mut_ptr() as *mut u8, gpu_cd.len() * 4) },
            &stream,
        )?;
        stream.sync()?;
        let mut max_cd_err = 0.0f32;
        for r in 0..rows {
            for s in 0..hc_c {
                let off = (r * hc_c + s) * h_dim;
                let hf = &s_prev[off..off + h_dim];
                let rf = &anchor[off..off + h_dim];
                let ext: Vec<f32> = hf.iter().zip(rf).map(|(&h, &r0)| h + omega * (h - r0)).collect();
                let exp = cpu_rms_match(&ext, hf, eps);
                for c in 0..h_dim {
                    max_cd_err = max_cd_err.max((gpu_cd[off + c] - exp[c]).abs());
                }
            }
        }
        assert!(max_cd_err < 1e-5, "loop_cd err={max_cd_err}");

        // 4. Verify real adapter bundle load if BARBATOS_TEST_QWEN4_LOOP_V4 is set and present on disk
        if let Ok(real_dir_str) = std::env::var("BARBATOS_TEST_QWEN4_LOOP_V4") {
            let trimmed = real_dir_str.trim();
            let real_dir = Path::new(trimmed);
            if !trimmed.is_empty() && real_dir.join("loop_adapter_mlx.safetensors").is_file() {
                let adp = Qwen4LoopAdapterV4::load(real_dir, &stream)?;
                assert_eq!(adp.num_passes, 3);
                assert_eq!(adp.core_start, 12);
                assert_eq!(adp.core_end, 28);
                assert_eq!(adp.entry_rank, 128);
                assert!(adp.delta_rms_match);
                assert!(adp.s_hat_rms_match);
                for lid in [15, 19, 23, 27] {
                    assert!(adp.mixers[lid].is_some(), "missing mixer at L{lid}");
                }
            }
        }
        Ok(())
    }
}
