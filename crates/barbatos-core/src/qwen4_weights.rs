//! GPU weight loader for Looped Qwen4-35B-A3B (`BASALTMF v2`, `arch = "qwen4_moe"`).
//!
//! Keeps the 10.73 GiB Q4_0 PLE n-gram table offloaded on NVMe (`0 GiB` VRAM) and loads
//! routed experts (`L0..35` NVFP4 + `L36..39` Q8_0 coda), Q8_0 dense projections, BF16
//! embed/head/HC/router, and F32 norms (~22.0 GiB VRAM total).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use anyhow::{anyhow, Context, Result};
use barbatos_cuda_sys::{check, ffi, CudaStream, DeviceBuf, PinnedBuf};
use barbatos_loader::{BasaltContainer, ModelPack, Qwen4ModelGeometry};

use crate::qwen4::nvfp4_dense;

/// GPU-resident NVFP4 dense matrix (`[out_dim][in_dim/64][36]` 36-byte blocks).
/// Built on load from Q8_0 AoS / dense_i8 / BF16 / F32 weights.
pub struct Nvfp4DenseMatrix {
    pub buf: DeviceBuf,
    pub global_scale: f32,
    pub out_dim: usize,
    pub in_dim: usize,
}

#[derive(Default)]
struct Nvfp4LoadStats {
    matrices: usize,
    q8_bytes: u64,
    nvfp4_bytes: u64,
    convert_ms: f64,
}

/// MOD-83 Wave 2: loader-side consumption of the hardware-profile expert budget
/// (`runtime_config.moe_expert_budget_gib` -> `BARBATOS_MOE_EXPERT_BUDGET_GIB`).
#[derive(Debug, Clone)]
pub struct ExpertResidencyPlan {
    /// Byte budget from the env var (`None` = unbounded).
    pub budget_bytes: Option<u64>,
    /// Total routed-expert bytes if every layer were fully resident.
    pub total_expert_bytes: u64,
    /// Resident expert count per layer, in layer order.
    pub resident_experts_per_layer: Vec<usize>,
    /// True iff every layer is fully resident.
    pub full_residency: bool,
}

const GIB: f64 = 1_073_741_824.0;

/// Pure, unit-testable residency plan. `layers` is `[(n_expert, blob_bytes), ...]`
/// in layer order. With `budget_bytes = None` every layer is fully resident; with
/// `Some(b)` the budget is split evenly across all layers: each layer gets its even
/// share (plus any unused remainder flowing forward from earlier layers), capped at
/// its own `n_expert`. A budget too small to hold even one expert of a layer is an
/// impossible configuration and returns `Err` (not a partial plan). The planner never
/// allocates more than the configured budget.
pub fn expert_residency_plan(
    budget_bytes: Option<u64>,
    layers: &[(usize, usize)],
) -> Result<ExpertResidencyPlan> {
    let total_expert_bytes: u64 = layers
        .iter()
        .map(|&(n_expert, blob_bytes)| (n_expert as u64) * (blob_bytes as u64))
        .sum();
    let mut resident_experts_per_layer = Vec::with_capacity(layers.len());
    let mut full_residency = true;
    match budget_bytes {
        None => {
            resident_experts_per_layer.extend(layers.iter().map(|&(n, _)| n));
        }
        Some(budget) => {
            // MOD-194: even-distribution planner (was greedy front-loading).
            // Greedy filled early layers completely, starving later ones.
            // Even distribution gives every layer the same number of resident
            // experts, which is valid for top-k MoE routing (any expert subset
            // works — the router picks from whatever is available).
            let n_layers = layers.len();
            if n_layers == 0 {
                return Ok(ExpertResidencyPlan {
                    budget_bytes,
                    total_expert_bytes,
                    resident_experts_per_layer: vec![],
                    full_residency: true,
                });
            }
            // Calculate the minimum nonzero blob size across all layers (they may differ).
            let min_blob = layers
                .iter()
                .map(|&(_, b)| b as u64)
                .filter(|&b| b > 0)
                .min()
                .unwrap_or(1);
            // Each layer needs at least 1 expert. If budget can't cover that, fail.
            let min_required = (n_layers as u64) * min_blob;
            if budget < min_required {
                anyhow::bail!(
                    "expert budget {budget} B ({:.2} GiB) is too small: {} layers need \
                     at least 1 expert each (min blob {min_blob} B), requiring {min_required} B",
                    budget as f64 / GIB,
                    n_layers,
                );
            }
            // Distribute evenly: each layer gets its even share of the budget plus any
            // unused remainder flowing forward from earlier layers, capped at its own
            // n_expert. Surplus flows to LATER layers (early layers cap out first).
            let per_layer_budget = budget / (n_layers as u64);
            let mut leftover = budget - (per_layer_budget * (n_layers as u64));
            for (layer_idx, &(n_expert, blob_bytes)) in layers.iter().enumerate() {
                let blob_bytes = blob_bytes as u64;
                if blob_bytes == 0 {
                    // Zero-byte blob: the layer costs nothing, keep it fully resident.
                    resident_experts_per_layer.push(n_expert);
                    continue;
                }
                let affordable = (per_layer_budget + leftover) / blob_bytes;
                let resident = n_expert.min(affordable as usize);
                if resident == 0 {
                    anyhow::bail!(
                        "expert budget {budget} B ({:.2} GiB) too small for layer {layer_idx}: \
                         one expert needs {blob_bytes} B but per-layer budget is {per_layer_budget} B",
                        budget as f64 / GIB,
                    );
                }
                let used = (resident as u64) * blob_bytes;
                // Return the unused portion of this layer's allocation to the pool.
                // (Assignment, not `+=`: the pool already holds the carried remainder.)
                leftover = (per_layer_budget + leftover) - used;
                if resident < n_expert {
                    full_residency = false;
                }
                resident_experts_per_layer.push(resident);
            }
        }
    }
    Ok(ExpertResidencyPlan {
        budget_bytes,
        total_expert_bytes,
        resident_experts_per_layer,
        full_residency,
    })
}

/// MOD-83 Wave 3: pure residency lookup against an [`ExpertResidencyPlan`]. Returns
/// `true` iff `expert` lies in the resident prefix of `layer` (experts `0..resident`
/// are resident, in order). An out-of-range `layer` returns `false` rather than panicking.
pub fn expert_is_resident(plan: &ExpertResidencyPlan, layer: usize, expert: usize) -> bool {
    plan.resident_experts_per_layer
        .get(layer)
        .is_some_and(|&resident| expert < resident)
}

/// MOD-83 Wave 3: pure pointer-table construction for the executor residency layout.
/// The device blob holds ONLY the resident prefix of a layer's experts (in order), and
/// the host staging buffer holds ONLY the non-resident suffix (in order), so expert
/// `e < resident` maps to `device_base + e * blob_bytes` and expert `e >= resident`
/// maps to `host_base + (e - resident) * blob_bytes`. Full residency (`resident ==
/// n_expert`) degenerates to the legacy table `(0..n_expert).map(|e| device_base + e * blob_bytes)`.
pub fn build_expert_pointer_table(
    resident: usize,
    n_expert: usize,
    blob_bytes: usize,
    device_base: u64,
    host_base: u64,
) -> Vec<u64> {
    (0..n_expert)
        .map(|e| {
            if e < resident {
                device_base + (e as u64) * (blob_bytes as u64)
            } else {
                host_base + ((e - resident) as u64) * (blob_bytes as u64)
            }
        })
        .collect()
}

/// Parse `BARBATOS_MOE_EXPERT_BUDGET_GIB` (GiB, f64) into a byte budget.
/// Mirrors the warn-and-ignore discipline of `BARBATOS_MOE_M_TILE` in qwen4_executor.rs:
/// unset -> `None`; invalid or non-positive -> warn on stderr and `None` (unbounded).
fn expert_budget_bytes_from_env() -> Option<u64> {
    let raw = std::env::var("BARBATOS_MOE_EXPERT_BUDGET_GIB").ok()?;
    if raw.trim().is_empty() {
        return None;
    }
    match raw.trim().parse::<f64>() {
        Ok(gib) if gib.is_finite() && gib > 0.0 => Some((gib * GIB) as u64),
        _ => {
            eprintln!("[qwen4] ignoring invalid BARBATOS_MOE_EXPERT_BUDGET_GIB={raw}");
            None
        }
    }
}

pub struct Qwen4HcWeights {
    pub norm: DeviceBuf,                // F32 [4 * H] (+1 folded)
    pub down: Option<DeviceBuf>,        // BF16 [hc_lowrank, 4 * H] (when BARBATOS_QWEN4_BF16_HC=1)
    pub up: Option<DeviceBuf>,          // BF16 [4 * H, hc_lowrank] (when BARBATOS_QWEN4_BF16_HC=1)
    pub down_q8_soa: Option<DeviceBuf>, // Q8_0 SoA [hc_lowrank, 4 * H] (default: 2x faster HC + 3x faster prefill!)
    pub up_q8_soa: Option<DeviceBuf>,   // Q8_0 SoA [4 * H, hc_lowrank]
    pub inject: Option<DeviceBuf>,      // BF16 [4, 4 * H] (None for output_hc)
}

pub struct Qwen4GdnWeights {
    pub attn_qkv: DeviceBuf,                     // Q8_0 SoA [8192, 2048]
    pub attn_gate: DeviceBuf,                    // Q8_0 SoA [4096, 2048]
    pub ssm_out: Option<DeviceBuf>,              // Q8_0 SoA [2048, 4096] (None when NVFP4)
    pub ssm_out_nvfp4: Option<Nvfp4DenseMatrix>, // NVFP4 [2048, 4096]
    pub ssm_alpha: DeviceBuf, // Q8_0 SoA [32, 2048] (fused into 4-way q6_preq launch!)
    pub ssm_beta: DeviceBuf,  // Q8_0 SoA [32, 2048] (fused into 4-way q6_preq launch!)
    pub ssm_a: DeviceBuf,     // F32 [32] (-exp(A_log))
    pub ssm_dt_bias: DeviceBuf, // F32 [32]
    pub ssm_conv1d: DeviceBuf, // F32 [8192, 4]
    pub ssm_norm: DeviceBuf,  // F32 [128] (NO +1 offset!)
}

pub struct Qwen4QsaWeights {
    pub attn_q: DeviceBuf, // Q8_0 SoA [8192, 2048] (16 * [q(256)|gate(256)])
    pub attn_k: DeviceBuf, // Q8_0 SoA [512, 2048]
    pub attn_v: DeviceBuf, // Q8_0 SoA [512, 2048]
    pub attn_output: Option<DeviceBuf>, // Q8_0 SoA [2048, 4096] (None when NVFP4)
    pub attn_output_nvfp4: Option<Nvfp4DenseMatrix>, // NVFP4 [2048, 4096]
    pub attn_q_norm: DeviceBuf, // F32 [256] (+1 folded)
    pub attn_k_norm: DeviceBuf, // F32 [256] (+1 folded)
    pub idx_q_proj: DeviceBuf, // Q8_0 SoA [512, 2048] (fused into 5-way q6_preq launch!)
    pub idx_k_proj: DeviceBuf, // Q8_0 SoA [128, 2048] (fused into 5-way q6_preq launch!)
    pub idx_q_norm: DeviceBuf, // F32 [128] (+1 folded)
    pub idx_k_norm: DeviceBuf, // F32 [128] (+1 folded)
}

pub enum Qwen4MixerWeights {
    Gdn(Qwen4GdnWeights),
    Qsa(Qwen4QsaWeights),
}

pub struct Qwen4PleLayerWeights {
    pub key_proj: DeviceBuf,   // BF16 [8192, 2048]
    pub value_proj: DeviceBuf, // BF16 [2048, 2048]
    pub conv1d: DeviceBuf,     // F16 [8192, 4]
    pub norm_key: DeviceBuf,   // F32 [8192] (+1 folded)
    pub norm_query: DeviceBuf, // F32 [8192] (+1 folded)
    pub norm_conv: DeviceBuf,  // F32 [8192] (+1 folded)
    // Host-side exact PLE n-gram hashing parameters
    pub multipliers: [i64; 3],
    pub offsets: [i64; 16],
    pub vocab_sizes: [i64; 16],
}

pub struct Qwen4LayerWeights {
    pub layer: usize,
    pub hc_attn: Qwen4HcWeights,
    pub hc_ffn: Qwen4HcWeights,
    pub mixer: Qwen4MixerWeights,
    pub ple: Option<Qwen4PleLayerWeights>,
    pub ffn_gate_inp: DeviceBuf,           // BF16 [256, 2048]
    pub ffn_gate_shexp: Option<DeviceBuf>, // Q8_0 [512, 2048] (None when NVFP4)
    pub ffn_up_shexp: Option<DeviceBuf>,   // Q8_0 [512, 2048] (None when NVFP4)
    pub ffn_down_shexp: Option<DeviceBuf>, // Q8_0 [2048, 512] (None when NVFP4)
    pub ffn_gate_shexp_nvfp4: Option<Nvfp4DenseMatrix>,
    pub ffn_up_shexp_nvfp4: Option<Nvfp4DenseMatrix>,
    pub ffn_down_shexp_nvfp4: Option<Nvfp4DenseMatrix>,
    pub ffn_gate_inp_shexp: DeviceBuf, // BF16 [1, 2048]
    pub experts_quant_type: i32,       // 40 = NVFP4, 8 = Q8_0
    pub experts_blob: DeviceBuf,       // contiguous [n_expert * blob_bytes]
    pub expert_ptrs: DeviceBuf,        // [n_expert] u64 device pointers
    /// Wave 3: pinned host copy of the NON-resident expert suffix when a budget makes
    /// this layer partially resident; None = fully device-resident (legacy). Device
    /// kernels reach it via the expert_ptrs table (UVA zero-copy pinned memory).
    pub experts_host_staging: Option<barbatos_cuda_sys::PinnedBuf>,
}

/// Storage format for GPU-resident Qwen4 PLE n-gram table (ABI matches `barbatos_qwen4_ple_gather_f32`).
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PleGpuFormat {
    Q4_0 = 0,
    Q8_0 = 1,
    Bf16 = 2,
    Nvfp4 = 3,
}

impl PleGpuFormat {
    /// Bytes per 128-element PLE row for this GPU storage format.
    pub const fn row_bytes_128(self) -> usize {
        match self {
            PleGpuFormat::Q4_0 => 72,
            PleGpuFormat::Q8_0 => 136,
            PleGpuFormat::Bf16 => 256,
            PleGpuFormat::Nvfp4 => 72,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            PleGpuFormat::Q4_0 => "Q4_0",
            PleGpuFormat::Q8_0 => "Q8_0",
            PleGpuFormat::Bf16 => "BF16",
            PleGpuFormat::Nvfp4 => "NVFP4",
        }
    }
}

/// Parse `BARBATOS_QWEN4_PLE_VRAM_FMT` (`bf16` | `q8_0` | `nvfp4` | `q4_0`).
pub fn parse_ple_vram_fmt(raw: &str) -> Result<PleGpuFormat> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "bf16" => Ok(PleGpuFormat::Bf16),
        "q8_0" | "q8" => Ok(PleGpuFormat::Q8_0),
        "nvfp4" | "fp4" => Ok(PleGpuFormat::Nvfp4),
        "q4_0" | "q4" => Ok(PleGpuFormat::Q4_0),
        other => anyhow::bail!(
            "unsupported BARBATOS_QWEN4_PLE_VRAM_FMT='{other}' (expected bf16 | q8_0 | nvfp4 | q4_0)"
        ),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum PleVramPlan {
    DirectFile { path: String, format: PleGpuFormat },
    QuantizeBf16File { path: String, format: PleGpuFormat },
    PackDirect { format: PleGpuFormat },
    PackQuantizeBf16 { format: PleGpuFormat },
}

fn resolve_ple_vram_plan(
    ple_nvme_active: bool,
    ple_vram_flag: bool,
    vram_fmt: Option<PleGpuFormat>,
    bf16_file: Option<String>,
    q8_file: Option<String>,
    nvfp4_file: Option<String>,
    pack_row_bytes: usize,
) -> Result<Option<PleVramPlan>> {
    if ple_nvme_active {
        return Ok(None);
    }
    if !ple_vram_flag && bf16_file.is_none() && q8_file.is_none() && nvfp4_file.is_none() {
        return Ok(None);
    }
    if let Some(fmt) = vram_fmt {
        let plan = match fmt {
            PleGpuFormat::Nvfp4 => {
                if let Some(path) = nvfp4_file {
                    PleVramPlan::DirectFile {
                        path,
                        format: PleGpuFormat::Nvfp4,
                    }
                } else if let Some(path) = bf16_file {
                    PleVramPlan::QuantizeBf16File {
                        path,
                        format: PleGpuFormat::Nvfp4,
                    }
                } else if pack_row_bytes == 256 {
                    PleVramPlan::PackQuantizeBf16 {
                        format: PleGpuFormat::Nvfp4,
                    }
                } else {
                    anyhow::bail!(
                        "BARBATOS_QWEN4_PLE_VRAM_FMT=nvfp4 requires BARBATOS_QWEN4_PLE_NVFP4_FILE, \
                         BARBATOS_QWEN4_PLE_BF16_FILE, or a BF16 pack PLE section (pack has {pack_row_bytes} B/row)"
                    );
                }
            }
            PleGpuFormat::Q8_0 => {
                if let Some(path) = q8_file {
                    PleVramPlan::DirectFile {
                        path,
                        format: PleGpuFormat::Q8_0,
                    }
                } else if let Some(path) = bf16_file {
                    PleVramPlan::QuantizeBf16File {
                        path,
                        format: PleGpuFormat::Q8_0,
                    }
                } else if pack_row_bytes == 136 {
                    PleVramPlan::PackDirect {
                        format: PleGpuFormat::Q8_0,
                    }
                } else if pack_row_bytes == 256 {
                    PleVramPlan::PackQuantizeBf16 {
                        format: PleGpuFormat::Q8_0,
                    }
                } else {
                    anyhow::bail!(
                        "BARBATOS_QWEN4_PLE_VRAM_FMT=q8_0 requires BARBATOS_QWEN4_PLE_Q8_FILE, \
                         BARBATOS_QWEN4_PLE_BF16_FILE, or a Q8_0/BF16 pack PLE section (pack has {pack_row_bytes} B/row)"
                    );
                }
            }
            PleGpuFormat::Bf16 => {
                if let Some(path) = bf16_file {
                    PleVramPlan::DirectFile {
                        path,
                        format: PleGpuFormat::Bf16,
                    }
                } else if pack_row_bytes == 256 {
                    PleVramPlan::PackDirect {
                        format: PleGpuFormat::Bf16,
                    }
                } else {
                    anyhow::bail!(
                        "BARBATOS_QWEN4_PLE_VRAM_FMT=bf16 requires BARBATOS_QWEN4_PLE_BF16_FILE \
                         or a BF16 pack PLE section (pack has {pack_row_bytes} B/row)"
                    );
                }
            }
            PleGpuFormat::Q4_0 => {
                if let Some(path) = bf16_file {
                    PleVramPlan::QuantizeBf16File {
                        path,
                        format: PleGpuFormat::Q4_0,
                    }
                } else if pack_row_bytes == 72 {
                    PleVramPlan::PackDirect {
                        format: PleGpuFormat::Q4_0,
                    }
                } else if pack_row_bytes == 256 {
                    PleVramPlan::PackQuantizeBf16 {
                        format: PleGpuFormat::Q4_0,
                    }
                } else {
                    anyhow::bail!(
                        "BARBATOS_QWEN4_PLE_VRAM_FMT=q4_0 requires a Q4_0/BF16 pack PLE section \
                         or BARBATOS_QWEN4_PLE_BF16_FILE (pack has {pack_row_bytes} B/row)"
                    );
                }
            }
        };
        return Ok(Some(plan));
    }

    if let Some(path) = nvfp4_file {
        return Ok(Some(PleVramPlan::DirectFile {
            path,
            format: PleGpuFormat::Nvfp4,
        }));
    }
    if let Some(path) = q8_file {
        return Ok(Some(PleVramPlan::DirectFile {
            path,
            format: PleGpuFormat::Q8_0,
        }));
    }
    if let Some(path) = bf16_file {
        return Ok(Some(PleVramPlan::DirectFile {
            path,
            format: PleGpuFormat::Bf16,
        }));
    }
    let pack_fmt = match pack_row_bytes {
        256 => PleGpuFormat::Bf16,
        136 => PleGpuFormat::Q8_0,
        72 => PleGpuFormat::Q4_0,
        _ => return Ok(None),
    };
    Ok(Some(PleVramPlan::PackDirect { format: pack_fmt }))
}

const PLE_NVFP4_UE4M3: [f32; 127] = {
    let mut t = [0.0f32; 127];
    let mut b = 0usize;
    while b < 127 {
        let e = (b >> 3) & 15;
        let m = b & 7;
        t[b] = if e == 0 {
            (m as f32) * (1.0f32 / 512.0f32)
        } else {
            f32::from_bits(((e as u32 + 120u32) << 23) | ((m as u32) << 20))
        };
        b += 1;
    }
    t
};

const PLE_NVFP4_INV_UE4M3: [f32; 127] = {
    let mut t = [0.0f32; 127];
    let mut b = 1usize;
    while b < 127 {
        t[b] = 1.0f32 / PLE_NVFP4_UE4M3[b];
        b += 1;
    }
    t
};

const PLE_NVFP4_E2M1_MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
const PLE_NVFP4_CAND_OFFSETS: [i32; 8] = [0, 1, -1, 2, 3, 4, 5, -2];

#[inline]
fn ple_quant_worker_count(n_rows: usize) -> usize {
    if n_rows < 256 {
        return 1;
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 24)
        .min((n_rows / 64).max(1))
}

#[inline]
fn bf16_le_to_f32(lo: u8, hi: u8) -> f32 {
    f32::from_bits((u16::from_le_bytes([lo, hi]) as u32) << 16)
}

fn quantize_ple_bf16_slice_to_q8_0(bf16_bytes: &[u8], out_q8: &mut [u8]) {
    let n_rows = bf16_bytes.len() / 256;
    for r in 0..n_rows {
        let src_row = &bf16_bytes[r * 256..(r + 1) * 256];
        let dst_row = &mut out_q8[r * 136..(r + 1) * 136];
        for blk in 0..4usize {
            let mut vals = [0.0f32; 32];
            let mut amax = 0.0f32;
            let src_b = &src_row[blk * 64..(blk + 1) * 64];
            for j in 0..32usize {
                let v = bf16_le_to_f32(src_b[j * 2], src_b[j * 2 + 1]);
                vals[j] = v;
                let a = v.abs();
                if a > amax {
                    amax = a;
                }
            }
            let d_bits = f32_to_f16_bits(amax / 127.0);
            let d_f16 = nvfp4_dense::fp16_to_f32(d_bits);
            let inv_d = if d_f16 > 0.0 && d_f16.is_finite() {
                1.0 / d_f16
            } else {
                0.0
            };
            let dst_b = &mut dst_row[blk * 34..(blk + 1) * 34];
            let db = d_bits.to_le_bytes();
            dst_b[0] = db[0];
            dst_b[1] = db[1];
            for j in 0..32usize {
                let q = (vals[j] * inv_d).round().clamp(-127.0, 127.0) as i8;
                dst_b[2 + j] = q as u8;
            }
        }
    }
}

/// Quantize raw BF16 PLE rows (`[n_rows, 128]` = `n_rows * 256` bytes) into Q8_0
/// (`[n_rows, 4 blocks x 34 B]` = `n_rows * 136` bytes), matching `qwen4_ple_gather_q8_0_kernel`.
pub fn quantize_ple_bf16_rows_to_q8_0(bf16_bytes: &[u8], out_q8: &mut [u8]) -> Result<()> {
    if !bf16_bytes.len().is_multiple_of(256) {
        anyhow::bail!(
            "PLE BF16 input len {} not a multiple of 256 bytes/row",
            bf16_bytes.len()
        );
    }
    let n_rows = bf16_bytes.len() / 256;
    if out_q8.len() != n_rows * 136 {
        anyhow::bail!(
            "PLE Q8_0 output len {} != {} rows * 136",
            out_q8.len(),
            n_rows
        );
    }
    let workers = ple_quant_worker_count(n_rows);
    if workers <= 1 {
        quantize_ple_bf16_slice_to_q8_0(bf16_bytes, out_q8);
        return Ok(());
    }
    let chunk_rows = n_rows.div_ceil(workers);
    std::thread::scope(|s| {
        let mut out_rem = out_q8;
        let mut r0 = 0usize;
        while r0 < n_rows {
            let take = (n_rows - r0).min(chunk_rows);
            let src = &bf16_bytes[r0 * 256..(r0 + take) * 256];
            let (dst, next) = out_rem.split_at_mut(take * 136);
            out_rem = next;
            r0 += take;
            s.spawn(move || quantize_ple_bf16_slice_to_q8_0(src, dst));
        }
    });
    Ok(())
}

fn quantize_ple_bf16_slice_to_nvfp4(bf16_bytes: &[u8], out_nvfp4: &mut [u8]) {
    let n_rows = bf16_bytes.len() / 256;
    for r in 0..n_rows {
        let src_row = &bf16_bytes[r * 256..(r + 1) * 256];
        let dst_row = &mut out_nvfp4[r * 72..(r + 1) * 72];
        for blk in 0..2usize {
            let dst_b = &mut dst_row[blk * 36..(blk + 1) * 36];
            for sub in 0..4usize {
                let mut v = [0.0f32; 16];
                let mut abmax = 0.0f32;
                let src_s = &src_row[(blk * 64 + sub * 16) * 2..(blk * 64 + sub * 16 + 16) * 2];
                for j in 0..16usize {
                    let x = bf16_le_to_f32(src_s[j * 2], src_s[j * 2 + 1]);
                    v[j] = x;
                    let a = x.abs();
                    if a > abmax {
                        abmax = a;
                    }
                }
                if abmax.is_nan() || abmax <= 0.0 || !abmax.is_finite() {
                    dst_b[sub] = 0;
                    dst_b[4 + sub * 8..4 + sub * 8 + 8].fill(0);
                    continue;
                }
                let c0 = nvfp4_dense::ue4m3_round(abmax / 6.0) as i32;
                let mut best_err = f32::INFINITY;
                let mut best_code = c0.clamp(0, 126) as u8;
                for &delta in &PLE_NVFP4_CAND_OFFSETS {
                    let c = (c0 + delta).clamp(0, 126) as u8;
                    let sd = PLE_NVFP4_UE4M3[c as usize];
                    let inv = PLE_NVFP4_INV_UE4M3[c as usize];
                    let mut err = 0.0f32;
                    for &x in &v {
                        let q = nvfp4_dense::e2m1_round(x * inv);
                        let mag = PLE_NVFP4_E2M1_MAG[(q & 7) as usize] * sd;
                        let rec = if q & 8 != 0 { -mag } else { mag };
                        let diff = rec - x;
                        err += diff * diff;
                        if err >= best_err {
                            break;
                        }
                    }
                    if err < best_err {
                        best_err = err;
                        best_code = c;
                    }
                }
                dst_b[sub] = best_code;
                let inv = PLE_NVFP4_INV_UE4M3[best_code as usize];
                let mut q = [0u8; 16];
                for j in 0..16usize {
                    q[j] = nvfp4_dense::e2m1_round(v[j] * inv);
                }
                for j in 0..8usize {
                    dst_b[4 + sub * 8 + j] = (q[j] & 0x0f) | ((q[j + 8] & 0x0f) << 4);
                }
            }
        }
    }
}

/// Quantize raw BF16 PLE rows (`[n_rows, 128]` = `n_rows * 256` bytes) into NVFP4
/// (`[n_rows, 2 blocks x 36 B]` = `n_rows * 72` bytes, direct UE4M3 block-16 scales + E2M1 nibbles),
/// matching `qwen4_ple_gather_nvfp4_kernel`.
pub fn quantize_ple_bf16_rows_to_nvfp4(bf16_bytes: &[u8], out_nvfp4: &mut [u8]) -> Result<()> {
    if !bf16_bytes.len().is_multiple_of(256) {
        anyhow::bail!(
            "PLE BF16 input len {} not a multiple of 256 bytes/row",
            bf16_bytes.len()
        );
    }
    let n_rows = bf16_bytes.len() / 256;
    if out_nvfp4.len() != n_rows * 72 {
        anyhow::bail!(
            "PLE NVFP4 output len {} != {} rows * 72",
            out_nvfp4.len(),
            n_rows
        );
    }
    let workers = ple_quant_worker_count(n_rows);
    if workers <= 1 {
        quantize_ple_bf16_slice_to_nvfp4(bf16_bytes, out_nvfp4);
        return Ok(());
    }
    let chunk_rows = n_rows.div_ceil(workers);
    std::thread::scope(|s| {
        let mut out_rem = out_nvfp4;
        let mut r0 = 0usize;
        while r0 < n_rows {
            let take = (n_rows - r0).min(chunk_rows);
            let src = &bf16_bytes[r0 * 256..(r0 + take) * 256];
            let (dst, next) = out_rem.split_at_mut(take * 72);
            out_rem = next;
            r0 += take;
            s.spawn(move || quantize_ple_bf16_slice_to_nvfp4(src, dst));
        }
    });
    Ok(())
}

fn quantize_ple_bf16_slice_to_q4_0(bf16_bytes: &[u8], out_q4: &mut [u8]) {
    let n_rows = bf16_bytes.len() / 256;
    for r in 0..n_rows {
        let src_row = &bf16_bytes[r * 256..(r + 1) * 256];
        let dst_row = &mut out_q4[r * 72..(r + 1) * 72];
        for blk in 0..4usize {
            let mut vals = [0.0f32; 32];
            let mut amax = 0.0f32;
            let src_b = &src_row[blk * 64..(blk + 1) * 64];
            for j in 0..32usize {
                let v = bf16_le_to_f32(src_b[j * 2], src_b[j * 2 + 1]);
                vals[j] = v;
                let a = v.abs();
                if a > amax {
                    amax = a;
                }
            }
            let d_bits = f32_to_f16_bits(amax / 7.0);
            let d_f16 = nvfp4_dense::fp16_to_f32(d_bits);
            let inv_d = if d_f16 > 0.0 && d_f16.is_finite() {
                1.0 / d_f16
            } else {
                0.0
            };
            let dst_b = &mut dst_row[blk * 18..(blk + 1) * 18];
            let db = d_bits.to_le_bytes();
            dst_b[0] = db[0];
            dst_b[1] = db[1];
            for j in 0..16usize {
                let lo = ((vals[j] * inv_d).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                let hi = ((vals[j + 16] * inv_d).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                dst_b[2 + j] = (lo & 0x0f) | ((hi & 0x0f) << 4);
            }
        }
    }
}

/// Quantize raw BF16 PLE rows (`n_rows * 256` bytes) into Q4_0 (`n_rows * 72` bytes),
/// matching `qwen4_ple_gather_q4_0_kernel`.
pub fn quantize_ple_bf16_rows_to_q4_0(bf16_bytes: &[u8], out_q4: &mut [u8]) -> Result<()> {
    if !bf16_bytes.len().is_multiple_of(256) {
        anyhow::bail!(
            "PLE BF16 input len {} not a multiple of 256 bytes/row",
            bf16_bytes.len()
        );
    }
    let n_rows = bf16_bytes.len() / 256;
    if out_q4.len() != n_rows * 72 {
        anyhow::bail!(
            "PLE Q4_0 output len {} != {} rows * 72",
            out_q4.len(),
            n_rows
        );
    }
    let workers = ple_quant_worker_count(n_rows);
    if workers <= 1 {
        quantize_ple_bf16_slice_to_q4_0(bf16_bytes, out_q4);
        return Ok(());
    }
    let chunk_rows = n_rows.div_ceil(workers);
    std::thread::scope(|s| {
        let mut out_rem = out_q4;
        let mut r0 = 0usize;
        while r0 < n_rows {
            let take = (n_rows - r0).min(chunk_rows);
            let src = &bf16_bytes[r0 * 256..(r0 + take) * 256];
            let (dst, next) = out_rem.split_at_mut(take * 72);
            out_rem = next;
            r0 += take;
            s.spawn(move || quantize_ple_bf16_slice_to_q4_0(src, dst));
        }
    });
    Ok(())
}

/// Decode one 136-byte Q8_0 PLE row into 128 f32 elements (bit-exact match to GPU kernel).
pub fn dequantize_ple_q8_0_row(row_bytes: &[u8], out: &mut [f32; 128]) {
    debug_assert_eq!(row_bytes.len(), 136);
    for blk in 0..4usize {
        let b = &row_bytes[blk * 34..(blk + 1) * 34];
        let d = nvfp4_dense::fp16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        let base = blk * 32;
        for j in 0..32usize {
            out[base + j] = (b[2 + j] as i8) as f32 * d;
        }
    }
}

/// Decode one 72-byte NVFP4 PLE row into 128 f32 elements (bit-exact match to GPU kernel).
pub fn dequantize_ple_nvfp4_row(row_bytes: &[u8], out: &mut [f32; 128]) {
    debug_assert_eq!(row_bytes.len(), 72);
    for blk in 0..2usize {
        let b = &row_bytes[blk * 36..(blk + 1) * 36];
        let blk_base = blk * 64;
        for sub in 0..4usize {
            let sc = nvfp4_dense::ue4m3_to_f32(b[sub] & 0x7f);
            let sub_base = blk_base + sub * 16;
            for j in 0..8usize {
                let byte = b[4 + sub * 8 + j];
                out[sub_base + j] = nvfp4_dense::e2m1_to_f32(byte & 0x0f) * sc;
                out[sub_base + j + 8] = nvfp4_dense::e2m1_to_f32(byte >> 4) * sc;
            }
        }
    }
}

/// Optional GPU-resident Q4_0 / Q8_0 / BF16 / NVFP4 PLE n-gram table
/// (`BARBATOS_QWEN4_PLE_VRAM=1`, `BARBATOS_QWEN4_PLE_BF16_FILE`, `BARBATOS_QWEN4_PLE_Q8_FILE`,
/// or `BARBATOS_QWEN4_PLE_NVFP4_FILE`, with optional `BARBATOS_QWEN4_PLE_VRAM_FMT`).
/// Eliminates CPU random DRAM gathers + pageable H2D copies on every decode/Batch/BatchSpec/prefill step
/// and frees the 10.73 GiB anonymous host RAM PLE cache.
pub struct Qwen4PleGpuTable {
    pub buf: DeviceBuf,
    pub total_rows: u64,
    pub dim: usize,
    pub row_bytes: usize,
    pub format: PleGpuFormat,
}

pub struct Qwen4Weights {
    pub pack: Arc<BasaltContainer>,
    pub geometry: Qwen4ModelGeometry,
    /// GPU BF16 embedding table (`[248320, 2048]`), or `None` when CPU/mmap-offloaded
    /// (e.g., Q8_0 `token_embd.weight` or `BARBATOS_QWEN4_CPU_EMBED=1`, saving 515..1017 MiB VRAM).
    pub token_embd: Option<DeviceBuf>,
    pub output: Option<DeviceBuf>, // BF16 [248320, 2048] (when BARBATOS_QWEN4_BF16_HEAD=1)
    pub output_q8_soa: Option<DeviceBuf>, // Q8_0 SoA [248320, 2048] (540 MB vs 1017 MB BF16, 2x faster lm_head!)
    pub output_nvfp4: Option<Nvfp4DenseMatrix>, // NVFP4 [248320, 2048] (when BARBATOS_QWEN4_NVFP4_LM_HEAD=1)
    pub output_hc: Qwen4HcWeights,
    pub layers: Vec<Qwen4LayerWeights>,
    /// Host copy of immutable base GPU pointers `[n_layers][n_expert]` for live `BARBRSI2` overlays.
    pub base_expert_ptrs: Vec<Vec<u64>>,
    pub total_vram_bytes: usize,
    /// MOD-83 Wave 2: loader-computed expert residency plan consumed from
    /// `BARBATOS_MOE_EXPERT_BUDGET_GIB` (hardware profile `moe_expert_budget_gib`).
    /// Wave 3: the loader now honors the plan -- partial layers keep only their
    /// resident expert prefix on device and stage the non-resident suffix in pinned
    /// host memory ([`Qwen4LayerWeights::experts_host_staging`]), reached by the
    /// executor exclusively through the per-layer expert_ptrs table.
    pub expert_residency: ExpertResidencyPlan,
    /// Vision tower (Qwen3-VL ViT + merger, Phase 2), uploaded when the
    /// pack enumerates a `vision/mmproj` section (Phase 1 loader
    /// support). `None` for text-only packs, whose load behavior is
    /// unchanged.
    pub vision: Option<crate::qwen4::vision::Qwen4VisionTower>,
    /// Optional GPU-resident PLE table (`BARBATOS_QWEN4_PLE_VRAM=1`).
    pub ple_table_gpu: Option<Qwen4PleGpuTable>,
}

#[inline]
fn f32_to_f16_bits(v: f32) -> u16 {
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

/// Upload an AoS Q8_0 (or per-row scaled `dense_i8`) tensor repacked into SoA `[qs_all | ds_all]`
/// for 128-bit `int4` coalesced loads, Blackwell PDL, and 256-thread SMEM-tiled `tile64` INT8 Tensor Core MMA.
pub(crate) fn upload_q8_0_soa_tensor(
    pack: &BasaltContainer,
    name: &str,
    stream: &CudaStream,
) -> Result<(DeviceBuf, usize)> {
    let soa = if let Some(spec) = pack.tensor_meta(name) {
        let bytes = spec.bytes as usize;
        if !bytes.is_multiple_of(34) {
            anyhow::bail!("Q8_0 tensor '{name}' byte len {bytes} not divisible by 34");
        }
        let mut raw = vec![0u8; bytes];
        pack.read_tensor_into(name, &mut raw)
            .with_context(|| format!("reading tensor '{name}'"))?;

        let n_blocks = bytes / 34;
        let qs_total = n_blocks * 32;
        let mut soa = vec![0u8; bytes];
        let (qs_dst, ds_dst) = soa.split_at_mut(qs_total);
        for b in 0..n_blocks {
            let s = &raw[b * 34..(b + 1) * 34];
            ds_dst[b * 2] = s[0];
            ds_dst[b * 2 + 1] = s[1];
            qs_dst[b * 32..(b + 1) * 32].copy_from_slice(&s[2..34]);
        }
        soa
    } else if pack.dense_i8_tensor(name).is_some() {
        pack.read_dense_i8_as_q8_0_soa(name)
            .with_context(|| format!("reading dense_i8 tensor '{name}'"))?
    } else {
        anyhow::bail!("missing Qwen4 Q8_0 / dense_i8 tensor '{name}'");
    };

    let bytes = soa.len();
    let mut dev = DeviceBuf::alloc(bytes)?;
    dev.copy_from_host_async(&soa, stream)?;
    stream.sync()?;
    Ok((dev, bytes))
}

/// Convert a Q8_0 / dense_i8 / BF16 / F32 tensor into NVFP4 on CPU and upload it to GPU,
/// recording Q8_0-vs-NVFP4 byte stats. `rows` is out_dim, `cols` is in_dim.
fn upload_nvfp4_dense_tensor(
    pack: &BasaltContainer,
    name: &str,
    rows: usize,
    cols: usize,
    stream: &CudaStream,
    stats: &mut Nvfp4LoadStats,
) -> Result<(Nvfp4DenseMatrix, usize)> {
    let t0 = std::time::Instant::now();
    let (packed, global_scale) = if let Some(spec) = pack.tensor_meta(name) {
        let bytes = spec.bytes as usize;
        if spec.type_id == 8 {
            // Raw GGML Q8_0 AoS `[rows][cols/32][34]`.
            let mut raw = vec![0u8; bytes];
            pack.read_tensor_into(name, &mut raw)
                .with_context(|| format!("reading Q8_0 tensor '{name}'"))?;
            nvfp4_dense::q8_0_aos_to_nvfp4_blocks(&raw, rows, cols)
                .map_err(|e| anyhow!("NVFP4 convert '{name}': {e}"))?
        } else if spec.type_id == 30 {
            // BF16 `[rows, cols]` -> f32 -> NVFP4 (single f32 matrix).
            let need = rows
                .checked_mul(cols)
                .and_then(|n| n.checked_mul(2))
                .ok_or_else(|| anyhow!("tensor '{name}' BF16 size overflow ({rows}x{cols})"))?;
            if bytes != need {
                anyhow::bail!("tensor '{name}' bytes {bytes} != expected BF16 {need}");
            }
            let mut raw = vec![0u8; bytes];
            pack.read_tensor_into(name, &mut raw)
                .with_context(|| format!("reading BF16 tensor '{name}'"))?;
            let mut vals = Vec::with_capacity(rows * cols);
            vals.extend(
                raw.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)),
            );
            nvfp4_dense::f32_to_nvfp4_blocks(&vals, rows, cols)
                .map_err(|e| anyhow!("NVFP4 convert '{name}': {e}"))?
        } else if spec.type_id == 0 {
            // F32 `[rows, cols]`.
            let need = rows
                .checked_mul(cols)
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(|| anyhow!("tensor '{name}' F32 size overflow ({rows}x{cols})"))?;
            if bytes != need {
                anyhow::bail!("tensor '{name}' bytes {bytes} != expected F32 {need}");
            }
            let mut raw = vec![0u8; bytes];
            pack.read_tensor_into(name, &mut raw)
                .with_context(|| format!("reading F32 tensor '{name}'"))?;
            let vals: Vec<f32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            nvfp4_dense::f32_to_nvfp4_blocks(&vals, rows, cols)
                .map_err(|e| anyhow!("NVFP4 convert '{name}': {e}"))?
        } else {
            anyhow::bail!(
                "NVFP4 dense conversion of '{name}': unsupported type_id {} (dtype '{}')",
                spec.type_id,
                spec.dtype_name
            );
        }
    } else if let Some(spec) = pack.dense_i8_tensor(name) {
        if spec.out_dim != rows || spec.in_dim != cols {
            anyhow::bail!(
                "dense_i8 '{name}' shape {}x{} != expected {rows}x{cols}",
                spec.out_dim,
                spec.in_dim
            );
        }
        let soa = pack
            .read_dense_i8_as_q8_0_soa(name)
            .with_context(|| format!("reading dense_i8 tensor '{name}'"))?;
        nvfp4_dense::q8_0_soa_to_nvfp4_blocks(&soa, rows, cols)
            .map_err(|e| anyhow!("NVFP4 convert '{name}': {e}"))?
    } else {
        anyhow::bail!("missing NVFP4-convertible tensor '{name}'");
    };

    let q8_bytes = nvfp4_dense::q8_0_bytes(rows, cols)
        .map_err(|e| anyhow!("Q8_0 byte size for '{name}': {e}"))?;
    let nv_bytes = packed.len();
    let mut dev = DeviceBuf::alloc(nv_bytes)?;
    dev.copy_from_host_async(&packed, stream)?;
    stream.sync()?;
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    stats.matrices += 1;
    stats.q8_bytes += q8_bytes;
    stats.nvfp4_bytes += nv_bytes as u64;
    stats.convert_ms += ms;
    eprintln!(
        "[qwen4] NVFP4 dense '{name}' {rows}x{cols}: Q8_0 {:.1} MiB -> NVFP4 {:.1} MiB in {:.1} ms",
        q8_bytes as f64 / (1024.0 * 1024.0),
        nv_bytes as f64 / (1024.0 * 1024.0),
        ms,
    );
    Ok((
        Nvfp4DenseMatrix {
            buf: dev,
            global_scale,
            out_dim: rows,
            in_dim: cols,
        },
        nv_bytes,
    ))
}

/// Parallel CPU quantization of BF16 tensor (`[rows, cols]`) -> Q8_0 SoA `[qs_all | ds_all]`
/// (falls back directly to `upload_q8_0_soa_tensor` if the pack already stores the tensor as Q8_0 or `dense_i8`).
pub(crate) fn upload_bf16_as_q8_0_soa(
    pack: &BasaltContainer,
    name: &str,
    rows: usize,
    cols: usize,
    stream: &CudaStream,
) -> Result<(DeviceBuf, usize)> {
    if cols == 0 || !cols.is_multiple_of(32) {
        anyhow::bail!("tensor '{name}' cols={cols} must be a positive multiple of 32 for Q8_0 SoA");
    }
    let Some(spec) = pack.tensor_meta(name) else {
        if pack.dense_i8_tensor(name).is_some() {
            return upload_q8_0_soa_tensor(pack, name, stream);
        }
        anyhow::bail!("missing BF16 tensor '{name}'");
    };
    if spec.type_id == 8 {
        return upload_q8_0_soa_tensor(pack, name, stream);
    }
    let expected_bf16 = rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| anyhow!("tensor '{name}' BF16 byte size overflow ({rows}x{cols})"))?;
    if spec.bytes as usize != expected_bf16 {
        anyhow::bail!(
            "tensor '{name}' bytes {} != expected BF16 {}",
            spec.bytes,
            expected_bf16
        );
    }
    let mut raw = vec![0u8; expected_bf16];
    pack.read_tensor_into(name, &mut raw)?;

    let blocks_per_row = cols / 32;
    let total_blocks = rows * blocks_per_row;
    let qs_total = total_blocks * 32;
    let soa_bytes = total_blocks * 34;
    let mut soa = vec![0u8; soa_bytes];
    let (qs_all, ds_all) = soa.split_at_mut(qs_total);

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().min(24))
        .unwrap_or(8);
    let rows_per_chunk = rows.div_ceil(n_threads);
    let raw_ref = &raw;
    let has_non_finite = AtomicBool::new(false);
    let has_non_finite_ref = &has_non_finite;

    std::thread::scope(|s| {
        let mut qs_rem = qs_all;
        let mut ds_rem = ds_all;
        for t in 0..n_threads {
            let r0 = t * rows_per_chunk;
            if r0 >= rows {
                break;
            }
            let r1 = (r0 + rows_per_chunk).min(rows);
            let nr = r1 - r0;
            let (qs_chunk, qs_next) = qs_rem.split_at_mut(nr * cols);
            let (ds_chunk, ds_next) = ds_rem.split_at_mut(nr * blocks_per_row * 2);
            qs_rem = qs_next;
            ds_rem = ds_next;
            s.spawn(move || {
                for lr in 0..nr {
                    if has_non_finite_ref.load(Ordering::Relaxed) {
                        return;
                    }
                    let gr = r0 + lr;
                    let src_row = &raw_ref[gr * cols * 2..(gr + 1) * cols * 2];
                    for b in 0..blocks_per_row {
                        let c0 = b * 32;
                        let mut vals = [0.0f32; 32];
                        let mut amax = 0.0f32;
                        for (j, slot) in vals.iter_mut().enumerate() {
                            let idx = (c0 + j) * 2;
                            let u = u16::from_le_bytes([src_row[idx], src_row[idx + 1]]);
                            let f = f32::from_bits((u as u32) << 16);
                            if !f.is_finite() {
                                has_non_finite_ref.store(true, Ordering::Relaxed);
                                return;
                            }
                            *slot = f;
                            let af = f.abs();
                            if af > amax {
                                amax = af;
                            }
                        }
                        let d = amax / 127.0;
                        let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
                        let d16 = f32_to_f16_bits(d).to_le_bytes();
                        let bi = lr * blocks_per_row + b;
                        ds_chunk[bi * 2] = d16[0];
                        ds_chunk[bi * 2 + 1] = d16[1];
                        let qout = &mut qs_chunk[bi * 32..(bi + 1) * 32];
                        for j in 0..32 {
                            let q = (vals[j] * inv_d).round().clamp(-127.0, 127.0) as i8;
                            qout[j] = q as u8;
                        }
                    }
                }
            });
        }
    });

    if has_non_finite.load(Ordering::Relaxed) {
        anyhow::bail!("BF16 tensor '{name}' contains NaN/Inf weight values");
    }

    let mut dev = DeviceBuf::alloc(soa_bytes)?;
    dev.copy_from_host_async(&soa, stream)?;
    stream.sync()?;
    Ok((dev, soa_bytes))
}

pub(crate) fn upload_tensor(
    pack: &BasaltContainer,
    name: &str,
    stream: &CudaStream,
) -> Result<(DeviceBuf, usize)> {
    let spec = pack
        .tensor_meta(name)
        .ok_or_else(|| anyhow!("missing Qwen4 tensor '{name}'"))?;
    let bytes = spec.bytes as usize;
    let mut host = vec![0u8; bytes];
    pack.read_tensor_into(name, &mut host)
        .with_context(|| format!("reading tensor '{name}'"))?;
    let mut dev = DeviceBuf::alloc(bytes)?;
    dev.copy_from_host_async(&host, stream)?;
    stream.sync()?;
    Ok((dev, bytes))
}

fn read_i64_vec(pack: &BasaltContainer, name: &str, expected: usize) -> Result<Vec<i64>> {
    let spec = pack
        .tensor_meta(name)
        .ok_or_else(|| anyhow!("missing I64 tensor '{name}'"))?;
    let mut raw = vec![0u8; spec.bytes as usize];
    pack.read_tensor_into(name, &mut raw)?;
    if raw.len() != expected * 8 {
        anyhow::bail!("tensor '{name}' byte len {} != {}", raw.len(), expected * 8);
    }
    let mut out = Vec::with_capacity(expected);
    for c in raw.as_chunks::<8>().0 {
        out.push(i64::from_le_bytes(*c));
    }
    Ok(out)
}

impl Qwen4Weights {
    pub fn load(pack: Arc<BasaltContainer>, stream: &CudaStream) -> Result<Self> {
        let g = pack
            .qwen4_geometry()
            .ok_or_else(|| anyhow!("pack is not qwen4_moe"))?
            .clone();
        if g.full_pattern.len() < g.n_layers {
            anyhow::bail!(
                "Qwen4 full_pattern len {} < n_layers {}",
                g.full_pattern.len(),
                g.n_layers
            );
        }
        if let Some(ref ple_spec) = g.ple {
            if ple_spec.layer_idx >= g.n_layers {
                anyhow::bail!(
                    "Qwen4 PLE layer_idx={} >= n_layers={}",
                    ple_spec.layer_idx,
                    g.n_layers
                );
            }
        }
        let mut vram = 0usize;
        let nvfp4_dense_on = crate::qwen4::qwen4_nvfp4_dense();
        let nvfp4_lm_head_on = crate::qwen4::qwen4_nvfp4_dense_lm_head();
        let mut nvfp4_stats = Nvfp4LoadStats::default();
        if nvfp4_dense_on || nvfp4_lm_head_on {
            eprintln!(
                "[qwen4] NVFP4 dense enabled: layers={} lm_head={}",
                nvfp4_dense_on, nvfp4_lm_head_on
            );
        }

        let te_spec = pack
            .tensor_meta("token_embd.weight")
            .ok_or_else(|| anyhow!("missing Qwen4 tensor 'token_embd.weight'"))?;
        let cpu_embed = te_spec.type_id != 30
            || std::env::var("BARBATOS_QWEN4_CPU_EMBED")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false);
        let token_embd = if cpu_embed {
            None
        } else {
            let (te, b) = upload_tensor(&pack, "token_embd.weight", stream)?;
            vram += b;
            Some(te)
        };
        let out_is_q8 = pack
            .tensor_meta("output.weight")
            .map(|s| s.type_id == 8)
            .unwrap_or(false);
        let force_bf16_head = !out_is_q8
            && std::env::var("BARBATOS_QWEN4_BF16_HEAD")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false);
        let (output, output_q8_soa, output_nvfp4) = if nvfp4_lm_head_on {
            let (m, bo) = upload_nvfp4_dense_tensor(
                &pack,
                "output.weight",
                g.n_vocab,
                g.n_embd,
                stream,
                &mut nvfp4_stats,
            )?;
            vram += bo;
            (None, None, Some(m))
        } else if force_bf16_head {
            let (out_bf, bo) = upload_tensor(&pack, "output.weight", stream)?;
            vram += bo;
            (Some(out_bf), None, None)
        } else {
            let (out_q8, bo) =
                upload_bf16_as_q8_0_soa(&pack, "output.weight", g.n_vocab, g.n_embd, stream)?;
            vram += bo;
            (None, Some(out_q8), None)
        };

        let force_bf16_hc = std::env::var("BARBATOS_QWEN4_BF16_HC")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let load_hc = |norm_name: &str,
                       down_name: &str,
                       up_name: &str,
                       inj_name: Option<&str>|
         -> Result<(Qwen4HcWeights, usize)> {
            load_hc_weights(
                &pack,
                stream,
                force_bf16_hc,
                &g,
                norm_name,
                down_name,
                up_name,
                inj_name,
            )
        };

        let (output_hc, b_ohc) = load_hc(
            "output_hc_norm.weight",
            "output_hc_down.weight",
            "output_hc_up.weight",
            None,
        )?;
        vram += b_ohc;

        // MOD-83 Wave 2: expert-budget residency plan, computed BEFORE any big allocation.
        // Cheap metadata pre-pass over the pack spec (`expert_layer` reads the pre-parsed
        // experts vector only -- no tensor data is loaded twice here).
        let layer_specs: Vec<(usize, usize)> = (0..g.n_layers)
            .map(|l| {
                let espec = pack
                    .expert_layer(l)
                    .ok_or_else(|| anyhow!("missing expert_layer {l}"))?;
                Ok((g.n_expert, espec.blob_bytes as usize))
            })
            .collect::<Result<Vec<_>>>()?;
        let expert_residency = expert_residency_plan(expert_budget_bytes_from_env(), &layer_specs)?;
        eprintln!(
            "[qwen4] moe expert budget={} total_expert_gib={:.2} residency={} first_layer_resident={} last_layer_resident={}",
            match expert_residency.budget_bytes {
                Some(b) => format!("{:.2} GiB", b as f64 / GIB),
                None => "unbounded".to_string(),
            },
            expert_residency.total_expert_bytes as f64 / GIB,
            if expert_residency.full_residency {
                "full"
            } else {
                "partial"
            },
            expert_residency.resident_experts_per_layer.first().copied().unwrap_or(0),
            expert_residency.resident_experts_per_layer.last().copied().unwrap_or(0),
        );

        let mut layers = Vec::with_capacity(g.n_layers);
        let mut base_expert_ptrs = Vec::with_capacity(g.n_layers);
        let whole_layers: usize = if let Ok(v) = std::env::var("BARBATOS_METAL_WHOLE_EXPERT_LAYERS")
        {
            v.parse::<usize>().unwrap_or(0)
        } else if cfg!(target_os = "macos") {
            // Auto-select whole-layer MTLResidencySet count within recommendedMaxWorkingSetSize
            // (eliminates per-layer CPU-GPU syncs & per-dispatch useResource IOMMU wiring).
            let ws_total = barbatos_cuda_sys::mem_info(0)
                .map(|(_free, total)| total as usize)
                .unwrap_or(0);
            let reserve_gib =
                if std::env::var("BARBATOS_QWEN4_DFLASH2_RESERVE").as_deref() == Ok("1") {
                    2.15
                } else {
                    0.75
                };
            // Dense weights across 40 layers (~1.76 GiB) + already-loaded embeddings/head (`vram`) + reserve
            let est_dense_bytes = vram + (g.n_layers * 45 * 1024 * 1024);
            let reserve_bytes = (reserve_gib * GIB) as usize;
            let budget = ws_total.saturating_sub(est_dense_bytes + reserve_bytes);
            let mut acc = 0usize;
            let mut count = 0usize;
            for &(n_exp, b_sz) in &layer_specs {
                let lb = n_exp * b_sz;
                if acc + lb <= budget {
                    acc += lb;
                    count += 1;
                } else {
                    break;
                }
            }
            count
        } else {
            0
        };
        if cfg!(target_os = "macos") && whole_layers > 0 {
            eprintln!(
                "[qwen4] metal MTLResidencySet whole-layer experts={whole_layers}/{} (sparse slabs={})",
                g.n_layers,
                g.n_layers.saturating_sub(whole_layers),
            );
        }
        for l in 0..g.n_layers {
            let pfx = format!("blk.{l}");
            let (hc_attn, b_ha) = load_hc(
                &format!("{pfx}.hc_attn_norm.weight"),
                &format!("{pfx}.hc_attn_down.weight"),
                &format!("{pfx}.hc_attn_up.weight"),
                Some(&format!("{pfx}.hc_attn_inject.weight")),
            )?;
            let (hc_ffn, b_hf) = load_hc(
                &format!("{pfx}.hc_ffn_norm.weight"),
                &format!("{pfx}.hc_ffn_down.weight"),
                &format!("{pfx}.hc_ffn_up.weight"),
                Some(&format!("{pfx}.hc_ffn_inject.weight")),
            )?;
            vram += b_ha + b_hf;

            let mixer = if g.full_pattern[l] {
                let (attn_q, b1) =
                    upload_q8_0_soa_tensor(&pack, &format!("{pfx}.attn_q.weight"), stream)?;
                let (attn_k, b2) =
                    upload_q8_0_soa_tensor(&pack, &format!("{pfx}.attn_k.weight"), stream)?;
                let (attn_v, b3) =
                    upload_q8_0_soa_tensor(&pack, &format!("{pfx}.attn_v.weight"), stream)?;
                let (attn_output, attn_output_nvfp4, b4) = if nvfp4_dense_on {
                    let (m, b) = upload_nvfp4_dense_tensor(
                        &pack,
                        &format!("{pfx}.attn_output.weight"),
                        g.n_embd,
                        g.n_head * g.head_dim,
                        stream,
                        &mut nvfp4_stats,
                    )?;
                    (None, Some(m), b)
                } else {
                    let (buf, b) = upload_q8_0_soa_tensor(
                        &pack,
                        &format!("{pfx}.attn_output.weight"),
                        stream,
                    )?;
                    (Some(buf), None, b)
                };
                let (attn_q_norm, b5) =
                    upload_tensor(&pack, &format!("{pfx}.attn_q_norm.weight"), stream)?;
                let (attn_k_norm, b6) =
                    upload_tensor(&pack, &format!("{pfx}.attn_k_norm.weight"), stream)?;
                let (idx_q_proj, b7) = upload_bf16_as_q8_0_soa(
                    &pack,
                    &format!("{pfx}.indexer.q_proj.weight"),
                    g.indexer_n_heads * g.indexer_head_dim,
                    g.n_embd,
                    stream,
                )?;
                let (idx_k_proj, b8) = upload_bf16_as_q8_0_soa(
                    &pack,
                    &format!("{pfx}.indexer.k_proj.weight"),
                    g.indexer_head_dim,
                    g.n_embd,
                    stream,
                )?;
                let (idx_q_norm, b9) =
                    upload_tensor(&pack, &format!("{pfx}.indexer.q_norm.weight"), stream)?;
                let (idx_k_norm, b10) =
                    upload_tensor(&pack, &format!("{pfx}.indexer.k_norm.weight"), stream)?;
                vram += b1 + b2 + b3 + b4 + b5 + b6 + b7 + b8 + b9 + b10;
                Qwen4MixerWeights::Qsa(Qwen4QsaWeights {
                    attn_q,
                    attn_k,
                    attn_v,
                    attn_output,
                    attn_output_nvfp4,
                    attn_q_norm,
                    attn_k_norm,
                    idx_q_proj,
                    idx_k_proj,
                    idx_q_norm,
                    idx_k_norm,
                })
            } else {
                let (attn_qkv, b1) =
                    upload_q8_0_soa_tensor(&pack, &format!("{pfx}.attn_qkv.weight"), stream)?;
                let (attn_gate, b2) =
                    upload_q8_0_soa_tensor(&pack, &format!("{pfx}.attn_gate.weight"), stream)?;
                let (ssm_out, ssm_out_nvfp4, b3) = if nvfp4_dense_on {
                    let (m, b) = upload_nvfp4_dense_tensor(
                        &pack,
                        &format!("{pfx}.ssm_out.weight"),
                        g.n_embd,
                        g.ssm_val_heads * g.ssm_head_dim,
                        stream,
                        &mut nvfp4_stats,
                    )?;
                    (None, Some(m), b)
                } else {
                    let (buf, b) =
                        upload_q8_0_soa_tensor(&pack, &format!("{pfx}.ssm_out.weight"), stream)?;
                    (Some(buf), None, b)
                };
                let (ssm_alpha, b4) = upload_bf16_as_q8_0_soa(
                    &pack,
                    &format!("{pfx}.ssm_alpha.weight"),
                    g.ssm_val_heads,
                    g.n_embd,
                    stream,
                )?;
                let (ssm_beta, b5) = upload_bf16_as_q8_0_soa(
                    &pack,
                    &format!("{pfx}.ssm_beta.weight"),
                    g.ssm_val_heads,
                    g.n_embd,
                    stream,
                )?;
                let (ssm_a, b6) = upload_tensor(&pack, &format!("{pfx}.ssm_a"), stream)?;
                let (ssm_dt_bias, b7) =
                    upload_tensor(&pack, &format!("{pfx}.ssm_dt.bias"), stream)?;
                let (ssm_conv1d, b8) =
                    upload_tensor(&pack, &format!("{pfx}.ssm_conv1d.weight"), stream)?;
                let (ssm_norm, b9) =
                    upload_tensor(&pack, &format!("{pfx}.ssm_norm.weight"), stream)?;
                vram += b1 + b2 + b3 + b4 + b5 + b6 + b7 + b8 + b9;
                Qwen4MixerWeights::Gdn(Qwen4GdnWeights {
                    attn_qkv,
                    attn_gate,
                    ssm_out,
                    ssm_out_nvfp4,
                    ssm_alpha,
                    ssm_beta,
                    ssm_a,
                    ssm_dt_bias,
                    ssm_conv1d,
                    ssm_norm,
                })
            };

            let ple = if pack.tensor_meta(&format!("{pfx}.ple_key.weight")).is_some() {
                let (key_proj, b1) =
                    upload_tensor(&pack, &format!("{pfx}.ple_key.weight"), stream)?;
                let (value_proj, b2) =
                    upload_tensor(&pack, &format!("{pfx}.ple_value.weight"), stream)?;
                let (conv1d, b3) =
                    upload_tensor(&pack, &format!("{pfx}.ple_conv1d.weight"), stream)?;
                let (norm_key, b4) =
                    upload_tensor(&pack, &format!("{pfx}.ple_norm_key.weight"), stream)?;
                let (norm_query, b5) =
                    upload_tensor(&pack, &format!("{pfx}.ple_norm_query.weight"), stream)?;
                let (norm_conv, b6) =
                    upload_tensor(&pack, &format!("{pfx}.ple_norm_conv.weight"), stream)?;
                vram += b1 + b2 + b3 + b4 + b5 + b6;
                let ple_spec = g.ple.as_ref().ok_or_else(|| {
                    anyhow!("layer {l} has PLE weights but geometry.ple metadata is missing")
                })?;
                let mult = if pack
                    .tensor_meta(&format!("{pfx}.ple_multipliers"))
                    .is_some()
                {
                    let v = read_i64_vec(&pack, &format!("{pfx}.ple_multipliers"), 3)?;
                    [v[0], v[1], v[2]]
                } else {
                    ple_spec
                        .multipliers
                        .ok_or_else(|| anyhow!("missing PLE multipliers in tensors and gguf_kv"))?
                };
                let offs: [i64; 16] = if pack.tensor_meta(&format!("{pfx}.ple_offsets")).is_some() {
                    read_i64_vec(&pack, &format!("{pfx}.ple_offsets"), 16)?
                        .try_into()
                        .unwrap()
                } else {
                    ple_spec
                        .offsets
                        .ok_or_else(|| anyhow!("missing PLE offsets in tensors and gguf_kv"))?
                };
                let vszs: [i64; 16] = if pack
                    .tensor_meta(&format!("{pfx}.ple_vocab_sizes"))
                    .is_some()
                {
                    read_i64_vec(&pack, &format!("{pfx}.ple_vocab_sizes"), 16)?
                        .try_into()
                        .unwrap()
                } else {
                    ple_spec
                        .vocab_sizes
                        .ok_or_else(|| anyhow!("missing PLE vocab_sizes in tensors and gguf_kv"))?
                };
                let ple_total_rows = ple_spec.total_rows;
                let ple_total_rows_i64 = i64::try_from(ple_total_rows)
                    .map_err(|_| anyhow!("PLE total_rows={ple_total_rows} exceeds i64::MAX"))?;
                for h in 0..16 {
                    let vsz = vszs[h];
                    let off = offs[h];
                    if vsz <= 0 {
                        anyhow::bail!("layer {l} PLE head {h} vocab_size={vsz} must be > 0");
                    }
                    if off < 0 {
                        anyhow::bail!("layer {l} PLE head {h} offset={off} must be >= 0");
                    }
                    let end = off.checked_add(vsz).ok_or_else(|| {
                        anyhow!("layer {l} PLE head {h} offset+vocab_size overflow")
                    })?;
                    if end > ple_total_rows_i64 {
                        anyhow::bail!(
                            "layer {l} PLE head {h} range [{off}..{end}) exceeds PLE total_rows={ple_total_rows}"
                        );
                    }
                }
                Some(Qwen4PleLayerWeights {
                    key_proj,
                    value_proj,
                    conv1d,
                    norm_key,
                    norm_query,
                    norm_conv,
                    multipliers: mult,
                    offsets: offs,
                    vocab_sizes: vszs,
                })
            } else {
                None
            };

            let (ffn_gate_inp, b1) =
                upload_tensor(&pack, &format!("{pfx}.ffn_gate_inp.weight"), stream)?;
            let (ffn_gate_shexp, ffn_gate_shexp_nvfp4, b2) = if nvfp4_dense_on {
                let (m, b) = upload_nvfp4_dense_tensor(
                    &pack,
                    &format!("{pfx}.ffn_gate_shexp.weight"),
                    g.n_ff_shared,
                    g.n_embd,
                    stream,
                    &mut nvfp4_stats,
                )?;
                (None, Some(m), b)
            } else {
                let (buf, b) =
                    upload_q8_0_soa_tensor(&pack, &format!("{pfx}.ffn_gate_shexp.weight"), stream)?;
                (Some(buf), None, b)
            };
            let (ffn_up_shexp, ffn_up_shexp_nvfp4, b3) = if nvfp4_dense_on {
                let (m, b) = upload_nvfp4_dense_tensor(
                    &pack,
                    &format!("{pfx}.ffn_up_shexp.weight"),
                    g.n_ff_shared,
                    g.n_embd,
                    stream,
                    &mut nvfp4_stats,
                )?;
                (None, Some(m), b)
            } else {
                let (buf, b) =
                    upload_q8_0_soa_tensor(&pack, &format!("{pfx}.ffn_up_shexp.weight"), stream)?;
                (Some(buf), None, b)
            };
            let (ffn_down_shexp, ffn_down_shexp_nvfp4, b4) = if nvfp4_dense_on {
                let (m, b) = upload_nvfp4_dense_tensor(
                    &pack,
                    &format!("{pfx}.ffn_down_shexp.weight"),
                    g.n_embd,
                    g.n_ff_shared,
                    stream,
                    &mut nvfp4_stats,
                )?;
                (None, Some(m), b)
            } else {
                let (buf, b) =
                    upload_q8_0_soa_tensor(&pack, &format!("{pfx}.ffn_down_shexp.weight"), stream)?;
                (Some(buf), None, b)
            };
            let (ffn_gate_inp_shexp, b5) =
                upload_tensor(&pack, &format!("{pfx}.ffn_gate_inp_shexp.weight"), stream)?;
            vram += b1 + b2 + b3 + b4 + b5;

            // Load contiguous routed experts for layer `l` (`n_expert * blob_bytes`)
            let espec = pack
                .expert_layer(l)
                .ok_or_else(|| anyhow!("missing expert_layer {l}"))?;
            if espec.gu_type != espec.d_type {
                anyhow::bail!(
                    "layer {l} routed expert quant mismatch: gu_type={} != d_type={}",
                    espec.gu_type,
                    espec.d_type
                );
            }
            let blob_bytes = espec.blob_bytes as usize;
            let layer_exp_bytes = g.n_expert * blob_bytes;
            // MOD-83 Wave 3: honor the expert residency plan. Partially resident layers
            // keep ONLY the resident expert prefix on device; the non-resident suffix is
            // staged in pinned host memory (reached via the expert_ptrs table, UVA zero-copy).
            let resident = expert_residency.resident_experts_per_layer[l];
            let partial = expert_residency.budget_bytes.is_some() && resident < g.n_expert;
            let (experts_blob, experts_host_staging) = if partial {
                // (a) Device blob: read the resident prefix bytes from the pack. The plan
                // guarantees resident >= 1 when a budget is set, so this is never zero-sized.
                let resident_bytes = resident * blob_bytes;
                let mut host_vec = vec![0u8; resident_bytes];
                pack.read_exact_at(espec.file_offset, &mut host_vec)?;
                let mut buf = DeviceBuf::alloc(resident_bytes)?;
                buf.copy_from_host_async(&host_vec, stream)?;
                // (b) Host staging: pinned copy of the non-resident suffix.
                let staging_bytes = (g.n_expert - resident) * blob_bytes;
                let mut staging = barbatos_cuda_sys::PinnedBuf::alloc(staging_bytes)?;
                pack.read_exact_at(
                    espec.file_offset + (resident_bytes as u64),
                    staging.as_mut_slice(),
                )?;
                eprintln!(
                    "[qwen4] layer {l} partial residency: {resident}/{} experts device-resident ({:.2} GiB), {} on pinned host staging",
                    g.n_expert,
                    resident_bytes as f64 / GIB,
                    g.n_expert - resident,
                );
                (buf, Some(staging))
            } else {
                // Legacy fully-resident path: behavior preserved byte-for-byte.
                let disable_mmap = std::env::var("BARBATOS_DISABLE_MMAP_EXPERTS")
                    .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                    .unwrap_or(false);
                let experts_blob = if !disable_mmap {
                    if l < whole_layers {
                        if let Some(mapped) = DeviceBuf::map_file_readonly(
                            pack.file(),
                            espec.file_offset,
                            layer_exp_bytes,
                        )? {
                            mapped
                        } else if let Some(mapped) = DeviceBuf::map_expert_slab_readonly(
                            pack.file(),
                            espec.file_offset,
                            g.n_expert,
                            blob_bytes,
                        )? {
                            mapped
                        } else {
                            let mut host_exp = vec![0u8; layer_exp_bytes];
                            pack.read_exact_at(espec.file_offset, &mut host_exp)?;
                            let mut buf = DeviceBuf::alloc(layer_exp_bytes)?;
                            buf.copy_from_host_async(&host_exp, stream)?;
                            buf
                        }
                    } else if let Some(mapped) = DeviceBuf::map_expert_slab_readonly(
                        pack.file(),
                        espec.file_offset,
                        g.n_expert,
                        blob_bytes,
                    )? {
                        mapped
                    } else if let Some(mapped) = DeviceBuf::map_file_readonly(
                        pack.file(),
                        espec.file_offset,
                        layer_exp_bytes,
                    )? {
                        mapped
                    } else {
                        let mut host_exp = vec![0u8; layer_exp_bytes];
                        pack.read_exact_at(espec.file_offset, &mut host_exp)?;
                        let mut buf = DeviceBuf::alloc(layer_exp_bytes)?;
                        buf.copy_from_host_async(&host_exp, stream)?;
                        buf
                    }
                } else {
                    let mut host_exp = vec![0u8; layer_exp_bytes];
                    pack.read_exact_at(espec.file_offset, &mut host_exp)?;
                    let mut buf = DeviceBuf::alloc(layer_exp_bytes)?;
                    buf.copy_from_host_async(&host_exp, stream)?;
                    buf
                };
                (experts_blob, None)
            };

            // (c/d) Pointer table: resident prefix -> device blob offsets, non-resident
            // suffix -> pinned host staging offsets. Full residency degenerates to the
            // legacy base+e*blob table.
            let ptrs_host = match experts_host_staging.as_ref() {
                Some(staging) => build_expert_pointer_table(
                    resident,
                    g.n_expert,
                    blob_bytes,
                    experts_blob.as_ptr() as u64,
                    staging.as_slice().as_ptr() as u64,
                ),
                None => {
                    let base_ptr = experts_blob.as_ptr() as u64;
                    let mut ptrs_host = Vec::with_capacity(g.n_expert);
                    for e in 0..g.n_expert {
                        ptrs_host.push(base_ptr + (e * blob_bytes) as u64);
                    }
                    ptrs_host
                }
            };
            let ptrs_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(
                    ptrs_host.as_ptr() as *const u8,
                    ptrs_host.len() * std::mem::size_of::<u64>(),
                )
            };
            let mut expert_ptrs = DeviceBuf::alloc(ptrs_bytes.len())?;
            expert_ptrs.copy_from_host_async(ptrs_bytes, stream)?;
            stream.sync()?;
            if partial {
                // (e) Only the device-resident prefix counts against VRAM; the pinned
                // host staging suffix does not.
                vram += resident * blob_bytes + ptrs_bytes.len();
            } else {
                vram += layer_exp_bytes + ptrs_bytes.len();
            }
            base_expert_ptrs.push(ptrs_host);

            layers.push(Qwen4LayerWeights {
                layer: l,
                hc_attn,
                hc_ffn,
                mixer,
                ple,
                ffn_gate_inp,
                ffn_gate_shexp,
                ffn_up_shexp,
                ffn_down_shexp,
                ffn_gate_shexp_nvfp4,
                ffn_up_shexp_nvfp4,
                ffn_down_shexp_nvfp4,
                ffn_gate_inp_shexp,
                experts_quant_type: espec.gu_type,
                experts_blob,
                expert_ptrs,
                experts_host_staging,
            });
        }

        // Phase 6: upload the vision tower when the pack enumerates
        // one. A pack whose loader derived a tower spec but whose
        // tensors fail to upload fails the whole load loudly: silently
        // dropping the tower would degrade image turns later.
        let vision = match pack.vision_tower() {
            Some(spec) => {
                let vcfg = crate::qwen4::vision::Qwen4VisionConfig::from_spec(spec)
                    .context("deriving Qwen4 vision config")?;
                let vw = crate::qwen4::vision::Qwen4VisionWeights::load(&pack, &vcfg, stream)
                    .context("uploading Qwen4 vision tower")?;
                vram += vw.total_bytes;
                Some(crate::qwen4::vision::Qwen4VisionTower::new(vcfg, vw)?)
            }
            None => None,
        };

        pack.drop_weights_page_cache();

        // Optional GPU-resident PLE table:
        // 1. `BARBATOS_QWEN4_PLE_NVME_FILE=<path>` takes precedence over everything below:
        //    the PLE table stays on NVMe and never enters VRAM.
        // 2. `BARBATOS_QWEN4_PLE_NVFP4_FILE=<path>` / `BARBATOS_QWEN4_PLE_Q8_FILE=<path>`:
        //    instant sequential upload of pre-quantized NVFP4 (72 B/row, 10.73 GiB) or Q8_0 (136 B/row, 20.27 GiB).
        // 3. `BARBATOS_QWEN4_PLE_BF16_FILE=<path>`: raw BF16 PLE table (`total_rows * 256` B, 38.15 GiB);
        //    combined with `BARBATOS_QWEN4_PLE_VRAM_FMT=bf16|q8_0|nvfp4|q4_0` (default `bf16`), either streams
        //    raw BF16 or stream-quantizes in chunks on the fly directly to VRAM!
        // 4. `BARBATOS_QWEN4_PLE_VRAM=1`: streams the pack's own Q4_0/Q8_0/BF16 PLE section to VRAM.
        let env_nonempty = |key: &str| -> Option<String> {
            std::env::var(key)
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        };
        let ple_bf16_file = env_nonempty("BARBATOS_QWEN4_PLE_BF16_FILE");
        let ple_q8_file = env_nonempty("BARBATOS_QWEN4_PLE_Q8_FILE");
        let ple_nvfp4_file = env_nonempty("BARBATOS_QWEN4_PLE_NVFP4_FILE");
        let ple_vram_fmt = match env_nonempty("BARBATOS_QWEN4_PLE_VRAM_FMT") {
            Some(raw) => Some(parse_ple_vram_fmt(&raw)?),
            None => None,
        };
        let ple_vram_flag = std::env::var("BARBATOS_QWEN4_PLE_VRAM")
            .ok()
            .is_some_and(|v| {
                matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes")
            });

        let ple_table_gpu = if let Some(ref ple_spec) = g.ple {
            let plan = resolve_ple_vram_plan(
                pack.ple_nvme_active(),
                ple_vram_flag,
                ple_vram_fmt,
                ple_bf16_file,
                ple_q8_file,
                ple_nvfp4_file,
                ple_spec.row_bytes,
            )?;
            match plan {
                None => {
                    if !pack.ple_nvme_active() && ple_vram_flag {
                        eprintln!(
                            "[ple-vram] unsupported PLE shape dim={} row_bytes={} n_embd={}; falling back to host RAM",
                            ple_spec.dim, ple_spec.row_bytes, g.n_embd
                        );
                    }
                    None
                }
                Some(PleVramPlan::DirectFile { path, format }) => {
                    if ple_spec.dim != 128 || g.n_embd != 16 * 128 {
                        anyhow::bail!(
                            "GPU-resident {} PLE file requires PLE dim=128 and n_embd=2048 (got dim={}, n_embd={})",
                            format.label(),
                            ple_spec.dim,
                            g.n_embd
                        );
                    }
                    let row_bytes = format.row_bytes_128();
                    let expected_bytes = usize::try_from(
                        ple_spec
                            .total_rows
                            .checked_mul(row_bytes as u64)
                            .ok_or_else(|| anyhow!("{} PLE VRAM size overflow", format.label()))?,
                    )?;
                    let meta = std::fs::metadata(&path).with_context(|| {
                        format!("reading metadata for {} PLE file={path}", format.label())
                    })?;
                    if meta.len() as usize != expected_bytes {
                        anyhow::bail!(
                            "{} PLE file={path} size {} != expected {} ({} rows x {} B)",
                            format.label(),
                            meta.len(),
                            expected_bytes,
                            ple_spec.total_rows,
                            row_bytes
                        );
                    }
                    let t0 = std::time::Instant::now();
                    let mut dev_buf = DeviceBuf::alloc(expected_bytes).with_context(|| {
                        format!(
                            "allocating {:.2} GiB VRAM for GPU-resident {} PLE table",
                            expected_bytes as f64 / GIB,
                            format.label()
                        )
                    })?;
                    const CHUNK: usize = 16 * 1024 * 1024;
                    let mut pinned = PinnedBuf::alloc(CHUNK.min(expected_bytes.max(1)))?;
                    let mut file = std::fs::File::open(&path)
                        .with_context(|| format!("opening {} PLE file={path}", format.label()))?;
                    let base_ptr = dev_buf.as_mut_ptr() as *mut u8;
                    let st = stream.raw();
                    let mut off = 0usize;
                    while off < expected_bytes {
                        let want = (expected_bytes - off).min(CHUNK);
                        use std::io::Read as _;
                        file.read_exact(&mut pinned.as_mut_slice()[..want])?;
                        check(unsafe {
                            ffi::barbatos_cuda_memcpy_h2d_async(
                                base_ptr.add(off) as *mut std::ffi::c_void,
                                pinned.as_slice().as_ptr() as *const std::ffi::c_void,
                                want,
                                st,
                            )
                        })?;
                        stream.sync()?;
                        off += want;
                    }
                    let secs = t0.elapsed().as_secs_f64();
                    let gib = expected_bytes as f64 / GIB;
                    eprintln!(
                        "[ple-vram] loaded {gib:.2} GiB PLE table ({} rows, {} from {path}) directly to GPU VRAM in {secs:.2}s ({:.2} GiB/s)",
                        ple_spec.total_rows,
                        format.label(),
                        gib / secs.max(1e-6),
                    );
                    vram += expected_bytes;
                    Some(Qwen4PleGpuTable {
                        buf: dev_buf,
                        total_rows: ple_spec.total_rows,
                        dim: ple_spec.dim,
                        row_bytes,
                        format,
                    })
                }
                Some(PleVramPlan::QuantizeBf16File { path, format }) => {
                    if ple_spec.dim != 128 || g.n_embd != 16 * 128 {
                        anyhow::bail!(
                            "BARBATOS_QWEN4_PLE_BF16_FILE requires PLE dim=128 and n_embd=2048 (got dim={}, n_embd={})",
                            ple_spec.dim,
                            g.n_embd
                        );
                    }
                    let expected_src_bytes = ple_spec
                        .total_rows
                        .checked_mul(256)
                        .ok_or_else(|| anyhow!("BF16 PLE source size overflow"))?;
                    let dst_row_bytes = format.row_bytes_128();
                    let total_dst_bytes = usize::try_from(
                        ple_spec
                            .total_rows
                            .checked_mul(dst_row_bytes as u64)
                            .ok_or_else(|| anyhow!("{} PLE VRAM size overflow", format.label()))?,
                    )?;
                    let meta = std::fs::metadata(&path).with_context(|| {
                        format!("reading metadata for BARBATOS_QWEN4_PLE_BF16_FILE={path}")
                    })?;
                    if meta.len() != expected_src_bytes {
                        anyhow::bail!(
                            "BARBATOS_QWEN4_PLE_BF16_FILE={path} size {} != expected {} ({} rows x 256 B)",
                            meta.len(),
                            expected_src_bytes,
                            ple_spec.total_rows
                        );
                    }
                    let t0 = std::time::Instant::now();
                    let mut dev_buf = DeviceBuf::alloc(total_dst_bytes).with_context(|| {
                        format!(
                            "allocating {:.2} GiB VRAM for GPU-resident {} PLE table",
                            total_dst_bytes as f64 / GIB,
                            format.label()
                        )
                    })?;
                    const CHUNK_ROWS: usize = 131_072; // 32 MiB raw BF16 per streaming chunk
                    let max_chunk_rows =
                        CHUNK_ROWS.min(usize::try_from(ple_spec.total_rows)?.max(1));
                    let mut src_chunk = vec![0u8; max_chunk_rows * 256];
                    let mut pinned = PinnedBuf::alloc((max_chunk_rows * dst_row_bytes).max(1))?;
                    let mut file = std::fs::File::open(&path)
                        .with_context(|| format!("opening BARBATOS_QWEN4_PLE_BF16_FILE={path}"))?;
                    let base_ptr = dev_buf.as_mut_ptr() as *mut u8;
                    let st = stream.raw();
                    let mut rows_done = 0u64;
                    while rows_done < ple_spec.total_rows {
                        let take_rows =
                            ((ple_spec.total_rows - rows_done) as usize).min(max_chunk_rows);
                        let src_slice = &mut src_chunk[..take_rows * 256];
                        use std::io::Read as _;
                        file.read_exact(src_slice)?;
                        let dst_bytes = take_rows * dst_row_bytes;
                        let dst_slice = &mut pinned.as_mut_slice()[..dst_bytes];
                        match format {
                            PleGpuFormat::Q8_0 => {
                                quantize_ple_bf16_rows_to_q8_0(src_slice, dst_slice)?
                            }
                            PleGpuFormat::Nvfp4 => {
                                quantize_ple_bf16_rows_to_nvfp4(src_slice, dst_slice)?
                            }
                            PleGpuFormat::Q4_0 => {
                                quantize_ple_bf16_rows_to_q4_0(src_slice, dst_slice)?
                            }
                            PleGpuFormat::Bf16 => dst_slice.copy_from_slice(src_slice),
                        }
                        let dst_off = (rows_done as usize) * dst_row_bytes;
                        check(unsafe {
                            ffi::barbatos_cuda_memcpy_h2d_async(
                                base_ptr.add(dst_off) as *mut std::ffi::c_void,
                                pinned.as_slice().as_ptr() as *const std::ffi::c_void,
                                dst_bytes,
                                st,
                            )
                        })?;
                        stream.sync()?;
                        rows_done += take_rows as u64;
                    }
                    let secs = t0.elapsed().as_secs_f64();
                    let gib = total_dst_bytes as f64 / GIB;
                    let src_gib = expected_src_bytes as f64 / GIB;
                    eprintln!(
                        "[ple-vram] stream-quantized {src_gib:.2} GiB BF16 -> {gib:.2} GiB {} ({} rows, {} B/row from {path}) to GPU VRAM in {secs:.2}s ({:.2} GiB/s src)",
                        format.label(),
                        ple_spec.total_rows,
                        dst_row_bytes,
                        src_gib / secs.max(1e-6),
                    );
                    vram += total_dst_bytes;
                    Some(Qwen4PleGpuTable {
                        buf: dev_buf,
                        total_rows: ple_spec.total_rows,
                        dim: ple_spec.dim,
                        row_bytes: dst_row_bytes,
                        format,
                    })
                }
                Some(PleVramPlan::PackDirect { format }) => {
                    if ple_spec.dim != 128 || g.n_embd != 16 * 128 {
                        eprintln!(
                            "[ple-vram] unsupported PLE shape dim={} row_bytes={} n_embd={}; falling back to host RAM",
                            ple_spec.dim, ple_spec.row_bytes, g.n_embd
                        );
                        None
                    } else {
                        let total_bytes = usize::try_from(
                            ple_spec
                                .total_rows
                                .checked_mul(ple_spec.row_bytes as u64)
                                .ok_or_else(|| anyhow!("PLE VRAM size overflow"))?,
                        )?;
                        let t0 = std::time::Instant::now();
                        let mut dev_buf = DeviceBuf::alloc(total_bytes).with_context(|| {
                            format!(
                                "allocating {:.2} GiB VRAM for GPU-resident PLE table",
                                total_bytes as f64 / GIB
                            )
                        })?;
                        const CHUNK: usize = 16 * 1024 * 1024;
                        let mut pinned = PinnedBuf::alloc(CHUNK.min(total_bytes.max(1)))?;
                        let base_ptr = dev_buf.as_mut_ptr() as *mut u8;
                        let st = stream.raw();
                        pack.stream_ple_section_chunks(CHUNK, |off, slice| {
                            pinned.as_mut_slice()[..slice.len()].copy_from_slice(slice);
                            check(unsafe {
                                ffi::barbatos_cuda_memcpy_h2d_async(
                                    base_ptr.add(off) as *mut std::ffi::c_void,
                                    pinned.as_slice().as_ptr() as *const std::ffi::c_void,
                                    slice.len(),
                                    st,
                                )
                            })?;
                            stream.sync()?;
                            Ok(())
                        })?;
                        let secs = t0.elapsed().as_secs_f64();
                        let gib = total_bytes as f64 / GIB;
                        eprintln!(
                            "[ple-vram] loaded {gib:.2} GiB PLE table ({} rows, {}) directly to GPU VRAM in {secs:.2}s ({:.2} GiB/s)",
                            ple_spec.total_rows,
                            format.label(),
                            gib / secs.max(1e-6),
                        );
                        vram += total_bytes;
                        Some(Qwen4PleGpuTable {
                            buf: dev_buf,
                            total_rows: ple_spec.total_rows,
                            dim: ple_spec.dim,
                            row_bytes: ple_spec.row_bytes,
                            format,
                        })
                    }
                }
                Some(PleVramPlan::PackQuantizeBf16 { format }) => {
                    if ple_spec.dim != 128 || g.n_embd != 16 * 128 {
                        anyhow::bail!(
                            "GPU-resident {} PLE stream-quantization requires PLE dim=128 and n_embd=2048 (got dim={}, n_embd={})",
                            format.label(),
                            ple_spec.dim,
                            g.n_embd
                        );
                    }
                    let dst_row_bytes = format.row_bytes_128();
                    let total_dst_bytes = usize::try_from(
                        ple_spec
                            .total_rows
                            .checked_mul(dst_row_bytes as u64)
                            .ok_or_else(|| anyhow!("{} PLE VRAM size overflow", format.label()))?,
                    )?;
                    let t0 = std::time::Instant::now();
                    let mut dev_buf = DeviceBuf::alloc(total_dst_bytes).with_context(|| {
                        format!(
                            "allocating {:.2} GiB VRAM for GPU-resident {} PLE table",
                            total_dst_bytes as f64 / GIB,
                            format.label()
                        )
                    })?;
                    const CHUNK_ROWS: usize = 131_072; // 32 MiB BF16 (exact multiple of 256 B/row)
                    const CHUNK_SRC_BYTES: usize = CHUNK_ROWS * 256;
                    let mut pinned = PinnedBuf::alloc((CHUNK_ROWS * dst_row_bytes).max(1))?;
                    let base_ptr = dev_buf.as_mut_ptr() as *mut u8;
                    let st = stream.raw();
                    pack.stream_ple_section_chunks(CHUNK_SRC_BYTES, |src_off, slice| {
                        if src_off % 256 != 0 || slice.len() % 256 != 0 {
                            anyhow::bail!(
                                "pack BF16 PLE chunk misaligned: off={src_off} len={}",
                                slice.len()
                            );
                        }
                        let row_off = src_off / 256;
                        let take_rows = slice.len() / 256;
                        let dst_bytes = take_rows * dst_row_bytes;
                        let dst_slice = &mut pinned.as_mut_slice()[..dst_bytes];
                        match format {
                            PleGpuFormat::Q8_0 => quantize_ple_bf16_rows_to_q8_0(slice, dst_slice)?,
                            PleGpuFormat::Nvfp4 => {
                                quantize_ple_bf16_rows_to_nvfp4(slice, dst_slice)?
                            }
                            PleGpuFormat::Q4_0 => quantize_ple_bf16_rows_to_q4_0(slice, dst_slice)?,
                            PleGpuFormat::Bf16 => dst_slice.copy_from_slice(slice),
                        }
                        let dst_off = row_off * dst_row_bytes;
                        check(unsafe {
                            ffi::barbatos_cuda_memcpy_h2d_async(
                                base_ptr.add(dst_off) as *mut std::ffi::c_void,
                                pinned.as_slice().as_ptr() as *const std::ffi::c_void,
                                dst_bytes,
                                st,
                            )
                        })?;
                        stream.sync()?;
                        Ok(())
                    })?;
                    let secs = t0.elapsed().as_secs_f64();
                    let gib = total_dst_bytes as f64 / GIB;
                    eprintln!(
                        "[ple-vram] stream-quantized pack BF16 -> {gib:.2} GiB {} ({} rows, {} B/row) to GPU VRAM in {secs:.2}s",
                        format.label(),
                        ple_spec.total_rows,
                        dst_row_bytes,
                    );
                    vram += total_dst_bytes;
                    Some(Qwen4PleGpuTable {
                        buf: dev_buf,
                        total_rows: ple_spec.total_rows,
                        dim: ple_spec.dim,
                        row_bytes: dst_row_bytes,
                        format,
                    })
                }
            }
        } else {
            None
        };

        if nvfp4_stats.matrices > 0 {
            let q8_mib = nvfp4_stats.q8_bytes as f64 / (1024.0 * 1024.0);
            let nv_mib = nvfp4_stats.nvfp4_bytes as f64 / (1024.0 * 1024.0);
            let saved_mib = (nvfp4_stats.q8_bytes.saturating_sub(nvfp4_stats.nvfp4_bytes)) as f64
                / (1024.0 * 1024.0);
            eprintln!(
                "[qwen4] NVFP4 dense total: {} matrices, Q8_0 {:.1} MiB -> NVFP4 {:.1} MiB (saved {:.1} MiB) in {:.1} ms",
                nvfp4_stats.matrices, q8_mib, nv_mib, saved_mib, nvfp4_stats.convert_ms
            );
        }
        if ple_table_gpu.is_none() {
            pack.start_ple_ram_cache();
        }
        Ok(Self {
            pack,
            geometry: g,
            token_embd,
            output,
            output_q8_soa,
            output_nvfp4,
            output_hc,
            layers,
            base_expert_ptrs,
            total_vram_bytes: vram,
            expert_residency,
            vision,
            ple_table_gpu,
        })
    }
}

/// Shared HC-block loader for `Qwen4Weights::load`:
/// uploads BF16 when `BARBATOS_QWEN4_BF16_HC=1`, otherwise requantizes `down`/`up` to Q8_0 SoA.
#[allow(clippy::too_many_arguments)]
pub(crate) fn load_hc_weights(
    pack: &BasaltContainer,
    stream: &CudaStream,
    force_bf16_hc: bool,
    g: &Qwen4ModelGeometry,
    norm_name: &str,
    down_name: &str,
    up_name: &str,
    inj_name: Option<&str>,
) -> Result<(Qwen4HcWeights, usize)> {
    let hc_dim = g.hc_count * g.n_embd;
    let (norm, b1) = upload_tensor(pack, norm_name, stream)?;
    let (down, up, down_q8_soa, up_q8_soa, b23) = if force_bf16_hc {
        let (d, b2) = upload_tensor(pack, down_name, stream)?;
        let (u, b3) = upload_tensor(pack, up_name, stream)?;
        (Some(d), Some(u), None, None, b2 + b3)
    } else {
        let (dq, b2) = upload_bf16_as_q8_0_soa(pack, down_name, g.hc_lowrank, hc_dim, stream)?;
        let (uq, b3) = upload_bf16_as_q8_0_soa(pack, up_name, hc_dim, g.hc_lowrank, stream)?;
        (None, None, Some(dq), Some(uq), b2 + b3)
    };
    let (inject, b4) = if let Some(iname) = inj_name {
        let (ib, bi) = upload_tensor(pack, iname, stream)?;
        (Some(ib), bi)
    } else {
        (None, 0)
    };
    Ok((
        Qwen4HcWeights {
            norm,
            down,
            up,
            down_q8_soa,
            up_q8_soa,
            inject,
        },
        b1 + b23 + b4,
    ))
}

#[cfg(test)]
mod tests {
    use super::{
        build_expert_pointer_table, dequantize_ple_nvfp4_row, dequantize_ple_q8_0_row,
        expert_is_resident, expert_residency_plan, parse_ple_vram_fmt,
        quantize_ple_bf16_rows_to_nvfp4, quantize_ple_bf16_rows_to_q8_0, resolve_ple_vram_plan,
        ExpertResidencyPlan, PleGpuFormat, PleVramPlan,
    };

    #[test]
    fn no_budget_means_full_residency() {
        let layers = [(128usize, 4_478_992usize); 3];
        let plan = expert_residency_plan(None, &layers).expect("no-budget plan must succeed");
        assert_eq!(plan.budget_bytes, None);
        assert_eq!(plan.total_expert_bytes, 3 * 128 * 4_478_992);
        assert_eq!(plan.resident_experts_per_layer, vec![128, 128, 128]);
        assert!(plan.full_residency);
    }

    #[test]
    fn exact_total_budget_is_full_residency() {
        let layers = [(128usize, 4_478_992usize), (128, 8_460_288)];
        let total: u64 = 128u64 * 4_478_992 + 128u64 * 8_460_288;
        let plan = expert_residency_plan(Some(total), &layers).expect("exact budget must succeed");
        assert_eq!(plan.budget_bytes, Some(total));
        assert_eq!(plan.total_expert_bytes, total);
        assert_eq!(plan.resident_experts_per_layer, vec![128, 128]);
        assert!(plan.full_residency);
    }

    #[test]
    fn partial_budget_distributes_evenly() {
        let layers = [(128usize, 100usize), (128, 100)];
        let budget = 150u64 * 100; // 15000 B total, 7500 per layer
        let plan =
            expert_residency_plan(Some(budget), &layers).expect("budget covers >=1 expert/layer");
        assert_eq!(plan.total_expert_bytes, 2 * 128 * 100);
        // Even distribution: each layer gets floor(7500/100) = 75 experts.
        assert_eq!(plan.resident_experts_per_layer, vec![75, 75]);
        assert!(!plan.full_residency);
    }

    #[test]
    fn mixed_blob_sizes_distributes_evenly() {
        let layers = [(128usize, 4_478_992usize), (128, 8_460_288)];
        let budget = 128u64 * 4_478_992 + 10u64 * 8_460_288;
        let plan = expert_residency_plan(Some(budget), &layers).expect("mixed budget must succeed");
        assert_eq!(
            plan.total_expert_bytes,
            128u64 * 4_478_992 + 128u64 * 8_460_288
        );
        // Even distribution: per_layer = budget/2 = 328,956,928 B.
        // Layer0: floor(328,956,928 / 4,478,992) = 73 experts (surplus 1,990,512 B flows on).
        // Layer1: floor((328,956,928 + 1,990,512) / 8,460,288) = 39 experts.
        assert_eq!(plan.resident_experts_per_layer, vec![73, 39]);
        assert!(!plan.full_residency);
    }

    #[test]
    fn planner_never_exceeds_the_budget() {
        // MOD-194 review round 2: budget conservation. Three equal layers, budget 350 B.
        // The pre-fix planner double-counted the leftover pool (`leftover +=` re-added the
        // accumulated pool every iteration), allocating 11+12+13 = 360 B > 350 B.
        // The fixed planner must never allocate more than the configured budget.
        let layers = [(1000usize, 10usize); 3];
        let budget = 350u64;
        let plan = expert_residency_plan(Some(budget), &layers).expect("budget must succeed");
        let total: u64 = plan
            .resident_experts_per_layer
            .iter()
            .zip(layers.iter())
            .map(|(&r, &(n, b))| (r.min(n) as u64) * (b as u64))
            .sum();
        assert!(
            total <= budget,
            "allocated {total} B exceeds budget {budget} B"
        );
    }

    #[test]
    fn degenerate_budget_below_one_blob_errors() {
        let layers = [(128usize, 100usize)];
        let err =
            expert_residency_plan(Some(50), &layers).expect_err("budget < one blob must fail");
        let msg = format!("{err:#}");
        assert!(msg.contains("too small"), "error must say too small: {msg}");
        assert!(
            msg.contains("100"),
            "error must name per-expert blob bytes: {msg}"
        );
    }

    #[test]
    fn budget_covering_first_layer_but_not_a_second_errors() {
        let layers = [(128usize, 100usize), (128, 100)];
        // 12800+50 = 12850 B. With even distribution: per_layer = 6425 B.
        // Each layer gets floor(6425/100) = 64 experts. This should SUCCEED now.
        let plan = expert_residency_plan(Some(128u64 * 100 + 50), &layers)
            .expect("even distribution should handle this");
        assert_eq!(plan.resident_experts_per_layer, vec![64, 64]);
        assert!(!plan.full_residency);
    }

    #[test]
    fn plan_struct_is_debug_and_clone() {
        let plan = ExpertResidencyPlan {
            budget_bytes: Some(1),
            total_expert_bytes: 2,
            resident_experts_per_layer: vec![1],
            full_residency: false,
        };
        let cloned = plan.clone();
        assert_eq!(format!("{cloned:?}"), format!("{plan:?}"));
        assert_eq!(cloned.budget_bytes, Some(1));
    }

    #[test]
    fn pointer_table_maps_resident_prefix_to_device_and_suffix_to_host() {
        // MOD-83 Wave 3: small numbers -- resident=2, n=4, blob=100, device_base=1000, host_base=5000.
        let table = build_expert_pointer_table(2, 4, 100, 1000, 5000);
        assert_eq!(table, vec![1000, 1100, 5000, 5100]);
    }

    #[test]
    fn full_residency_pointer_table_equals_legacy_layout() {
        // Production-safety property: with no budget cut (resident == n_expert) the new
        // table must equal the legacy single-blob table (0..n).map(|e| base + e*blob).
        let n = 7usize;
        let blob = 4_478_992usize;
        let base = 0x7f00_0000_0000u64;
        let table = build_expert_pointer_table(n, n, blob, base, 12345);
        let legacy: Vec<u64> = (0..n).map(|e| base + (e as u64) * (blob as u64)).collect();
        assert_eq!(table, legacy);
    }

    #[test]
    fn zero_resident_experts_puts_every_entry_on_host() {
        let table = build_expert_pointer_table(0, 3, 256, 1000, 5000);
        assert_eq!(table, vec![5000, 5256, 5512]);
    }

    #[test]
    fn expert_is_resident_boundary_and_per_layer_difference() {
        // MOD-194: even-distribution planner. Budget 300 B over two 2-expert/100-B layers:
        // each layer gets an even base share (150 B → 1 expert); leftover flows to later layers.
        // Result: layer0 gets 1 resident, layer1 gets 2 resident.
        let layers = [(2usize, 100usize), (2, 100)];
        let plan = expert_residency_plan(Some(300), &layers).expect("budget must succeed");
        assert_eq!(plan.resident_experts_per_layer, vec![1, 2]);
        // Boundary at the resident count: expert < resident is true, expert == resident is false.
        assert!(expert_is_resident(&plan, 0, 0));
        assert!(!expert_is_resident(&plan, 0, 1));
        assert!(!expert_is_resident(&plan, 0, 2));
        // Per-layer difference: layer1 has two resident experts.
        assert!(expert_is_resident(&plan, 1, 0));
        assert!(expert_is_resident(&plan, 1, 1));
        assert!(!expert_is_resident(&plan, 1, 2));
        // Out-of-range layer index returns false rather than panicking.
        assert!(!expert_is_resident(&plan, 2, 0));
        assert!(!expert_is_resident(&plan, usize::MAX, 0));
    }

    #[test]
    fn degenerate_inputs_do_not_panic() {
        assert!(build_expert_pointer_table(0, 0, 100, 1000, 5000).is_empty());
        assert!(build_expert_pointer_table(2, 0, 100, 1000, 5000).is_empty());
    }

    fn gaussian_bf16_rows(n_rows: usize, sigma: f32) -> (Vec<u8>, Vec<f32>) {
        // Deterministic Box-Muller Gaussian samples rounded to BF16.
        let mut seed = 0xD1B5_4A32_D192_ED03u64;
        let mut next_u01 = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((seed >> 40) as f32 + 0.5) / ((1u32 << 24) as f32);
            u.clamp(1e-7, 1.0 - 1e-7)
        };
        let mut raw_bf16 = Vec::with_capacity(n_rows * 256);
        let mut ref_f32 = Vec::with_capacity(n_rows * 128);
        for _ in 0..(n_rows * 64) {
            let u1 = next_u01();
            let u2 = next_u01();
            let r = (-2.0 * u1.ln()).sqrt() * sigma;
            let theta = 2.0 * std::f32::consts::PI * u2;
            for v in [r * theta.cos(), r * theta.sin()] {
                let bf_bits = (v.to_bits() >> 16) as u16;
                raw_bf16.extend_from_slice(&bf_bits.to_le_bytes());
                ref_f32.push(f32::from_bits((bf_bits as u32) << 16));
            }
        }
        (raw_bf16, ref_f32)
    }

    fn cosine_and_snr_db(reference: &[f32], approx: &[f32]) -> (f64, f64) {
        let mut dot = 0.0f64;
        let mut ref_sq = 0.0f64;
        let mut app_sq = 0.0f64;
        let mut err_sq = 0.0f64;
        for (&r, &a) in reference.iter().zip(approx.iter()) {
            let rf = r as f64;
            let af = a as f64;
            dot += rf * af;
            ref_sq += rf * rf;
            app_sq += af * af;
            let d = rf - af;
            err_sq += d * d;
        }
        let cos = dot / (ref_sq.sqrt() * app_sq.sqrt());
        let snr = 10.0 * (ref_sq / err_sq.max(1e-30)).log10();
        (cos, snr)
    }

    #[test]
    fn ple_bf16_to_q8_0_high_snr_and_exact_edges() {
        let n_rows = 512usize; // exercises multi-threaded path (>= 256 rows)
        for sigma in [1.0f32, 0.1, 0.02] {
            let (raw_bf16, ref_f32) = gaussian_bf16_rows(n_rows, sigma);
            let mut q8 = vec![0u8; n_rows * 136];
            quantize_ple_bf16_rows_to_q8_0(&raw_bf16, &mut q8).unwrap();
            let mut dec = Vec::with_capacity(n_rows * 128);
            let mut row_out = [0.0f32; 128];
            for r in 0..n_rows {
                dequantize_ple_q8_0_row(&q8[r * 136..(r + 1) * 136], &mut row_out);
                dec.extend_from_slice(&row_out);
            }
            let (cos, snr) = cosine_and_snr_db(&ref_f32, &dec);
            assert!(
                cos >= 0.9999,
                "Q8_0 PLE cosine {cos:.6} < 0.9999 for sigma={sigma} (SNR={snr:.2} dB)"
            );
            assert!(
                snr >= 35.0,
                "Q8_0 PLE SNR {snr:.2} dB < 35.0 dB for sigma={sigma}"
            );
        }
        // Zero row + length mismatch validation
        let zero_bf16 = vec![0u8; 256];
        let mut zero_q8 = vec![0xAAu8; 136];
        quantize_ple_bf16_rows_to_q8_0(&zero_bf16, &mut zero_q8).unwrap();
        let mut row_out = [1.0f32; 128];
        dequantize_ple_q8_0_row(&zero_q8, &mut row_out);
        assert!(row_out.iter().all(|&v| v == 0.0));
        assert!(quantize_ple_bf16_rows_to_q8_0(&[0u8; 128], &mut [0u8; 136]).is_err());
        assert!(quantize_ple_bf16_rows_to_q8_0(&[0u8; 256], &mut [0u8; 135]).is_err());
    }

    #[test]
    fn ple_bf16_to_nvfp4_high_snr_and_exact_edges() {
        let n_rows = 512usize; // exercises multi-threaded path (>= 256 rows)
        for sigma in [1.0f32, 0.25, 0.05, 0.02] {
            let (raw_bf16, ref_f32) = gaussian_bf16_rows(n_rows, sigma);
            let mut nvfp4 = vec![0u8; n_rows * 72];
            quantize_ple_bf16_rows_to_nvfp4(&raw_bf16, &mut nvfp4).unwrap();
            let mut dec = Vec::with_capacity(n_rows * 128);
            let mut row_out = [0.0f32; 128];
            for r in 0..n_rows {
                dequantize_ple_nvfp4_row(&nvfp4[r * 72..(r + 1) * 72], &mut row_out);
                dec.extend_from_slice(&row_out);
            }
            let (cos, snr) = cosine_and_snr_db(&ref_f32, &dec);
            assert!(
                cos >= 0.996,
                "NVFP4 PLE cosine {cos:.6} < 0.996 for sigma={sigma} (SNR={snr:.2} dB)"
            );
            assert!(
                snr >= 20.5,
                "NVFP4 PLE SNR {snr:.2} dB < 20.5 dB for sigma={sigma}"
            );
        }
        // Zero row + length mismatch validation
        let zero_bf16 = vec![0u8; 256];
        let mut zero_nv = vec![0xAAu8; 72];
        quantize_ple_bf16_rows_to_nvfp4(&zero_bf16, &mut zero_nv).unwrap();
        let mut row_out = [1.0f32; 128];
        dequantize_ple_nvfp4_row(&zero_nv, &mut row_out);
        assert!(row_out.iter().all(|&v| v == 0.0));
        assert!(quantize_ple_bf16_rows_to_nvfp4(&[0u8; 255], &mut [0u8; 72]).is_err());
        assert!(quantize_ple_bf16_rows_to_nvfp4(&[0u8; 256], &mut [0u8; 71]).is_err());
    }

    #[test]
    fn ple_vram_format_parsing_and_plan_resolution() {
        assert_eq!(parse_ple_vram_fmt("bf16").unwrap(), PleGpuFormat::Bf16);
        assert_eq!(parse_ple_vram_fmt("Q8_0").unwrap(), PleGpuFormat::Q8_0);
        assert_eq!(parse_ple_vram_fmt("nvfp4").unwrap(), PleGpuFormat::Nvfp4);
        assert_eq!(parse_ple_vram_fmt("q4_0").unwrap(), PleGpuFormat::Q4_0);
        assert!(parse_ple_vram_fmt("fp16").is_err());
        assert_eq!(PleGpuFormat::Q4_0.row_bytes_128(), 72);
        assert_eq!(PleGpuFormat::Nvfp4.row_bytes_128(), 72);
        assert_eq!(PleGpuFormat::Q8_0.row_bytes_128(), 136);
        assert_eq!(PleGpuFormat::Bf16.row_bytes_128(), 256);

        // NVMe always takes precedence over VRAM flags/files.
        assert_eq!(
            resolve_ple_vram_plan(
                true,
                true,
                Some(PleGpuFormat::Nvfp4),
                Some("bf16.bin".into()),
                None,
                None,
                72
            )
            .unwrap(),
            None
        );
        // BF16 file alone defaults to Bf16 direct.
        assert_eq!(
            resolve_ple_vram_plan(false, false, None, Some("bf16.bin".into()), None, None, 72)
                .unwrap(),
            Some(PleVramPlan::DirectFile {
                path: "bf16.bin".into(),
                format: PleGpuFormat::Bf16
            })
        );
        // BF16 file + VRAM_FMT=q8_0 -> stream-quantize BF16 -> Q8_0.
        assert_eq!(
            resolve_ple_vram_plan(
                false,
                false,
                Some(PleGpuFormat::Q8_0),
                Some("bf16.bin".into()),
                None,
                None,
                72
            )
            .unwrap(),
            Some(PleVramPlan::QuantizeBf16File {
                path: "bf16.bin".into(),
                format: PleGpuFormat::Q8_0
            })
        );
        // BF16 file + VRAM_FMT=nvfp4 -> stream-quantize BF16 -> NVFP4.
        assert_eq!(
            resolve_ple_vram_plan(
                false,
                false,
                Some(PleGpuFormat::Nvfp4),
                Some("bf16.bin".into()),
                None,
                None,
                72
            )
            .unwrap(),
            Some(PleVramPlan::QuantizeBf16File {
                path: "bf16.bin".into(),
                format: PleGpuFormat::Nvfp4
            })
        );
        // Pre-quantized NVFP4 / Q8 files load directly even without VRAM_FMT.
        assert_eq!(
            resolve_ple_vram_plan(false, false, None, None, None, Some("ple.nvfp4".into()), 72)
                .unwrap(),
            Some(PleVramPlan::DirectFile {
                path: "ple.nvfp4".into(),
                format: PleGpuFormat::Nvfp4
            })
        );
        assert_eq!(
            resolve_ple_vram_plan(false, false, None, None, Some("ple.q8".into()), None, 72)
                .unwrap(),
            Some(PleVramPlan::DirectFile {
                path: "ple.q8".into(),
                format: PleGpuFormat::Q8_0
            })
        );
        // PLE_VRAM=1 alone defaults to pack's Q4_0.
        assert_eq!(
            resolve_ple_vram_plan(false, true, None, None, None, None, 72).unwrap(),
            Some(PleVramPlan::PackDirect {
                format: PleGpuFormat::Q4_0
            })
        );
        // PLE_VRAM=1 + VRAM_FMT=nvfp4 on a Q4_0 pack errors cleanly instead of silently loading Q4_0.
        assert!(resolve_ple_vram_plan(
            false,
            true,
            Some(PleGpuFormat::Nvfp4),
            None,
            None,
            None,
            72
        )
        .is_err());
    }
}
