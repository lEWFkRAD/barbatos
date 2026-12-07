//! GPU weight loader for Looped Qwen4-35B-A3B (`BASALTMF v2`, `arch = "qwen4_moe"`).
//!
//! Keeps the 10.73 GiB Q4_0 PLE n-gram table offloaded on NVMe (`0 GiB` VRAM) and loads
//! routed experts (`L0..35` NVFP4 + `L36..39` Q8_0 coda), Q8_0 dense projections, BF16
//! embed/head/HC/router, and F32 norms (~22.0 GiB VRAM total).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use anyhow::{anyhow, Context, Result};
use barbatos_cuda_sys::{CudaStream, DeviceBuf};
use barbatos_loader::{BasaltContainer, ModelPack, Qwen4ModelGeometry};

pub struct Qwen4HcWeights {
    pub norm: DeviceBuf,                // F32 [4 * H] (+1 folded)
    pub down: Option<DeviceBuf>,        // BF16 [hc_lowrank, 4 * H] (when BARBATOS_QWEN4_BF16_HC=1)
    pub up: Option<DeviceBuf>,          // BF16 [4 * H, hc_lowrank] (when BARBATOS_QWEN4_BF16_HC=1)
    pub down_q8_soa: Option<DeviceBuf>, // Q8_0 SoA [hc_lowrank, 4 * H] (default: 2x faster HC + 3x faster prefill!)
    pub up_q8_soa: Option<DeviceBuf>,   // Q8_0 SoA [4 * H, hc_lowrank]
    pub inject: Option<DeviceBuf>,      // BF16 [4, 4 * H] (None for output_hc)
}

pub struct Qwen4GdnWeights {
    pub attn_qkv: DeviceBuf,   // Q8_0 SoA [8192, 2048]
    pub attn_gate: DeviceBuf,  // Q8_0 SoA [4096, 2048]
    pub ssm_out: DeviceBuf,    // Q8_0 SoA [2048, 4096]
    pub ssm_alpha: DeviceBuf,  // Q8_0 SoA [32, 2048] (fused into 4-way q6_preq launch!)
    pub ssm_beta: DeviceBuf,   // Q8_0 SoA [32, 2048] (fused into 4-way q6_preq launch!)
    pub ssm_a: DeviceBuf,      // F32 [32] (-exp(A_log))
    pub ssm_dt_bias: DeviceBuf,// F32 [32]
    pub ssm_conv1d: DeviceBuf, // F32 [8192, 4]
    pub ssm_norm: DeviceBuf,   // F32 [128] (NO +1 offset!)
}

pub struct Qwen4QsaWeights {
    pub attn_q: DeviceBuf,         // Q8_0 SoA [8192, 2048] (16 * [q(256)|gate(256)])
    pub attn_k: DeviceBuf,         // Q8_0 SoA [512, 2048]
    pub attn_v: DeviceBuf,         // Q8_0 SoA [512, 2048]
    pub attn_output: DeviceBuf,    // Q8_0 SoA [2048, 4096]
    pub attn_q_norm: DeviceBuf,    // F32 [256] (+1 folded)
    pub attn_k_norm: DeviceBuf,    // F32 [256] (+1 folded)
    pub idx_q_proj: DeviceBuf,     // Q8_0 SoA [512, 2048] (fused into 5-way q6_preq launch!)
    pub idx_k_proj: DeviceBuf,     // Q8_0 SoA [128, 2048] (fused into 5-way q6_preq launch!)
    pub idx_q_norm: DeviceBuf,     // F32 [128] (+1 folded)
    pub idx_k_norm: DeviceBuf,     // F32 [128] (+1 folded)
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
    pub ffn_gate_inp: DeviceBuf,       // BF16 [256, 2048]
    pub ffn_gate_shexp: DeviceBuf,     // Q8_0 [512, 2048]
    pub ffn_up_shexp: DeviceBuf,       // Q8_0 [512, 2048]
    pub ffn_down_shexp: DeviceBuf,     // Q8_0 [2048, 512]
    pub ffn_gate_inp_shexp: DeviceBuf, // BF16 [1, 2048]
    pub experts_quant_type: i32,       // 40 = NVFP4, 8 = Q8_0
    pub experts_blob: DeviceBuf,       // contiguous [n_expert * blob_bytes]
    pub expert_ptrs: DeviceBuf,        // [n_expert] u64 device pointers
}

pub struct Qwen4Weights {
    pub pack: Arc<BasaltContainer>,
    pub geometry: Qwen4ModelGeometry,
    pub token_embd: DeviceBuf,             // BF16 [248320, 2048]
    pub output: Option<DeviceBuf>,         // BF16 [248320, 2048] (when BARBATOS_QWEN4_BF16_HEAD=1)
    pub output_q8_soa: Option<DeviceBuf>,  // Q8_0 SoA [248320, 2048] (540 MB vs 1017 MB BF16, 2x faster lm_head!)
    pub output_hc: Qwen4HcWeights,
    pub layers: Vec<Qwen4LayerWeights>,
    pub total_vram_bytes: usize,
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

/// Upload an AoS Q8_0 tensor repacked into SoA `[qs_all | ds_all]` for 128-bit `int4` coalesced loads,
/// Blackwell PDL, and 256-thread SMEM-tiled `tile64` INT8 Tensor Core MMA (0 extra VRAM!).
fn upload_q8_0_soa_tensor(pack: &BasaltContainer, name: &str, stream: &CudaStream) -> Result<(DeviceBuf, usize)> {
    let spec = pack
        .tensor_meta(name)
        .ok_or_else(|| anyhow!("missing Qwen4 Q8_0 tensor '{name}'"))?;
    let bytes = spec.bytes as usize;
    if bytes % 34 != 0 {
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

    let mut dev = DeviceBuf::alloc(bytes)?;
    dev.copy_from_host_async(&soa, stream)?;
    stream.sync()?;
    Ok((dev, bytes))
}

/// Parallel CPU quantization of BF16 `output.weight` (`[V, H]`) -> Q8_0 SoA `[qs_all | ds_all]`
/// (~0.3s on 24 cores; cuts lm_head HBM reads from 1,017 MB -> 540 MB and saves 477 MB VRAM!).
fn upload_bf16_as_q8_0_soa(
    pack: &BasaltContainer,
    name: &str,
    rows: usize,
    cols: usize,
    stream: &CudaStream,
) -> Result<(DeviceBuf, usize)> {
    if cols == 0 || cols % 32 != 0 {
        anyhow::bail!(
            "tensor '{name}' cols={cols} must be a positive multiple of 32 for Q8_0 SoA"
        );
    }
    let spec = pack
        .tensor_meta(name)
        .ok_or_else(|| anyhow!("missing BF16 tensor '{name}'"))?;
    let expected_bf16 = rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| anyhow!("tensor '{name}' BF16 byte size overflow ({rows}x{cols})"))?;
    if spec.bytes as usize != expected_bf16 {
        anyhow::bail!("tensor '{name}' bytes {} != expected BF16 {}", spec.bytes, expected_bf16);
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
    let rows_per_chunk = (rows + n_threads - 1) / n_threads;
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
                        for j in 0..32 {
                            let idx = (c0 + j) * 2;
                            let u = u16::from_le_bytes([src_row[idx], src_row[idx + 1]]);
                            let f = f32::from_bits((u as u32) << 16);
                            if !f.is_finite() {
                                has_non_finite_ref.store(true, Ordering::Relaxed);
                                return;
                            }
                            vals[j] = f;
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

fn upload_tensor(pack: &BasaltContainer, name: &str, stream: &CudaStream) -> Result<(DeviceBuf, usize)> {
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
    for c in raw.chunks_exact(8) {
        out.push(i64::from_le_bytes(c.try_into().unwrap()));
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

        let (token_embd, b) = upload_tensor(&pack, "token_embd.weight", stream)?;
        vram += b;
        let force_bf16_head = std::env::var("BARBATOS_QWEN4_BF16_HEAD")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let (output, output_q8_soa) = if force_bf16_head {
            let (out_bf, bo) = upload_tensor(&pack, "output.weight", stream)?;
            vram += bo;
            (Some(out_bf), None)
        } else {
            let (out_q8, bo) = upload_bf16_as_q8_0_soa(&pack, "output.weight", g.n_vocab, g.n_embd, stream)?;
            vram += bo;
            (None, Some(out_q8))
        };

        let force_bf16_hc = std::env::var("BARBATOS_QWEN4_BF16_HC")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let load_hc = |norm_name: &str, down_name: &str, up_name: &str, inj_name: Option<&str>|
         -> Result<(Qwen4HcWeights, usize)> {
            load_hc_weights(&pack, stream, force_bf16_hc, &g, norm_name, down_name, up_name, inj_name)
        };

        let (output_hc, b_ohc) = load_hc(
            "output_hc_norm.weight",
            "output_hc_down.weight",
            "output_hc_up.weight",
            None,
        )?;
        vram += b_ohc;

        let mut layers = Vec::with_capacity(g.n_layers);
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
                let (attn_q, b1) = upload_q8_0_soa_tensor(&pack, &format!("{pfx}.attn_q.weight"), stream)?;
                let (attn_k, b2) = upload_q8_0_soa_tensor(&pack, &format!("{pfx}.attn_k.weight"), stream)?;
                let (attn_v, b3) = upload_q8_0_soa_tensor(&pack, &format!("{pfx}.attn_v.weight"), stream)?;
                let (attn_output, b4) = upload_q8_0_soa_tensor(&pack, &format!("{pfx}.attn_output.weight"), stream)?;
                let (attn_q_norm, b5) = upload_tensor(&pack, &format!("{pfx}.attn_q_norm.weight"), stream)?;
                let (attn_k_norm, b6) = upload_tensor(&pack, &format!("{pfx}.attn_k_norm.weight"), stream)?;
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
                let (idx_q_norm, b9) = upload_tensor(&pack, &format!("{pfx}.indexer.q_norm.weight"), stream)?;
                let (idx_k_norm, b10) = upload_tensor(&pack, &format!("{pfx}.indexer.k_norm.weight"), stream)?;
                vram += b1 + b2 + b3 + b4 + b5 + b6 + b7 + b8 + b9 + b10;
                Qwen4MixerWeights::Qsa(Qwen4QsaWeights {
                    attn_q,
                    attn_k,
                    attn_v,
                    attn_output,
                    attn_q_norm,
                    attn_k_norm,
                    idx_q_proj,
                    idx_k_proj,
                    idx_q_norm,
                    idx_k_norm,
                })
            } else {
                let (attn_qkv, b1) = upload_q8_0_soa_tensor(&pack, &format!("{pfx}.attn_qkv.weight"), stream)?;
                let (attn_gate, b2) = upload_q8_0_soa_tensor(&pack, &format!("{pfx}.attn_gate.weight"), stream)?;
                let (ssm_out, b3) = upload_q8_0_soa_tensor(&pack, &format!("{pfx}.ssm_out.weight"), stream)?;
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
                let (ssm_dt_bias, b7) = upload_tensor(&pack, &format!("{pfx}.ssm_dt.bias"), stream)?;
                let (ssm_conv1d, b8) = upload_tensor(&pack, &format!("{pfx}.ssm_conv1d.weight"), stream)?;
                let (ssm_norm, b9) = upload_tensor(&pack, &format!("{pfx}.ssm_norm.weight"), stream)?;
                vram += b1 + b2 + b3 + b4 + b5 + b6 + b7 + b8 + b9;
                Qwen4MixerWeights::Gdn(Qwen4GdnWeights {
                    attn_qkv,
                    attn_gate,
                    ssm_out,
                    ssm_alpha,
                    ssm_beta,
                    ssm_a,
                    ssm_dt_bias,
                    ssm_conv1d,
                    ssm_norm,
                })
            };

            let ple = if pack.tensor_meta(&format!("{pfx}.ple_key.weight")).is_some() {
                let (key_proj, b1) = upload_tensor(&pack, &format!("{pfx}.ple_key.weight"), stream)?;
                let (value_proj, b2) = upload_tensor(&pack, &format!("{pfx}.ple_value.weight"), stream)?;
                let (conv1d, b3) = upload_tensor(&pack, &format!("{pfx}.ple_conv1d.weight"), stream)?;
                let (norm_key, b4) = upload_tensor(&pack, &format!("{pfx}.ple_norm_key.weight"), stream)?;
                let (norm_query, b5) = upload_tensor(&pack, &format!("{pfx}.ple_norm_query.weight"), stream)?;
                let (norm_conv, b6) = upload_tensor(&pack, &format!("{pfx}.ple_norm_conv.weight"), stream)?;
                vram += b1 + b2 + b3 + b4 + b5 + b6;
                let mult = read_i64_vec(&pack, &format!("{pfx}.ple_multipliers"), 3)?;
                let offs = read_i64_vec(&pack, &format!("{pfx}.ple_offsets"), 16)?;
                let vszs = read_i64_vec(&pack, &format!("{pfx}.ple_vocab_sizes"), 16)?;
                let ple_total_rows = g
                    .ple
                    .as_ref()
                    .ok_or_else(|| anyhow!("layer {l} has PLE weights but geometry.ple metadata is missing"))?
                    .total_rows;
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
                    let end = off
                        .checked_add(vsz)
                        .ok_or_else(|| anyhow!("layer {l} PLE head {h} offset+vocab_size overflow"))?;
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
                    multipliers: [mult[0], mult[1], mult[2]],
                    offsets: offs.try_into().unwrap(),
                    vocab_sizes: vszs.try_into().unwrap(),
                })
            } else {
                None
            };

            let (ffn_gate_inp, b1) = upload_tensor(&pack, &format!("{pfx}.ffn_gate_inp.weight"), stream)?;
            let (ffn_gate_shexp, b2) = upload_q8_0_soa_tensor(&pack, &format!("{pfx}.ffn_gate_shexp.weight"), stream)?;
            let (ffn_up_shexp, b3) = upload_q8_0_soa_tensor(&pack, &format!("{pfx}.ffn_up_shexp.weight"), stream)?;
            let (ffn_down_shexp, b4) = upload_q8_0_soa_tensor(&pack, &format!("{pfx}.ffn_down_shexp.weight"), stream)?;
            let (ffn_gate_inp_shexp, b5) = upload_tensor(&pack, &format!("{pfx}.ffn_gate_inp_shexp.weight"), stream)?;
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
            let mut host_exp = vec![0u8; layer_exp_bytes];
            pack.read_exact_at(espec.file_offset, &mut host_exp)?;
            let mut experts_blob = DeviceBuf::alloc(layer_exp_bytes)?;
            experts_blob.copy_from_host_async(&host_exp, stream)?;

            let base_ptr = experts_blob.as_ptr() as u64;
            let mut ptrs_host = Vec::with_capacity(g.n_expert);
            for e in 0..g.n_expert {
                ptrs_host.push(base_ptr + (e * blob_bytes) as u64);
            }
            let ptrs_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(
                    ptrs_host.as_ptr() as *const u8,
                    ptrs_host.len() * std::mem::size_of::<u64>(),
                )
            };
            let mut expert_ptrs = DeviceBuf::alloc(ptrs_bytes.len())?;
            expert_ptrs.copy_from_host_async(ptrs_bytes, stream)?;
            stream.sync()?;
            vram += layer_exp_bytes + ptrs_bytes.len();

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
                ffn_gate_inp_shexp,
                experts_quant_type: espec.gu_type,
                experts_blob,
                expert_ptrs,
            });
        }

        Ok(Self {
            pack,
            geometry: g,
            token_embd,
            output,
            output_q8_soa,
            output_hc,
            layers,
            total_vram_bytes: vram,
        })
    }
}

/// Free-function form of the HC-block loader used by `Qwen4Weights::load`
/// (extracted unchanged from its former closure so the MTP loader reuses
/// the exact same upload path: BF16 when `BARBATOS_QWEN4_BF16_HC=1`, else
/// BF16 -> Q8_0 SoA requantization for `down`/`up`).
#[allow(clippy::too_many_arguments)]
fn load_hc_weights(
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

/// Every dense tensor name the MTP loader requests from the pack, in load
/// order. Pure / GPU-free so unit tests (and pack-manifest checks) can
/// assert the mapping without a GPU. The contract is the 30 dense tensors
/// measured in the Looped-Gen4 pack manifest (scope 2026-12-07 §3b):
/// 4 fusion tensors, the `mtp.blk.0.*` QSA layer set (23, name-for-name
/// identical to a main QSA layer), and the 3 output-HC tensors. Routed
/// experts are NOT tensors — they live in the `mtp/experts` section and
/// are read via `BasaltContainer::mtp_expert_layer(0)`.
pub fn mtp_tensor_names() -> Vec<String> {
    let p = "mtp.blk.0";
    let mut v: Vec<String> = vec![
        "mtp.pre_fc_norm_embedding.weight".to_string(),
        "mtp.pre_fc_norm_hidden.weight".to_string(),
        "mtp.fc_embedding.weight".to_string(),
        "mtp.fc_hidden.weight".to_string(),
    ];
    for suffix in [
        "hc_attn_norm.weight",
        "hc_attn_down.weight",
        "hc_attn_up.weight",
        "hc_attn_inject.weight",
        "attn_q.weight",
        "attn_k.weight",
        "attn_v.weight",
        "attn_output.weight",
        "attn_q_norm.weight",
        "attn_k_norm.weight",
        "indexer.q_proj.weight",
        "indexer.k_proj.weight",
        "indexer.q_norm.weight",
        "indexer.k_norm.weight",
        "hc_ffn_norm.weight",
        "hc_ffn_down.weight",
        "hc_ffn_up.weight",
        "hc_ffn_inject.weight",
        "ffn_gate_inp.weight",
        "ffn_gate_shexp.weight",
        "ffn_up_shexp.weight",
        "ffn_down_shexp.weight",
        "ffn_gate_inp_shexp.weight",
    ] {
        v.push(format!("{p}.{suffix}"));
    }
    v.push("mtp.output_hc_norm.weight".to_string());
    v.push("mtp.output_hc_down.weight".to_string());
    v.push("mtp.output_hc_up.weight".to_string());
    v
}

/// GPU weights for the model's own NextN/MTP head: ONE extra QSA decoder
/// layer (`mtp.blk.0`, forced QSA branch, no PLE) plus the input-fusion
/// block and an output HC block. The embedding and lm_head are NOT part of
/// this struct — they are shared with the target (`Qwen4Weights`).
pub struct Qwen4MtpWeights {
    pub layer: Qwen4LayerWeights,
    pub pre_fc_norm_embedding: DeviceBuf, // F32 [n_embd]
    pub pre_fc_norm_hidden: DeviceBuf,    // F32 [hc_count * n_embd]
    pub fc_embedding: DeviceBuf,          // Q8_0 SoA [n_embd, n_embd]
    pub fc_hidden: DeviceBuf,             // Q8_0 SoA [n_embd, hc_count * n_embd]
    pub output_hc: Qwen4HcWeights,
    pub total_vram_bytes: usize,
}

impl Qwen4MtpWeights {
    /// Load the MTP head from `pack`. Bails with a clear error when the
    /// pack carries no MTP head (any required tensor / the MTP experts
    /// section missing) — never a silent partial load.
    pub fn load(
        pack: &BasaltContainer,
        geometry: &Qwen4ModelGeometry,
        stream: &CudaStream,
    ) -> Result<Self> {
        let g = geometry;
        // Presence gate up front so a headless pack fails with one clear
        // message instead of a mid-load tensor error.
        for name in mtp_tensor_names() {
            if pack.tensor_meta(&name).is_none() {
                anyhow::bail!(
                    "pack has no MTP head: required MTP tensor '{name}' is missing"
                );
            }
        }
        let espec = pack.mtp_expert_layer(0).ok_or_else(|| {
            anyhow!("pack has no MTP head: missing 'mtp/experts' section (mtp_expert_layer(0))")
        })?;
        if espec.gu_type != espec.d_type {
            anyhow::bail!(
                "MTP routed expert quant mismatch: gu_type={} != d_type={}",
                espec.gu_type,
                espec.d_type
            );
        }
        let force_bf16_hc = std::env::var("BARBATOS_QWEN4_BF16_HC")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let mut vram = 0usize;
        let pfx = "mtp.blk.0";

        let (pre_fc_norm_embedding, b) =
            upload_tensor(pack, "mtp.pre_fc_norm_embedding.weight", stream)?;
        vram += b;
        let (pre_fc_norm_hidden, b) =
            upload_tensor(pack, "mtp.pre_fc_norm_hidden.weight", stream)?;
        vram += b;
        // The pack stores the fusion projections as raw Q8_0 gguf tensors,
        // so they take the AoS -> SoA repack path like layer projections.
        let (fc_embedding, b) = upload_q8_0_soa_tensor(pack, "mtp.fc_embedding.weight", stream)?;
        vram += b;
        let (fc_hidden, b) = upload_q8_0_soa_tensor(pack, "mtp.fc_hidden.weight", stream)?;
        vram += b;

        let (hc_attn, b_ha) = load_hc_weights(
            pack,
            stream,
            force_bf16_hc,
            g,
            &format!("{pfx}.hc_attn_norm.weight"),
            &format!("{pfx}.hc_attn_down.weight"),
            &format!("{pfx}.hc_attn_up.weight"),
            Some(&format!("{pfx}.hc_attn_inject.weight")),
        )?;
        let (hc_ffn, b_hf) = load_hc_weights(
            pack,
            stream,
            force_bf16_hc,
            g,
            &format!("{pfx}.hc_ffn_norm.weight"),
            &format!("{pfx}.hc_ffn_down.weight"),
            &format!("{pfx}.hc_ffn_up.weight"),
            Some(&format!("{pfx}.hc_ffn_inject.weight")),
        )?;
        vram += b_ha + b_hf;

        // Mixer is FORCED to the QSA branch: the MTP layer type is
        // 'indexed_attention' regardless of any main-layer pattern.
        let (attn_q, b1) = upload_q8_0_soa_tensor(pack, &format!("{pfx}.attn_q.weight"), stream)?;
        let (attn_k, b2) = upload_q8_0_soa_tensor(pack, &format!("{pfx}.attn_k.weight"), stream)?;
        let (attn_v, b3) = upload_q8_0_soa_tensor(pack, &format!("{pfx}.attn_v.weight"), stream)?;
        let (attn_output, b4) =
            upload_q8_0_soa_tensor(pack, &format!("{pfx}.attn_output.weight"), stream)?;
        let (attn_q_norm, b5) = upload_tensor(pack, &format!("{pfx}.attn_q_norm.weight"), stream)?;
        let (attn_k_norm, b6) = upload_tensor(pack, &format!("{pfx}.attn_k_norm.weight"), stream)?;
        let (idx_q_proj, b7) = upload_bf16_as_q8_0_soa(
            pack,
            &format!("{pfx}.indexer.q_proj.weight"),
            g.indexer_n_heads * g.indexer_head_dim,
            g.n_embd,
            stream,
        )?;
        let (idx_k_proj, b8) = upload_bf16_as_q8_0_soa(
            pack,
            &format!("{pfx}.indexer.k_proj.weight"),
            g.indexer_head_dim,
            g.n_embd,
            stream,
        )?;
        let (idx_q_norm, b9) = upload_tensor(pack, &format!("{pfx}.indexer.q_norm.weight"), stream)?;
        let (idx_k_norm, b10) =
            upload_tensor(pack, &format!("{pfx}.indexer.k_norm.weight"), stream)?;
        vram += b1 + b2 + b3 + b4 + b5 + b6 + b7 + b8 + b9 + b10;
        let mixer = Qwen4MixerWeights::Qsa(Qwen4QsaWeights {
            attn_q,
            attn_k,
            attn_v,
            attn_output,
            attn_q_norm,
            attn_k_norm,
            idx_q_proj,
            idx_k_proj,
            idx_q_norm,
            idx_k_norm,
        });

        let (ffn_gate_inp, b1) = upload_tensor(pack, &format!("{pfx}.ffn_gate_inp.weight"), stream)?;
        let (ffn_gate_shexp, b2) =
            upload_q8_0_soa_tensor(pack, &format!("{pfx}.ffn_gate_shexp.weight"), stream)?;
        let (ffn_up_shexp, b3) =
            upload_q8_0_soa_tensor(pack, &format!("{pfx}.ffn_up_shexp.weight"), stream)?;
        let (ffn_down_shexp, b4) =
            upload_q8_0_soa_tensor(pack, &format!("{pfx}.ffn_down_shexp.weight"), stream)?;
        let (ffn_gate_inp_shexp, b5) =
            upload_tensor(pack, &format!("{pfx}.ffn_gate_inp_shexp.weight"), stream)?;
        vram += b1 + b2 + b3 + b4 + b5;

        // Routed experts come from the dedicated MTP experts section,
        // NOT the main `experts` section.
        let blob_bytes = espec.blob_bytes as usize;
        let layer_exp_bytes = g.n_expert * blob_bytes;
        let mut host_exp = vec![0u8; layer_exp_bytes];
        pack.read_exact_at(espec.file_offset, &mut host_exp)?;
        let mut experts_blob = DeviceBuf::alloc(layer_exp_bytes)?;
        experts_blob.copy_from_host_async(&host_exp, stream)?;
        let base_ptr = experts_blob.as_ptr() as u64;
        let mut ptrs_host = Vec::with_capacity(g.n_expert);
        for e in 0..g.n_expert {
            ptrs_host.push(base_ptr + (e * blob_bytes) as u64);
        }
        let ptrs_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(
                ptrs_host.as_ptr() as *const u8,
                ptrs_host.len() * std::mem::size_of::<u64>(),
            )
        };
        let mut expert_ptrs = DeviceBuf::alloc(ptrs_bytes.len())?;
        expert_ptrs.copy_from_host_async(ptrs_bytes, stream)?;
        stream.sync()?;
        vram += layer_exp_bytes + ptrs_bytes.len();

        let (output_hc, b_ohc) = load_hc_weights(
            pack,
            stream,
            force_bf16_hc,
            g,
            "mtp.output_hc_norm.weight",
            "mtp.output_hc_down.weight",
            "mtp.output_hc_up.weight",
            None,
        )?;
        vram += b_ohc;

        let layer = Qwen4LayerWeights {
            layer: 0,
            hc_attn,
            hc_ffn,
            mixer,
            ple: None,
            ffn_gate_inp,
            ffn_gate_shexp,
            ffn_up_shexp,
            ffn_down_shexp,
            ffn_gate_inp_shexp,
            experts_quant_type: espec.gu_type,
            experts_blob,
            expert_ptrs,
        };
        Ok(Self {
            layer,
            pre_fc_norm_embedding,
            pre_fc_norm_hidden,
            fc_embedding,
            fc_hidden,
            output_hc,
            total_vram_bytes: vram,
        })
    }
}

#[cfg(test)]
mod mtp_weights_tests {
    use super::mtp_tensor_names;

    #[test]
    fn mtp_tensor_names_match_scope_contract() {
        let names = mtp_tensor_names();
        assert_eq!(names.len(), 30, "MTP contract is exactly 30 dense tensors");
        let expected = [
            "mtp.pre_fc_norm_embedding.weight",
            "mtp.pre_fc_norm_hidden.weight",
            "mtp.fc_embedding.weight",
            "mtp.fc_hidden.weight",
            "mtp.output_hc_norm.weight",
            "mtp.output_hc_down.weight",
            "mtp.output_hc_up.weight",
            "mtp.blk.0.hc_attn_norm.weight",
            "mtp.blk.0.hc_attn_down.weight",
            "mtp.blk.0.hc_attn_up.weight",
            "mtp.blk.0.hc_attn_inject.weight",
            "mtp.blk.0.attn_q.weight",
            "mtp.blk.0.attn_k.weight",
            "mtp.blk.0.attn_v.weight",
            "mtp.blk.0.attn_output.weight",
            "mtp.blk.0.attn_q_norm.weight",
            "mtp.blk.0.attn_k_norm.weight",
            "mtp.blk.0.indexer.q_proj.weight",
            "mtp.blk.0.indexer.k_proj.weight",
            "mtp.blk.0.indexer.q_norm.weight",
            "mtp.blk.0.indexer.k_norm.weight",
            "mtp.blk.0.hc_ffn_norm.weight",
            "mtp.blk.0.hc_ffn_down.weight",
            "mtp.blk.0.hc_ffn_up.weight",
            "mtp.blk.0.hc_ffn_inject.weight",
            "mtp.blk.0.ffn_gate_inp.weight",
            "mtp.blk.0.ffn_gate_shexp.weight",
            "mtp.blk.0.ffn_up_shexp.weight",
            "mtp.blk.0.ffn_down_shexp.weight",
            "mtp.blk.0.ffn_gate_inp_shexp.weight",
        ];
        for e in expected {
            assert!(names.iter().any(|n| n == e), "missing MTP tensor name {e}");
        }
        // No duplicates, and no collision with main-layer `blk.*` names:
        // every MTP name is namespaced under `mtp.`.
        let mut sorted = names.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted.len(), names.len(), "duplicate MTP tensor names");
        for n in &names {
            assert!(n.starts_with("mtp."), "MTP name {n} must be mtp.* namespaced");
            assert!(
                !n.starts_with("blk."),
                "MTP name {n} collides with a main-layer blk.* name"
            );
        }
    }
}
