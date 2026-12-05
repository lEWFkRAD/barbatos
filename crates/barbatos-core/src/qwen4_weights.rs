//! GPU weight loader for Looped Qwen4-35B-A3B (`BASALTMF v2`, `arch = "qwen4_moe"`).
//!
//! Keeps the 10.73 GiB Q4_0 PLE n-gram table offloaded on NVMe (`0 GiB` VRAM) and loads
//! routed experts (`L0..35` NVFP4 + `L36..39` Q8_0 coda), Q8_0 dense projections, BF16
//! embed/head/HC/router, and F32 norms (~22.0 GiB VRAM total).

use std::sync::Arc;

use anyhow::{anyhow, Context, Result};
use barbatos_cuda_sys::{CudaStream, DeviceBuf};
use barbatos_loader::{BasaltContainer, ModelPack, Qwen4ModelGeometry};

pub struct Qwen4HcWeights {
    pub norm: DeviceBuf,            // F32 [4 * H] (+1 folded)
    pub down: DeviceBuf,            // BF16 [hc_lowrank, 4 * H]
    pub up: DeviceBuf,              // BF16 [4 * H, hc_lowrank]
    pub inject: Option<DeviceBuf>,  // BF16 [4, 4 * H] (None for output_hc)
}

pub struct Qwen4GdnWeights {
    pub attn_qkv: DeviceBuf,   // Q8_0 [8192, 2048]
    pub attn_gate: DeviceBuf,  // Q8_0 [4096, 2048]
    pub ssm_out: DeviceBuf,    // Q8_0 [2048, 4096]
    pub ssm_alpha: DeviceBuf,  // BF16 [32, 2048]
    pub ssm_beta: DeviceBuf,   // BF16 [32, 2048]
    pub ssm_a: DeviceBuf,      // F32 [32] (-exp(A_log))
    pub ssm_dt_bias: DeviceBuf,// F32 [32]
    pub ssm_conv1d: DeviceBuf, // F32 [8192, 4]
    pub ssm_norm: DeviceBuf,   // F32 [128] (NO +1 offset!)
}

pub struct Qwen4QsaWeights {
    pub attn_q: DeviceBuf,         // Q8_0 [8192, 2048] (16 * [q(256)|gate(256)])
    pub attn_k: DeviceBuf,         // Q8_0 [512, 2048]
    pub attn_v: DeviceBuf,         // Q8_0 [512, 2048]
    pub attn_output: DeviceBuf,    // Q8_0 [2048, 4096]
    pub attn_q_norm: DeviceBuf,    // F32 [256] (+1 folded)
    pub attn_k_norm: DeviceBuf,    // F32 [256] (+1 folded)
    pub idx_q_proj: DeviceBuf,     // BF16 [512, 2048]
    pub idx_k_proj: DeviceBuf,     // BF16 [128, 2048]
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
    pub token_embd: DeviceBuf,  // BF16 [248320, 2048]
    pub output: DeviceBuf,      // BF16 [248320, 2048]
    pub output_hc: Qwen4HcWeights,
    pub layers: Vec<Qwen4LayerWeights>,
    pub total_vram_bytes: usize,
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
        let mut vram = 0usize;

        let (token_embd, b) = upload_tensor(&pack, "token_embd.weight", stream)?;
        vram += b;
        let (output, b) = upload_tensor(&pack, "output.weight", stream)?;
        vram += b;

        let (out_norm, b1) = upload_tensor(&pack, "output_hc_norm.weight", stream)?;
        let (out_down, b2) = upload_tensor(&pack, "output_hc_down.weight", stream)?;
        let (out_up, b3) = upload_tensor(&pack, "output_hc_up.weight", stream)?;
        vram += b1 + b2 + b3;
        let output_hc = Qwen4HcWeights {
            norm: out_norm,
            down: out_down,
            up: out_up,
            inject: None,
        };

        let mut layers = Vec::with_capacity(g.n_layers);
        for l in 0..g.n_layers {
            let pfx = format!("blk.{l}");
            let (ha_n, b1) = upload_tensor(&pack, &format!("{pfx}.hc_attn_norm.weight"), stream)?;
            let (ha_d, b2) = upload_tensor(&pack, &format!("{pfx}.hc_attn_down.weight"), stream)?;
            let (ha_u, b3) = upload_tensor(&pack, &format!("{pfx}.hc_attn_up.weight"), stream)?;
            let (ha_i, b4) = upload_tensor(&pack, &format!("{pfx}.hc_attn_inject.weight"), stream)?;
            vram += b1 + b2 + b3 + b4;
            let hc_attn = Qwen4HcWeights {
                norm: ha_n,
                down: ha_d,
                up: ha_u,
                inject: Some(ha_i),
            };

            let (hf_n, b1) = upload_tensor(&pack, &format!("{pfx}.hc_ffn_norm.weight"), stream)?;
            let (hf_d, b2) = upload_tensor(&pack, &format!("{pfx}.hc_ffn_down.weight"), stream)?;
            let (hf_u, b3) = upload_tensor(&pack, &format!("{pfx}.hc_ffn_up.weight"), stream)?;
            let (hf_i, b4) = upload_tensor(&pack, &format!("{pfx}.hc_ffn_inject.weight"), stream)?;
            vram += b1 + b2 + b3 + b4;
            let hc_ffn = Qwen4HcWeights {
                norm: hf_n,
                down: hf_d,
                up: hf_u,
                inject: Some(hf_i),
            };

            let mixer = if g.full_pattern[l] {
                let (attn_q, b1) = upload_tensor(&pack, &format!("{pfx}.attn_q.weight"), stream)?;
                let (attn_k, b2) = upload_tensor(&pack, &format!("{pfx}.attn_k.weight"), stream)?;
                let (attn_v, b3) = upload_tensor(&pack, &format!("{pfx}.attn_v.weight"), stream)?;
                let (attn_output, b4) = upload_tensor(&pack, &format!("{pfx}.attn_output.weight"), stream)?;
                let (attn_q_norm, b5) = upload_tensor(&pack, &format!("{pfx}.attn_q_norm.weight"), stream)?;
                let (attn_k_norm, b6) = upload_tensor(&pack, &format!("{pfx}.attn_k_norm.weight"), stream)?;
                let (idx_q_proj, b7) = upload_tensor(&pack, &format!("{pfx}.indexer.q_proj.weight"), stream)?;
                let (idx_k_proj, b8) = upload_tensor(&pack, &format!("{pfx}.indexer.k_proj.weight"), stream)?;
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
                let (attn_qkv, b1) = upload_tensor(&pack, &format!("{pfx}.attn_qkv.weight"), stream)?;
                let (attn_gate, b2) = upload_tensor(&pack, &format!("{pfx}.attn_gate.weight"), stream)?;
                let (ssm_out, b3) = upload_tensor(&pack, &format!("{pfx}.ssm_out.weight"), stream)?;
                let (ssm_alpha, b4) = upload_tensor(&pack, &format!("{pfx}.ssm_alpha.weight"), stream)?;
                let (ssm_beta, b5) = upload_tensor(&pack, &format!("{pfx}.ssm_beta.weight"), stream)?;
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
            let (ffn_gate_shexp, b2) = upload_tensor(&pack, &format!("{pfx}.ffn_gate_shexp.weight"), stream)?;
            let (ffn_up_shexp, b3) = upload_tensor(&pack, &format!("{pfx}.ffn_up_shexp.weight"), stream)?;
            let (ffn_down_shexp, b4) = upload_tensor(&pack, &format!("{pfx}.ffn_down_shexp.weight"), stream)?;
            let (ffn_gate_inp_shexp, b5) = upload_tensor(&pack, &format!("{pfx}.ffn_gate_inp_shexp.weight"), stream)?;
            vram += b1 + b2 + b3 + b4 + b5;

            // Load contiguous routed experts for layer `l` (`n_expert * blob_bytes`)
            let espec = pack
                .expert_layer(l)
                .ok_or_else(|| anyhow!("missing expert_layer {l}"))?;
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
            output_hc,
            layers,
            total_vram_bytes: vram,
        })
    }
}
