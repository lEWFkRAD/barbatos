//! GPU weight loader for Inkling 2 Mini (`BASALTMF` v2 -> Blackwell SM120 VRAM).
//!
//! Loads all dense Q8_0/BF16/F32 tensors + 24x128 routed experts (NVFP4 L0-19, Q8_0 L20-23)
//! using a reusable pinned staging buffer, and constructs the immutable base expert pointer table
//! `[24][128]` for live RSI overlays.

use std::time::Instant;

use anyhow::{anyhow, ensure, Context, Result};
use barbatos_cuda_sys::{CudaStream, DeviceBuf, PinnedBuf};
use barbatos_loader::{LoopModelGeometry, ModelPack};

pub struct LoopCtrlWeights {
    pub msg_query: DeviceBuf, // F32 [4, 2304]
    // Order: 0=q, 1=k, 2=v, 3=ffn
    pub down: [DeviceBuf; 4],   // BF16 [64, 4608]
    pub gain: [DeviceBuf; 4],   // BF16 [2304, 64]
    pub forget: [DeviceBuf; 4], // BF16 [2304, 64]
}

pub struct LayerWeights {
    pub layer: usize,
    pub is_full: bool,
    pub expert_quant_type: i32, // 40 = NVFP4, 8 = Q8_0
    pub expert_blob_bytes: u64,

    // Norms & residual queries
    pub attn_res_query: Option<DeviceBuf>, // None for layer 0; F32 [1, 2304] SWA or [3, 2304] Full
    pub attn_norm: Option<DeviceBuf>,      // SWA: F32 [2304]
    pub attn_q_norm: Option<DeviceBuf>,    // Full: F32 [2304]
    pub attn_k_norm: Option<DeviceBuf>,    // Full: F32 [2304]
    pub attn_v_norm: Option<DeviceBuf>,    // Full: F32 [2304]

    // Attention projections (Q8_0)
    pub attn_q: DeviceBuf,                   // Q8_0 [3072, 2304]
    pub attn_rel: DeviceBuf,                 // Q8_0 [384, 2304]
    pub attn_gate: DeviceBuf,                // Q8_0 [3072, 2304]
    pub attn_sink: DeviceBuf,                // Q8_0 [24, 2304]
    pub attn_k: DeviceBuf,                   // Q8_0 [1024, 2304]
    pub attn_v: DeviceBuf,                   // Q8_0 [1024, 2304]
    pub attn_k_conv_proj: Option<DeviceBuf>, // Full: Q8_0 [32, 2304]
    pub attn_v_conv_proj: Option<DeviceBuf>, // Full: Q8_0 [32, 2304]
    pub attn_output: DeviceBuf,              // Q8_0 [2304, 3072]

    // Attention convs, clips, rel bias (F32)
    pub attn_k_conv: DeviceBuf,    // F32 [1024, 4]
    pub attn_v_conv: DeviceBuf,    // F32 [1024, 4]
    pub attn_q_clip: DeviceBuf,    // F32 [24, 128]
    pub attn_rel_clip: DeviceBuf,  // F32 [24, 16]
    pub attn_rel_bias: DeviceBuf,  // F32 [16, 1024]
    pub attn_post_conv: DeviceBuf, // F32 [2304, 4]

    // FFN / MoE
    pub ffn_res_query: DeviceBuf, // F32 [2304]
    pub ffn_norm: DeviceBuf,      // F32 [2304]
    pub router_w: DeviceBuf,      // F32 [128, 2304]
    pub router_bias: DeviceBuf,   // F32 [128]
    pub ffn_post_conv: DeviceBuf, // F32 [2304, 4]

    // Looped core controllers (layers 6..18 only)
    pub loop_ctrl: Option<LoopCtrlWeights>,

    // Immutable base expert slab for this layer (128 experts contiguous)
    pub experts_slab: DeviceBuf,
    // Default GPU pointer table `[128]` u64 addresses pointing into `experts_slab`
    pub base_expert_ptrs_dev: DeviceBuf,
}

pub struct Inkling2Weights {
    pub geo: LoopModelGeometry,
    pub token_embd: DeviceBuf,       // BF16 [vocab, 2304]
    pub token_embd_norm: DeviceBuf,  // F32 [2304]
    pub output_res_query: DeviceBuf, // F32 [2304]
    pub output_norm: DeviceBuf,      // F32 [2304]
    pub output_weight: DeviceBuf,    // BF16 [vocab, 2304]
    pub layers: Vec<LayerWeights>,
    /// Host copy of immutable base GPU pointers `[24][128]` (for initializing `ExpertOverlayRegistry`)
    pub base_expert_ptrs_host: Vec<[u64; 128]>,
    pub total_vram_bytes: u64,
    pub load_elapsed_ms: u64,
}

/// Repacks legacy 34-byte AoS Q8_0 tensor (`[out_dim, in_dim/32] * 34 B`) into 16-byte-aligned SoA
/// (`[qs: out_dim * in_dim bytes | ds: out_dim * (in_dim/32) * 2 bytes]`) for 128-bit `int4` coalesced loads!
/// Uses exact same byte count (0 extra VRAM!).
fn upload_q8_0_soa_tensor(
    pack: &dyn ModelPack,
    name: &str,
    staging: &mut PinnedBuf,
    stream: &CudaStream,
    total_vram: &mut u64,
) -> Result<DeviceBuf> {
    let spec = pack
        .tensor_meta(name)
        .ok_or_else(|| anyhow!("missing tensor '{name}'"))?;
    let bytes = spec.bytes as usize;
    ensure!(
        bytes.is_multiple_of(34),
        "Q8_0 tensor '{name}' has invalid byte length {bytes} (must be a multiple of 34)"
    );
    let mut raw = vec![0u8; bytes];
    pack.read_tensor_into(name, &mut raw)?;

    let n_blocks = bytes / 34;
    let qs_total = n_blocks * 32;
    let mut dev = DeviceBuf::alloc(bytes)
        .with_context(|| format!("allocating VRAM for SoA {name} ({bytes} B)"))?;
    *total_vram += bytes as u64;

    if bytes <= staging.bytes() {
        let dst = &mut staging.as_mut_slice()[..bytes];
        let (qs_dst, ds_dst) = dst.split_at_mut(qs_total);
        for b in 0..n_blocks {
            let s = &raw[b * 34..(b + 1) * 34];
            ds_dst[b * 2] = s[0];
            ds_dst[b * 2 + 1] = s[1];
            qs_dst[b * 32..(b + 1) * 32].copy_from_slice(&s[2..34]);
        }
        dev.copy_from_host_async(&staging.as_slice()[..bytes], stream)?;
        stream.sync()?;
    } else {
        let mut soa = vec![0u8; bytes];
        let (qs_dst, ds_dst) = soa.split_at_mut(qs_total);
        for b in 0..n_blocks {
            let s = &raw[b * 34..(b + 1) * 34];
            ds_dst[b * 2] = s[0];
            ds_dst[b * 2 + 1] = s[1];
            qs_dst[b * 32..(b + 1) * 32].copy_from_slice(&s[2..34]);
        }
        let chunk_sz = staging.bytes();
        let mut off = 0usize;
        while off < bytes {
            let take = (bytes - off).min(chunk_sz);
            staging.as_mut_slice()[..take].copy_from_slice(&soa[off..off + take]);
            dev.copy_range_h2d_async(off, &staging.as_slice()[..take], stream)?;
            stream.sync()?;
            off += take;
        }
    }
    Ok(dev)
}

/// Transposes `attn_rel_bias.weight` from `[16, 1024]` -> `[1024, 16]` at load time so attention
/// reads all 16 relative-bias taps for a distance `dist` in ONE coalesced 64B cache line (32x less L1 traffic!).
fn upload_rel_bias_transposed(
    pack: &dyn ModelPack,
    name: &str,
    staging: &mut PinnedBuf,
    stream: &CudaStream,
    total_vram: &mut u64,
) -> Result<DeviceBuf> {
    let spec = pack
        .tensor_meta(name)
        .ok_or_else(|| anyhow!("missing tensor '{name}'"))?;
    let bytes = spec.bytes as usize;
    ensure!(
        bytes == 16 * 1024 * 4,
        "expected [16, 1024] f32 rel_bias for '{name}' (65536 B), got {bytes} B"
    );
    ensure!(
        bytes <= staging.bytes(),
        "staging buffer ({} B) smaller than rel_bias tensor '{name}' ({bytes} B)",
        staging.bytes()
    );
    let mut raw = vec![0u8; bytes];
    pack.read_tensor_into(name, &mut raw)?;
    let dst = &mut staging.as_mut_slice()[..bytes];
    for r in 0..16usize {
        for c in 0..1024usize {
            let src_off = (r * 1024 + c) * 4;
            let dst_off = (c * 16 + r) * 4;
            dst[dst_off..dst_off + 4].copy_from_slice(&raw[src_off..src_off + 4]);
        }
    }
    let mut dev = DeviceBuf::alloc(bytes)
        .with_context(|| format!("allocating VRAM for transposed {name}"))?;
    *total_vram += bytes as u64;
    dev.copy_from_host_async(&staging.as_slice()[..bytes], stream)?;
    stream.sync()?;
    Ok(dev)
}

fn upload_tensor(
    pack: &dyn ModelPack,
    name: &str,
    staging: &mut PinnedBuf,
    stream: &CudaStream,
    total_vram: &mut u64,
) -> Result<DeviceBuf> {
    let spec = pack
        .tensor_meta(name)
        .ok_or_else(|| anyhow!("missing tensor '{name}'"))?;
    let bytes = spec.bytes as usize;
    let mut dev = DeviceBuf::alloc(bytes)
        .with_context(|| format!("allocating VRAM for {name} ({bytes} B)"))?;
    *total_vram += bytes as u64;

    if bytes <= staging.bytes() {
        pack.read_tensor_into(name, &mut staging.as_mut_slice()[..bytes])?;
        dev.copy_from_host_async(&staging.as_slice()[..bytes], stream)?;
        stream.sync()?;
    } else {
        // Large tensor (e.g. token_embd.weight / output.weight ~922 MiB): read into Vec & stream in chunks
        let mut host = vec![0u8; bytes];
        pack.read_tensor_into(name, &mut host)?;
        let chunk_sz = staging.bytes();
        let mut off = 0usize;
        while off < bytes {
            let take = (bytes - off).min(chunk_sz);
            staging.as_mut_slice()[..take].copy_from_slice(&host[off..off + take]);
            dev.copy_range_h2d_async(off, &staging.as_slice()[..take], stream)?;
            stream.sync()?;
            off += take;
        }
    }
    Ok(dev)
}

impl Inkling2Weights {
    pub fn load_from_pack(pack: &dyn ModelPack, stream: &CudaStream) -> Result<Self> {
        let t0 = Instant::now();
        let geo = pack.geometry().clone();
        ensure!(
            geo.n_expert == 128,
            "Inkling 2 executor requires exactly 128 routed experts, got {}",
            geo.n_expert
        );
        ensure!(
            geo.swa_pattern.len() >= geo.n_layers,
            "model geometry swa_pattern length ({}) < n_layers ({})",
            geo.swa_pattern.len(),
            geo.n_layers
        );
        let mut staging = PinnedBuf::alloc(64 * 1024 * 1024)?; // 64 MiB pinned staging
        let mut total_vram = 0u64;

        let token_embd = upload_tensor(
            pack,
            "token_embd.weight",
            &mut staging,
            stream,
            &mut total_vram,
        )?;
        let token_embd_norm = upload_tensor(
            pack,
            "token_embd_norm.weight",
            &mut staging,
            stream,
            &mut total_vram,
        )?;
        let output_res_query = upload_tensor(
            pack,
            "output_res_query.weight",
            &mut staging,
            stream,
            &mut total_vram,
        )?;
        let output_norm = upload_tensor(
            pack,
            "output_norm.weight",
            &mut staging,
            stream,
            &mut total_vram,
        )?;
        let output_weight =
            upload_tensor(pack, "output.weight", &mut staging, stream, &mut total_vram)?;

        let mut layers = Vec::with_capacity(geo.n_layers);
        let mut base_expert_ptrs_host = Vec::with_capacity(geo.n_layers);

        for l in 0..geo.n_layers {
            let is_full = !geo.swa_pattern[l];
            let p = format!("blk.{l}");

            let attn_res_query = if l == 0 {
                None
            } else {
                Some(upload_tensor(
                    pack,
                    &format!("{p}.attn_res_query.weight"),
                    &mut staging,
                    stream,
                    &mut total_vram,
                )?)
            };
            let (attn_norm, attn_q_norm, attn_k_norm, attn_v_norm) = if is_full {
                (
                    None,
                    Some(upload_tensor(
                        pack,
                        &format!("{p}.attn_q_inp_norm.weight"),
                        &mut staging,
                        stream,
                        &mut total_vram,
                    )?),
                    Some(upload_tensor(
                        pack,
                        &format!("{p}.attn_k_inp_norm.weight"),
                        &mut staging,
                        stream,
                        &mut total_vram,
                    )?),
                    Some(upload_tensor(
                        pack,
                        &format!("{p}.attn_v_inp_norm.weight"),
                        &mut staging,
                        stream,
                        &mut total_vram,
                    )?),
                )
            } else {
                (
                    Some(upload_tensor(
                        pack,
                        &format!("{p}.attn_norm.weight"),
                        &mut staging,
                        stream,
                        &mut total_vram,
                    )?),
                    None,
                    None,
                    None,
                )
            };

            let attn_q = upload_q8_0_soa_tensor(
                pack,
                &format!("{p}.attn_q.weight"),
                &mut staging,
                stream,
                &mut total_vram,
            )?;
            let attn_rel = upload_q8_0_soa_tensor(
                pack,
                &format!("{p}.attn_rel.weight"),
                &mut staging,
                stream,
                &mut total_vram,
            )?;
            let attn_gate = upload_q8_0_soa_tensor(
                pack,
                &format!("{p}.attn_gate.weight"),
                &mut staging,
                stream,
                &mut total_vram,
            )?;
            let attn_sink = upload_q8_0_soa_tensor(
                pack,
                &format!("{p}.attn_sink.weight"),
                &mut staging,
                stream,
                &mut total_vram,
            )?;
            let attn_k = upload_q8_0_soa_tensor(
                pack,
                &format!("{p}.attn_k.weight"),
                &mut staging,
                stream,
                &mut total_vram,
            )?;
            let attn_v = upload_q8_0_soa_tensor(
                pack,
                &format!("{p}.attn_v.weight"),
                &mut staging,
                stream,
                &mut total_vram,
            )?;
            let attn_k_conv_proj = if is_full {
                Some(upload_q8_0_soa_tensor(
                    pack,
                    &format!("{p}.attn_k_conv_proj.weight"),
                    &mut staging,
                    stream,
                    &mut total_vram,
                )?)
            } else {
                None
            };
            let attn_v_conv_proj = if is_full {
                Some(upload_q8_0_soa_tensor(
                    pack,
                    &format!("{p}.attn_v_conv_proj.weight"),
                    &mut staging,
                    stream,
                    &mut total_vram,
                )?)
            } else {
                None
            };
            let attn_output = upload_q8_0_soa_tensor(
                pack,
                &format!("{p}.attn_output.weight"),
                &mut staging,
                stream,
                &mut total_vram,
            )?;

            let attn_k_conv = upload_tensor(
                pack,
                &format!("{p}.attn_k_conv.weight"),
                &mut staging,
                stream,
                &mut total_vram,
            )?;
            let attn_v_conv = upload_tensor(
                pack,
                &format!("{p}.attn_v_conv.weight"),
                &mut staging,
                stream,
                &mut total_vram,
            )?;
            let attn_q_clip = upload_tensor(
                pack,
                &format!("{p}.attn_q_clip.weight"),
                &mut staging,
                stream,
                &mut total_vram,
            )?;
            let attn_rel_clip = upload_tensor(
                pack,
                &format!("{p}.attn_rel_clip.weight"),
                &mut staging,
                stream,
                &mut total_vram,
            )?;
            let attn_rel_bias = upload_rel_bias_transposed(
                pack,
                &format!("{p}.attn_rel_bias.weight"),
                &mut staging,
                stream,
                &mut total_vram,
            )?;
            let attn_post_conv = upload_tensor(
                pack,
                &format!("{p}.attn_post_conv.weight"),
                &mut staging,
                stream,
                &mut total_vram,
            )?;

            let ffn_res_query = upload_tensor(
                pack,
                &format!("{p}.ffn_res_query.weight"),
                &mut staging,
                stream,
                &mut total_vram,
            )?;
            let ffn_norm = upload_tensor(
                pack,
                &format!("{p}.ffn_norm.weight"),
                &mut staging,
                stream,
                &mut total_vram,
            )?;
            let router_w = upload_tensor(
                pack,
                &format!("{p}.ffn_gate_inp.weight"),
                &mut staging,
                stream,
                &mut total_vram,
            )?;
            let router_bias = upload_tensor(
                pack,
                &format!("{p}.exp_probs_b.bias"),
                &mut staging,
                stream,
                &mut total_vram,
            )?;
            let ffn_post_conv = upload_tensor(
                pack,
                &format!("{p}.ffn_post_conv.weight"),
                &mut staging,
                stream,
                &mut total_vram,
            )?;

            let loop_ctrl = if l >= geo.loop_start && l < geo.loop_end {
                let msg_query = upload_tensor(
                    pack,
                    &format!("{p}.loop_msg_query.weight"),
                    &mut staging,
                    stream,
                    &mut total_vram,
                )?;
                let names = ["q", "k", "v", "ffn"];
                let mut down = Vec::with_capacity(4);
                let mut gain = Vec::with_capacity(4);
                let mut forget = Vec::with_capacity(4);
                for nm in names {
                    down.push(upload_tensor(
                        pack,
                        &format!("{p}.loop_{nm}_ctrl_down.weight"),
                        &mut staging,
                        stream,
                        &mut total_vram,
                    )?);
                    gain.push(upload_tensor(
                        pack,
                        &format!("{p}.loop_{nm}_ctrl_gain.weight"),
                        &mut staging,
                        stream,
                        &mut total_vram,
                    )?);
                    forget.push(upload_tensor(
                        pack,
                        &format!("{p}.loop_{nm}_ctrl_forget.weight"),
                        &mut staging,
                        stream,
                        &mut total_vram,
                    )?);
                }
                Some(LoopCtrlWeights {
                    msg_query,
                    down: down.try_into().ok().unwrap(),
                    gain: gain.try_into().ok().unwrap(),
                    forget: forget.try_into().ok().unwrap(),
                })
            } else {
                None
            };

            // Upload all 128 routed experts for this layer into one contiguous DeviceBuf
            let exp_spec = pack
                .expert_layer(l)
                .ok_or_else(|| anyhow!("missing expert layer spec {l}"))?;
            let blob_bytes = exp_spec.blob_bytes as usize;
            ensure!(
                blob_bytes <= staging.bytes(),
                "expert blob size ({blob_bytes} B) exceeds staging buffer ({} B) at layer {l}",
                staging.bytes()
            );
            let slab_bytes = blob_bytes
                .checked_mul(geo.n_expert)
                .ok_or_else(|| anyhow!("expert slab byte size overflow at layer {l}"))?;
            let mut experts_slab = DeviceBuf::alloc(slab_bytes)
                .with_context(|| format!("allocating expert slab L{l} ({slab_bytes} B)"))?;
            total_vram += slab_bytes as u64;

            for e in 0..geo.n_expert {
                pack.read_expert_blob_into(l, e, &mut staging.as_mut_slice()[..blob_bytes])?;
                experts_slab.copy_range_h2d_async(
                    e * blob_bytes,
                    &staging.as_slice()[..blob_bytes],
                    stream,
                )?;
                stream.sync()?;
            }

            let base_addr = experts_slab.device_addr();
            let mut ptrs = [0u64; 128];
            for (e, slot) in ptrs.iter_mut().enumerate().take(geo.n_expert.min(128)) {
                *slot = base_addr + (e as u64) * exp_spec.blob_bytes;
            }
            let ptr_bytes: &[u8] =
                unsafe { std::slice::from_raw_parts(ptrs.as_ptr() as *const u8, ptrs.len() * 8) };
            let mut base_expert_ptrs_dev = DeviceBuf::alloc(ptr_bytes.len())?;
            base_expert_ptrs_dev.copy_from_host_async(ptr_bytes, stream)?;
            stream.sync()?;
            total_vram += ptr_bytes.len() as u64;

            base_expert_ptrs_host.push(ptrs);
            layers.push(LayerWeights {
                layer: l,
                is_full,
                expert_quant_type: exp_spec.gu_type,
                expert_blob_bytes: exp_spec.blob_bytes,
                attn_res_query,
                attn_norm,
                attn_q_norm,
                attn_k_norm,
                attn_v_norm,
                attn_q,
                attn_rel,
                attn_gate,
                attn_sink,
                attn_k,
                attn_v,
                attn_k_conv_proj,
                attn_v_conv_proj,
                attn_output,
                attn_k_conv,
                attn_v_conv,
                attn_q_clip,
                attn_rel_clip,
                attn_rel_bias,
                attn_post_conv,
                ffn_res_query,
                ffn_norm,
                router_w,
                router_bias,
                ffn_post_conv,
                loop_ctrl,
                experts_slab,
                base_expert_ptrs_dev,
            });
        }

        let load_elapsed_ms = t0.elapsed().as_millis() as u64;
        Ok(Self {
            geo,
            token_embd,
            token_embd_norm,
            output_res_query,
            output_norm,
            output_weight,
            layers,
            base_expert_ptrs_host,
            total_vram_bytes: total_vram,
            load_elapsed_ms,
        })
    }
}
