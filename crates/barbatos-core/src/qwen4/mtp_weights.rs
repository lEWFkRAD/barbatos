//! GPU weight loader for the Qwen4 NextN/MTP speculative decoding head (`mtp.blk.0`).
//!
//! Kept in its own module under `qwen4/` so `qwen4_weights.rs` stays focused on the base model
//! while reusing its `load_hc_weights` / Q8_0 SoA upload helpers.

use anyhow::{anyhow, Result};
use barbatos_cuda_sys::{CudaStream, DeviceBuf};
use barbatos_loader::{BasaltContainer, ModelPack, Qwen4ModelGeometry};

use crate::qwen4_weights::{
    load_hc_weights, upload_bf16_as_q8_0_soa, upload_q8_0_soa_tensor, upload_tensor,
    Qwen4HcWeights, Qwen4LayerWeights, Qwen4MixerWeights, Qwen4QsaWeights,
};

/// Every dense tensor name the MTP loader requests from the pack, in load
/// order. Pure / GPU-free so unit tests (and pack-manifest checks) can
/// assert the mapping without a GPU. The contract is the 30 dense tensors
/// measured in the Looped-Gen4 pack manifest:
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
            if pack.tensor_meta(&name).is_none() && pack.dense_i8_tensor(&name).is_none() {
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
        // The pack stores the fusion projections as raw Q8_0 (or dense_i8) tensors,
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
        // NOT the main `experts` section. Preserves Metal / mmap expert path
        // matching `Qwen4Weights::load`.
        let blob_bytes = espec.blob_bytes as usize;
        let layer_exp_bytes = g.n_expert * blob_bytes;
        let disable_mmap = std::env::var("BARBATOS_DISABLE_MMAP_EXPERTS")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let experts_blob = if !disable_mmap {
            if let Some(mapped) = DeviceBuf::map_expert_slab_readonly(
                pack.file(),
                espec.file_offset,
                g.n_expert,
                blob_bytes,
            )? {
                mapped
            } else if let Some(mapped) =
                DeviceBuf::map_file_readonly(pack.file(), espec.file_offset, layer_exp_bytes)?
            {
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
            // MTP layer experts are fully device-resident; no pinned host staging.
            experts_host_staging: None,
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
mod tests {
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
