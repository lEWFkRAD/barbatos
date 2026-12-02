//! DFlash2 speculative drafter metadata/weight loader + unified speculative verification helper.
//!
//! Inkling 2 Mini ships a 5-block DFlash2 drafter (`dflash2/weights`, ~622 MiB, block_size=8,
//! mask_token_id=200056) alongside the target model. Combined with `CorpusNgramDrafter`,
//! Kiln verifies candidate multi-token draft blocks in a single batched `forward_chunk` window.

use anyhow::Result;
use kiln_cuda_sys::{CudaStream, DeviceBuf, PinnedBuf};
use kiln_loader::{Dflash2Geometry, ModelPack};

pub struct Dflash2Weights {
    pub geo: Dflash2Geometry,
    pub total_vram_bytes: u64,
    pub fc: DeviceBuf,
    pub hidden_norm: DeviceBuf,
    pub norm: DeviceBuf,
    pub selector_hidden: DeviceBuf,
    pub selector_pred: DeviceBuf,
    pub selector_succ: DeviceBuf,
}

impl Dflash2Weights {
    /// Loads the core DFlash2 projection & selector tensors from `dflash2/weights` into VRAM.
    pub fn load_if_present(pack: &dyn ModelPack, stream: &CudaStream) -> Result<Option<Self>> {
        let Some(geo) = pack.dflash2_geometry().cloned() else {
            return Ok(None);
        };
        let names = [
            "dflash2.fc.weight",
            "dflash2.hidden_norm.weight",
            "dflash2.norm.weight",
            "dflash2.selector.hidden.weight",
            "dflash2.selector.pred",
            "dflash2.selector.succ",
        ];
        for n in names {
            if pack.tensor_meta(n).is_none() {
                return Ok(None);
            }
        }

        let mut staging = PinnedBuf::alloc(32 * 1024 * 1024)?;
        let mut total_vram = 0u64;
        let mut load_one = |name: &str| -> Result<DeviceBuf> {
            let spec = pack.tensor_meta(name).unwrap();
            let bytes = spec.bytes as usize;
            let mut dev = DeviceBuf::alloc(bytes)?;
            total_vram += bytes as u64;
            if bytes <= staging.bytes() {
                pack.read_tensor_into(name, &mut staging.as_mut_slice()[..bytes])?;
                dev.copy_from_host_async(&staging.as_slice()[..bytes], stream)?;
                stream.sync()?;
            } else {
                let mut host = vec![0u8; bytes];
                pack.read_tensor_into(name, &mut host)?;
                let mut off = 0usize;
                while off < bytes {
                    let take = (bytes - off).min(staging.bytes());
                    staging.as_mut_slice()[..take].copy_from_slice(&host[off..off + take]);
                    dev.copy_range_h2d_async(off, &staging.as_slice()[..take], stream)?;
                    stream.sync()?;
                    off += take;
                }
            }
            Ok(dev)
        };

        let fc = load_one("dflash2.fc.weight")?;
        let hidden_norm = load_one("dflash2.hidden_norm.weight")?;
        let norm = load_one("dflash2.norm.weight")?;
        let selector_hidden = load_one("dflash2.selector.hidden.weight")?;
        let selector_pred = load_one("dflash2.selector.pred")?;
        let selector_succ = load_one("dflash2.selector.succ")?;

        Ok(Some(Self {
            geo,
            total_vram_bytes: total_vram,
            fc,
            hidden_norm,
            norm,
            selector_hidden,
            selector_pred,
            selector_succ,
        }))
    }
}

#[derive(Debug, Clone, Default)]
pub struct SpeculationStats {
    pub draft_proposals: u64,
    pub draft_tokens_proposed: u64,
    pub draft_tokens_accepted: u64,
}
