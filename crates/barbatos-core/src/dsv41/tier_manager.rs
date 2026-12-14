//! Expert tiering, Zipfian hot-expert placement, online hit profiling, and
//! multi-session batch miss coalescing for DeepSeek-V4.1-Flash-1214.
//!
//! The target RTX PRO 6000 has 95.59 GiB VRAM and 62 GiB DDR5. With the real
//! 5.88 GiB dense footprint, 0.65 GiB LM head, a 3 GiB-class reserve, 64 MiB
//! Engram staging and 16 concurrent sessions at 128K FP8 KV (~1.98 GiB), about
//! 84 GiB remains for routed experts:
//!
//! - IQ1_M (7,741,440 B/expert): ~294-295 hot experts per layer (of 384).
//! - IQ2_XXS (9,123,840 B/expert): ~250-251 hot experts per layer.
//! - Hybrid Hot-IQ2_XXS / Cold-IQ1_S: ~250-251 high-precision hot experts per
//!   layer in VRAM, with the remaining cold experts stored smaller (IQ1_S) in
//!   pinned RAM for streaming over PCIe 5.0.
//!
//! Pure-Rust std-only (uses only `super::slots::fp8_kv_bytes_per_session`).

use std::collections::HashMap;
use std::path::Path;

use super::slots::fp8_kv_bytes_per_session;

// ---------------------------------------------------------------------------
// Model expert geometry
// ---------------------------------------------------------------------------

pub const N_LAYERS: usize = 40;
pub const N_EXPERTS: usize = 384;
pub const TOP_K: usize = 6;
pub const HIDDEN: usize = 5120;
pub const INTERMEDIATE: usize = 2304;
pub const GIB: u64 = 1024 * 1024 * 1024;
pub const MIB: u64 = 1024 * 1024;

/// GGML quant formats supported for routed experts (spec 02 / 03).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExpertQuant {
    Iq1S,
    Iq1M,
    Iq2Xxs,
    Iq2Xs,
    Iq2S,
    Q2K,
    Q3K,
}

impl ExpertQuant {
    pub fn type_id(self) -> i32 {
        match self {
            Self::Iq1S => 19,
            Self::Iq1M => 29,
            Self::Iq2Xxs => 16,
            Self::Iq2Xs => 17,
            Self::Iq2S => 22,
            Self::Q2K => 10,
            Self::Q3K => 11,
        }
    }

    /// `(values_per_superblock, bytes_per_superblock)`.
    pub fn block(self) -> (u64, u64) {
        match self {
            Self::Iq1S => (256, 50),
            Self::Iq1M => (256, 56),
            Self::Iq2Xxs => (256, 66),
            Self::Iq2Xs => (256, 74),
            Self::Iq2S => (256, 82),
            Self::Q2K => (256, 84),
            Self::Q3K => (256, 110),
        }
    }

    /// Exact bytes of one expert (gate + up + down, 3 x I x H values).
    pub fn blob_bytes(self) -> u64 {
        let (v, b) = self.block();
        3 * (INTERMEDIATE as u64) * (HIDDEN as u64) / v * b
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Iq1S => "IQ1_S",
            Self::Iq1M => "IQ1_M",
            Self::Iq2Xxs => "IQ2_XXS",
            Self::Iq2Xs => "IQ2_XS",
            Self::Iq2S => "IQ2_S",
            Self::Q2K => "Q2_K",
            Self::Q3K => "Q3_K",
        }
    }
}

/// Memory budget inputs for the expert placement planner.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TierBudget {
    pub vram_bytes: u64,
    pub ram_bytes: u64,
    /// Real dense weight footprint (5.88 GiB on the target pack).
    pub dense_bytes: u64,
    /// LM head weights (0.65 GiB at Q8_0).
    pub head_bytes: u64,
    /// CUDA context, graph pool, activation scratch, cuBLAS workspace.
    pub reserve_bytes: u64,
    /// Double-buffered Engram staging ring.
    pub engram_staging_bytes: u64,
    /// DSpark drafter weights + scratch, if enabled.
    pub dspark_bytes: u64,
    /// Concurrent sessions sharing the KV budget.
    pub sessions: usize,
    /// Per-session context length (tokens).
    pub context_len: usize,
    /// OS / page-cache / pinned-staging headroom kept out of the RAM budget.
    pub ram_reserve_bytes: u64,
}

impl TierBudget {
    /// RTX PRO 6000 Blackwell multi-session default: 95.59 GiB VRAM,
    /// 62 GiB DDR5, 5.88 GiB real dense, 0.65 GiB head, 2 GiB reserve,
    /// 64 MiB Engram staging, 12 GiB RAM reserve, FP8 KV for `sessions` x
    /// `context_len`.
    pub fn rtx_pro_6000_multi_session(sessions: usize, context_len: usize) -> Self {
        Self {
            vram_bytes: (95.59 * GIB as f64) as u64,
            ram_bytes: 62 * GIB,
            dense_bytes: (5.88 * GIB as f64) as u64,
            head_bytes: 703_283_200,
            reserve_bytes: 2 * GIB,
            engram_staging_bytes: 64 * MIB,
            dspark_bytes: 0,
            sessions,
            context_len,
            ram_reserve_bytes: 12 * GIB,
        }
    }

    pub fn kv_bytes_total(&self) -> u64 {
        fp8_kv_bytes_per_session(self.context_len)
            .saturating_mul(self.sessions as u64)
    }

    pub fn fixed_vram_bytes(&self) -> u64 {
        self.dense_bytes
            .saturating_add(self.head_bytes)
            .saturating_add(self.reserve_bytes)
            .saturating_add(self.engram_staging_bytes)
            .saturating_add(self.dspark_bytes)
            .saturating_add(self.kv_bytes_total())
    }

    pub fn usable_ram_bytes(&self) -> u64 {
        self.ram_bytes.saturating_sub(self.ram_reserve_bytes)
    }
}

// ---------------------------------------------------------------------------
// Zipfian routing model
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ZipfParams {
    pub n_experts: usize,
    /// Zipf exponent s in weight_r = 1 / r^s, r = 1..=n_experts.
    pub exponent: f64,
}

impl ZipfParams {
    pub fn new(n_experts: usize, exponent: f64) -> Result<Self, String> {
        if n_experts == 0 {
            return Err("n_experts must be > 0".into());
        }
        if !(exponent.is_finite() && exponent > 0.0) {
            return Err(format!("Zipf exponent must be finite and > 0, got {exponent}"));
        }
        Ok(Self {
            n_experts,
            exponent,
        })
    }

    pub fn default_384() -> Self {
        Self {
            n_experts: N_EXPERTS,
            exponent: 1.0,
        }
    }
}

/// Normalized Zipf probabilities for ranks 1..=n (index 0 is rank 1).
pub fn zipf_weights(n: usize, exponent: f64) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    let mut raw: Vec<f64> = (1..=n)
        .map(|r| (r as f64).powf(-exponent))
        .collect();
    let sum: f64 = raw.iter().sum();
    if sum > 0.0 {
        for w in &mut raw {
            *w /= sum;
        }
    }
    raw
}

/// Expected routing hit rate when the top `hot_count` of `n` experts are resident
/// under a Zipf(s) routing distribution.
pub fn expected_hit_rate(hot_count: usize, n: usize, exponent: f64) -> f64 {
    if n == 0 {
        return 0.0;
    }
    let h = hot_count.min(n);
    let mut hot = 0.0f64;
    let mut total = 0.0f64;
    for r in 1..=n {
        let w = (r as f64).powf(-exponent);
        total += w;
        if r <= h {
            hot += w;
        }
    }
    if total > 0.0 {
        hot / total
    } else {
        0.0
    }
}

// ---------------------------------------------------------------------------
// Placement plan
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub struct ExpertPlacementPlan {
    pub hot_quant: ExpertQuant,
    pub cold_quant: ExpertQuant,
    /// Even hot-expert count per layer (base, +1 for the first `rem` layers).
    pub hot_experts_per_layer: Vec<usize>,
    pub hot_experts_total: usize,
    pub hot_bytes: u64,
    pub cold_experts_total: usize,
    pub cold_bytes: u64,
    pub cold_ram_bytes: u64,
    pub cold_ssd_bytes: u64,
    pub kv_bytes_total: u64,
    pub vram_fixed_bytes: u64,
    pub vram_free_after: u64,
    pub ram_free_after: u64,
    pub expected_hit_rate: f64,
    pub feasible: bool,
    pub notes: Vec<String>,
}

/// Plan the hot/cold expert split for the given budget and quant choices.
///
/// The hot set is filled evenly across all 40 layers (base, plus one extra for
/// the first `rem` layers, capped at 384/layer). Everything not hot is cold:
/// it is counted at `cold_quant` and either fits pinned RAM or spills to NVMe.
pub fn plan_expert_tier(
    budget: &TierBudget,
    hot_quant: ExpertQuant,
    cold_quant: ExpertQuant,
    zipf: ZipfParams,
) -> Result<ExpertPlacementPlan, String> {
    if budget.sessions == 0 {
        return Err("sessions must be > 0".into());
    }
    if budget.context_len == 0 {
        return Err("context_len must be > 0".into());
    }
    if zipf.n_experts != N_EXPERTS {
        return Err(format!(
            "ZipfParams n_experts {} != model N_EXPERTS {}",
            zipf.n_experts, N_EXPERTS
        ));
    }
    ZipfParams::new(zipf.n_experts, zipf.exponent)?;

    let total_experts = N_LAYERS * N_EXPERTS;
    let hot_blob = hot_quant.blob_bytes();
    let cold_blob = cold_quant.blob_bytes();
    let fixed = budget.fixed_vram_bytes();
    let kv_total = budget.kv_bytes_total();
    let ram_usable = budget.usable_ram_bytes();
    let mut notes = Vec::new();

    let expert_total_bytes = total_experts as u64 * cold_blob;
    if fixed >= budget.vram_bytes {
        notes.push(format!(
            "infeasible: fixed VRAM {} MiB exceeds total {} MiB",
            fixed / MIB,
            budget.vram_bytes / MIB
        ));
        return Ok(ExpertPlacementPlan {
            hot_quant,
            cold_quant,
            hot_experts_per_layer: vec![0; N_LAYERS],
            hot_experts_total: 0,
            hot_bytes: 0,
            cold_experts_total: total_experts,
            cold_bytes: expert_total_bytes,
            cold_ram_bytes: expert_total_bytes.min(ram_usable),
            cold_ssd_bytes: expert_total_bytes.saturating_sub(ram_usable),
            kv_bytes_total: kv_total,
            vram_fixed_bytes: fixed,
            vram_free_after: 0,
            ram_free_after: ram_usable.saturating_sub(expert_total_bytes),
            expected_hit_rate: 0.0,
            feasible: false,
            notes,
        });
    }

    let left = budget.vram_bytes - fixed;
    let want_total = ((left / hot_blob) as usize).min(total_experts);
    let base = want_total / N_LAYERS;
    let rem = want_total % N_LAYERS;
    let mut hot_experts_per_layer = Vec::with_capacity(N_LAYERS);
    for l in 0..N_LAYERS {
        let want = base + if l < rem { 1 } else { 0 };
        hot_experts_per_layer.push(want.min(N_EXPERTS));
    }
    let hot_experts_total: usize = hot_experts_per_layer.iter().sum();
    let hot_bytes = hot_experts_total as u64 * hot_blob;
    let vram_free_after = left - hot_bytes;
    let cold_experts_total = total_experts - hot_experts_total;
    let cold_bytes = cold_experts_total as u64 * cold_blob;
    let cold_ram_bytes = cold_bytes.min(ram_usable);
    let cold_ssd_bytes = cold_bytes - cold_ram_bytes;
    let ram_free_after = ram_usable - cold_ram_bytes;

    // Average expected per-layer hit rate under the Zipf model.
    let expected: f64 = hot_experts_per_layer
        .iter()
        .map(|&h| expected_hit_rate(h, N_EXPERTS, zipf.exponent))
        .sum::<f64>()
        / N_LAYERS as f64;

    let pct = 100.0 * hot_experts_total as f64 / total_experts as f64;
    notes.push(format!(
        "hot tier ({}): {}/{} routed experts ({:.1}%) resident in VRAM at {} B/expert, {:.2} per layer",
        hot_quant.name(),
        hot_experts_total,
        total_experts,
        pct,
        hot_blob,
        hot_experts_total as f64 / N_LAYERS as f64
    ));
    notes.push(format!(
        "cold tier ({}): {} experts, {:.2} GiB ({:.2} GiB pinned RAM, {:.2} GiB SSD spill)",
        cold_quant.name(),
        cold_experts_total,
        cold_bytes as f64 / GIB as f64,
        cold_ram_bytes as f64 / GIB as f64,
        cold_ssd_bytes as f64 / GIB as f64
    ));
    notes.push(format!(
        "KV for {} sessions at {} tokens (FP8): {:.2} GiB; Zipf(s={}) expected hit rate {:.4}",
        budget.sessions,
        budget.context_len,
        kv_total as f64 / GIB as f64,
        zipf.exponent,
        expected
    ));

    Ok(ExpertPlacementPlan {
        hot_quant,
        cold_quant,
        hot_experts_per_layer,
        hot_experts_total,
        hot_bytes,
        cold_experts_total,
        cold_bytes,
        cold_ram_bytes,
        cold_ssd_bytes,
        kv_bytes_total: kv_total,
        vram_fixed_bytes: fixed,
        vram_free_after,
        ram_free_after,
        expected_hit_rate: expected,
        feasible: hot_experts_total > 0,
        notes,
    })
}

/// Hybrid plan: hot experts stored as higher-quality IQ2_XXS in VRAM, cold
/// experts stored smaller as IQ1_S in pinned RAM for PCIe 5.0 streaming.
pub fn plan_hybrid_hot_iq2xxs_cold_iq1s(
    budget: &TierBudget,
) -> Result<ExpertPlacementPlan, String> {
    plan_expert_tier(
        budget,
        ExpertQuant::Iq2Xxs,
        ExpertQuant::Iq1S,
        ZipfParams::default_384(),
    )
}

/// Number of 64 MiB-class staging ring slots for a quant format.
pub fn ring_slots_for_quant(ring_bytes: u64, quant: ExpertQuant) -> usize {
    (ring_bytes / quant.blob_bytes()) as usize
}

// ---------------------------------------------------------------------------
// Hot expert set
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HotExpertSet {
    pub n_layers: usize,
    pub n_experts: usize,
    pub hot_counts: Vec<usize>,
    /// Hot expert ids per layer in ranking order (most frequent first).
    pub hot: Vec<Vec<usize>>,
    /// Remaining expert ids per layer.
    pub cold: Vec<Vec<usize>>,
    /// Dense membership table `[layer][expert]`.
    pub is_hot: Vec<Vec<bool>>,
}

impl HotExpertSet {
    /// Build the per-layer hot set from a plan. If `profile` is supplied its
    /// per-layer routing-frequency ranking decides which experts are hot;
    /// otherwise the Zipfian ranking (expert id order by descending weight) is used.
    pub fn from_plan(
        plan: &ExpertPlacementPlan,
        profile: Option<&ExpertProfile>,
        zipf: ZipfParams,
    ) -> Result<Self, String> {
        if zipf.n_experts != N_EXPERTS {
            return Err(format!(
                "ZipfParams n_experts {} != {}",
                zipf.n_experts, N_EXPERTS
            ));
        }
        ZipfParams::new(zipf.n_experts, zipf.exponent)?;
        let n_layers = plan.hot_experts_per_layer.len();
        let n_experts = N_EXPERTS;
        if n_layers != N_LAYERS {
            return Err(format!(
                "plan has {} layers, expected {}",
                n_layers, N_LAYERS
            ));
        }
        if let Some(p) = profile {
            if p.n_layers != n_layers || p.n_experts != n_experts {
                return Err(format!(
                    "profile dims {}x{} != {}x{}",
                    p.n_layers, p.n_experts, n_layers, n_experts
                ));
            }
        }
        let weights = zipf_weights(n_experts, zipf.exponent);
        let mut default_rank: Vec<usize> = (0..n_experts).collect();
        default_rank.sort_by(|&a, &b| {
            weights[b]
                .partial_cmp(&weights[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });

        let mut hot = Vec::with_capacity(n_layers);
        let mut cold = Vec::with_capacity(n_layers);
        let mut is_hot = Vec::with_capacity(n_layers);
        let mut hot_counts = Vec::with_capacity(n_layers);
        for layer in 0..n_layers {
            let count = plan.hot_experts_per_layer[layer].min(n_experts);
            let ranking = match profile {
                Some(p) => p.ranking(layer),
                None => default_rank.clone(),
            };
            let h: Vec<usize> = ranking[..count].to_vec();
            let mut table = vec![false; n_experts];
            for &e in &h {
                table[e] = true;
            }
            let c: Vec<usize> = (0..n_experts).filter(|&e| !table[e]).collect();
            hot_counts.push(count);
            hot.push(h);
            cold.push(c);
            is_hot.push(table);
        }
        Ok(Self {
            n_layers,
            n_experts,
            hot_counts,
            hot,
            cold,
            is_hot,
        })
    }

    #[inline]
    pub fn is_hot(&self, layer: usize, expert: usize) -> bool {
        self.is_hot
            .get(layer)
            .and_then(|row| row.get(expert))
            .copied()
            .unwrap_or(false)
    }

    pub fn hot_count(&self, layer: usize) -> usize {
        self.hot_counts.get(layer).copied().unwrap_or(0)
    }
}

// ---------------------------------------------------------------------------
// Expert profile + online hit counter (expert-profile.bin)
// ---------------------------------------------------------------------------

pub const PROFILE_MAGIC: [u8; 8] = *b"DSV41PRF";
pub const PROFILE_VERSION: u32 = 1;
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn fnv64(bytes: &[u8]) -> u64 {
    let mut h = FNV_OFFSET;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

/// Per-layer, per-expert routing hit counts plus `expert-profile.bin`
/// serialization.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertProfile {
    pub n_layers: usize,
    pub n_experts: usize,
    /// Row-major `[layer * n_experts + expert]`.
    pub counts: Vec<u64>,
}

impl ExpertProfile {
    pub fn new(n_layers: usize, n_experts: usize) -> Result<Self, String> {
        if n_layers == 0 || n_experts == 0 {
            return Err("profile dimensions must be > 0".into());
        }
        let len = n_layers
            .checked_mul(n_experts)
            .ok_or_else(|| "profile dimension overflow".to_string())?;
        Ok(Self {
            n_layers,
            n_experts,
            counts: vec![0; len],
        })
    }

    pub fn from_counts(
        n_layers: usize,
        n_experts: usize,
        counts: Vec<u64>,
    ) -> Result<Self, String> {
        let p = Self::new(n_layers, n_experts)?;
        if counts.len() != p.counts.len() {
            return Err(format!(
                "counts len {} != {} * {}",
                counts.len(),
                n_layers,
                n_experts
            ));
        }
        Ok(Self {
            n_layers,
            n_experts,
            counts,
        })
    }

    pub fn count(&self, layer: usize, expert: usize) -> u64 {
        self.counts
            .get(layer * self.n_experts + expert)
            .copied()
            .unwrap_or(0)
    }

    /// Expert ids for `layer` sorted by descending hit count, ties broken by
    /// ascending expert id.
    pub fn ranking(&self, layer: usize) -> Vec<usize> {
        let base = layer * self.n_experts;
        let mut ids: Vec<usize> = (0..self.n_experts).collect();
        ids.sort_by(|&a, &b| {
            let ca = self.counts.get(base + a).copied().unwrap_or(0);
            let cb = self.counts.get(base + b).copied().unwrap_or(0);
            cb.cmp(&ca).then(a.cmp(&b))
        });
        ids
    }

    pub fn top_k(&self, layer: usize, k: usize) -> Vec<usize> {
        let mut r = self.ranking(layer);
        r.truncate(k.min(self.n_experts));
        r
    }

    pub fn total_hits(&self) -> u64 {
        self.counts.iter().sum()
    }

    /// Binary layout:
    /// `magic[8] | version u32 | n_layers u32 | n_experts u32 |
    ///  counts[n_layers*n_experts] u64 LE | checksum u64 LE (FNV-1a of counts bytes)`.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(20 + self.counts.len() * 8 + 8);
        out.extend_from_slice(&PROFILE_MAGIC);
        out.extend_from_slice(&PROFILE_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.n_layers as u32).to_le_bytes());
        out.extend_from_slice(&(self.n_experts as u32).to_le_bytes());
        let counts_start = out.len();
        for &c in &self.counts {
            out.extend_from_slice(&c.to_le_bytes());
        }
        let checksum = fnv64(&out[counts_start..]);
        out.extend_from_slice(&checksum.to_le_bytes());
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 20 + 8 {
            return Err(format!("profile file too short: {} bytes", bytes.len()));
        }
        if bytes[0..8] != PROFILE_MAGIC {
            return Err("bad expert-profile.bin magic".into());
        }
        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if version != PROFILE_VERSION {
            return Err(format!(
                "unsupported expert-profile.bin version {version}"
            ));
        }
        let n_layers = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let n_experts = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
        if n_layers == 0 || n_experts == 0 {
            return Err("profile dimensions must be > 0".into());
        }
        let count_elems = n_layers
            .checked_mul(n_experts)
            .ok_or_else(|| "profile dimension overflow".to_string())?;
        let count_bytes = count_elems
            .checked_mul(8)
            .ok_or_else(|| "profile size overflow".to_string())?;
        let expected_len = 20usize
            .checked_add(count_bytes)
            .and_then(|v| v.checked_add(8))
            .ok_or_else(|| "profile size overflow".to_string())?;
        if bytes.len() != expected_len {
            return Err(format!(
                "profile length {} != expected {} ({}x{} counts)",
                bytes.len(),
                expected_len,
                n_layers,
                n_experts
            ));
        }
        let counts_slice = &bytes[20..20 + count_bytes];
        let stored_checksum = u64::from_le_bytes(
            bytes[20 + count_bytes..expected_len].try_into().unwrap(),
        );
        let computed = fnv64(counts_slice);
        if stored_checksum != computed {
            return Err(format!(
                "expert-profile.bin checksum mismatch: stored {stored_checksum:#x} computed {computed:#x}"
            ));
        }
        let mut counts = Vec::with_capacity(count_elems);
        for chunk in counts_slice.chunks_exact(8) {
            counts.push(u64::from_le_bytes(chunk.try_into().unwrap()));
        }
        Ok(Self {
            n_layers,
            n_experts,
            counts,
        })
    }

    pub fn save_bin(&self, path: &Path) -> Result<(), String> {
        std::fs::write(path, self.to_bytes())
            .map_err(|e| format!("write {}: {e}", path.display()))
    }

    pub fn load_bin(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        Self::from_bytes(&bytes)
    }
}

/// Online per-layer/per-expert hit counter that can be saved as
/// `expert-profile.bin` and reloaded for the next placement pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertHitCounter {
    pub profile: ExpertProfile,
    pub total_hits: u64,
}

impl ExpertHitCounter {
    pub fn new(n_layers: usize, n_experts: usize) -> Result<Self, String> {
        Ok(Self {
            profile: ExpertProfile::new(n_layers, n_experts)?,
            total_hits: 0,
        })
    }

    pub fn record(&mut self, layer: usize, expert: usize) -> Result<(), String> {
        if layer >= self.profile.n_layers {
            return Err(format!("layer {layer} out of range"));
        }
        if expert >= self.profile.n_experts {
            return Err(format!("expert {expert} out of range"));
        }
        let idx = layer * self.profile.n_experts + expert;
        self.profile.counts[idx] = self.profile.counts[idx]
            .checked_add(1)
            .ok_or_else(|| "hit count overflow".to_string())?;
        self.total_hits += 1;
        Ok(())
    }

    pub fn record_route(&mut self, layer: usize, experts: &[usize]) -> Result<usize, String> {
        for &e in experts {
            self.record(layer, e)?;
        }
        Ok(experts.len())
    }

    pub fn record_step(&mut self, requests: &[RouteRequest]) -> Result<usize, String> {
        let mut n = 0usize;
        for req in requests {
            n += self.record_route(req.layer, &req.experts)?;
        }
        Ok(n)
    }

    pub fn count(&self, layer: usize, expert: usize) -> u64 {
        self.profile.count(layer, expert)
    }

    pub fn layer_total(&self, layer: usize) -> u64 {
        if layer >= self.profile.n_layers {
            return 0;
        }
        let base = layer * self.profile.n_experts;
        self.profile.counts[base..base + self.profile.n_experts]
            .iter()
            .sum()
    }

    pub fn total_hits(&self) -> u64 {
        self.total_hits
    }

    pub fn to_profile(&self) -> ExpertProfile {
        self.profile.clone()
    }

    pub fn reset(&mut self) {
        for c in &mut self.profile.counts {
            *c = 0;
        }
        self.total_hits = 0;
    }

    pub fn save_bin(&self, path: &Path) -> Result<(), String> {
        self.profile.save_bin(path)
    }

    pub fn load_bin(path: &Path) -> Result<Self, String> {
        let profile = ExpertProfile::load_bin(path)?;
        let total_hits = profile.total_hits();
        Ok(Self {
            profile,
            total_hits,
        })
    }
}

// ---------------------------------------------------------------------------
// Multi-session batch miss coalescing
// ---------------------------------------------------------------------------

/// Routed experts for one session on one layer in a step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RouteRequest {
    pub session_id: usize,
    pub layer: usize,
    pub experts: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WaveRequest {
    pub session_id: usize,
    pub expert: usize,
    /// Index of this expert within the session's routed list (0..TOP_K).
    pub route_index: usize,
}

/// One staging wave: at most `ring_slots` distinct cold experts of one layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StagingWave {
    pub layer: usize,
    pub wave_index: usize,
    pub experts: Vec<usize>,
    pub requests: Vec<WaveRequest>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepStagingPlan {
    /// Total routed expert occurrences across all sessions and layers.
    pub total_requests: usize,
    /// Occurrences satisfied by VRAM-resident hot experts (no DMA).
    pub hot_hits: usize,
    /// Occurrences of RAM-tier (cold) experts before deduplication.
    pub cold_requests: usize,
    /// Unique `(layer, expert)` cold misses to DMA once.
    pub unique_misses: usize,
    /// `cold_requests - unique_misses`: DMAs saved by coalescing.
    pub dedup_saved: usize,
    pub waves: Vec<StagingWave>,
    /// Layers that have at least one cold miss, in first-seen order.
    pub layers_touched: Vec<usize>,
}

/// Deduplicate unique RAM-tier misses across all active sessions in a step and
/// plan per-layer staging waves of at most `ring_slots` distinct experts each.
///
/// Hot experts are counted as hits and never staged. Cold experts are grouped
/// per layer in first-seen order; each unique expert appears in exactly one
/// wave, and each wave carries every `(session, expert)` occurrence that needs it.
pub fn coalesce_step_misses(
    requests: &[RouteRequest],
    hot: &HotExpertSet,
    ring_slots: usize,
) -> Result<StepStagingPlan, String> {
    if ring_slots == 0 {
        return Err("ring_slots must be > 0".into());
    }
    if hot.n_layers == 0 || hot.n_experts == 0 {
        return Err("hot expert set is empty".into());
    }
    struct LayerAcc {
        layer: usize,
        experts: Vec<usize>,
        by_expert: HashMap<usize, Vec<WaveRequest>>,
    }
    let mut accs: Vec<LayerAcc> = Vec::new();
    let mut layer_pos: HashMap<usize, usize> = HashMap::new();
    let mut total_requests = 0usize;
    let mut hot_hits = 0usize;
    let mut cold_requests = 0usize;

    for req in requests {
        if req.layer >= hot.n_layers {
            return Err(format!(
                "layer {} out of range (0..{})",
                req.layer, hot.n_layers
            ));
        }
        for (route_index, &expert) in req.experts.iter().enumerate() {
            if expert >= hot.n_experts {
                return Err(format!(
                    "expert {} out of range (0..{})",
                    expert, hot.n_experts
                ));
            }
            total_requests += 1;
            if hot.is_hot(req.layer, expert) {
                hot_hits += 1;
                continue;
            }
            cold_requests += 1;
            let ai = match layer_pos.get(&req.layer).copied() {
                Some(ai) => ai,
                None => {
                    let ai = accs.len();
                    layer_pos.insert(req.layer, ai);
                    accs.push(LayerAcc {
                        layer: req.layer,
                        experts: Vec::new(),
                        by_expert: HashMap::new(),
                    });
                    ai
                }
            };
            let acc = &mut accs[ai];
            if !acc.by_expert.contains_key(&expert) {
                acc.experts.push(expert);
                acc.by_expert.insert(expert, Vec::new());
            }
            acc.by_expert
                .get_mut(&expert)
                .unwrap()
                .push(WaveRequest {
                    session_id: req.session_id,
                    expert,
                    route_index,
                });
        }
    }

    let unique_misses: usize = accs.iter().map(|a| a.experts.len()).sum();
    let dedup_saved = cold_requests - unique_misses;
    let mut waves = Vec::new();
    let mut layers_touched = Vec::with_capacity(accs.len());
    for acc in &accs {
        layers_touched.push(acc.layer);
        for (wi, chunk) in acc.experts.chunks(ring_slots).enumerate() {
            let mut reqs: Vec<WaveRequest> = Vec::new();
            for &e in chunk {
                if let Some(v) = acc.by_expert.get(&e) {
                    reqs.extend(v.iter().cloned());
                }
            }
            reqs.sort_by(|a, b| {
                a.session_id
                    .cmp(&b.session_id)
                    .then(a.route_index.cmp(&b.route_index))
            });
            waves.push(StagingWave {
                layer: acc.layer,
                wave_index: wi,
                experts: chunk.to_vec(),
                requests: reqs,
            });
        }
    }

    Ok(StepStagingPlan {
        total_requests,
        hot_hits,
        cold_requests,
        unique_misses,
        dedup_saved,
        waves,
        layers_touched,
    })
}

/// Combined tier manager: placement plan + hot set + hit counter + coalescer.
pub struct TierManager {
    pub plan: ExpertPlacementPlan,
    pub hot: HotExpertSet,
    /// Distinct cold experts that fit in the per-layer staging ring.
    pub ring_slots: usize,
    pub hits: ExpertHitCounter,
}

impl TierManager {
    pub fn new(
        plan: ExpertPlacementPlan,
        profile: Option<&ExpertProfile>,
        zipf: ZipfParams,
        ring_bytes: u64,
    ) -> Result<Self, String> {
        let hot = HotExpertSet::from_plan(&plan, profile, zipf)?;
        let ring_slots = ring_slots_for_quant(ring_bytes, plan.hot_quant).max(1);
        let hits = ExpertHitCounter::new(plan.hot_experts_per_layer.len(), N_EXPERTS)?;
        Ok(Self {
            plan,
            hot,
            ring_slots,
            hits,
        })
    }

    #[inline]
    pub fn is_hot(&self, layer: usize, expert: usize) -> bool {
        self.hot.is_hot(layer, expert)
    }

    pub fn observe_routes(&mut self, requests: &[RouteRequest]) -> Result<usize, String> {
        self.hits.record_step(requests)
    }

    pub fn plan_step_misses(
        &self,
        requests: &[RouteRequest],
    ) -> Result<StepStagingPlan, String> {
        coalesce_step_misses(requests, &self.hot, self.ring_slots)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    fn test_tmp_dir(tag: &str) -> PathBuf {
        let base = if Path::new("/home/jeffrey-watts/.hermes/cache/scratch").is_dir() {
            PathBuf::from("/home/jeffrey-watts/.hermes/cache/scratch")
        } else {
            std::env::temp_dir()
        };
        let n = TMP_SEQ.fetch_add(1, AtomicOrdering::Relaxed);
        let dir = base.join(format!(
            "dsv41-tier-test-{}-{}-{}",
            std::process::id(),
            tag,
            n
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn expert_blob_sizes_match_spec() {
        assert_eq!(ExpertQuant::Iq1S.blob_bytes(), 6_912_000);
        assert_eq!(ExpertQuant::Iq1M.blob_bytes(), 7_741_440);
        assert_eq!(ExpertQuant::Iq2Xxs.blob_bytes(), 9_123_840);
        assert_eq!(ExpertQuant::Iq2Xs.blob_bytes(), 10_229_760);
        assert_eq!(ExpertQuant::Iq2S.blob_bytes(), 11_335_680);
        assert_eq!(ExpertQuant::Q2K.blob_bytes(), 11_612_160);
        assert_eq!(ExpertQuant::Q3K.blob_bytes(), 15_206_400);
        assert_eq!(ExpertQuant::Iq1S.type_id(), 19);
        assert_eq!(ExpertQuant::Iq1M.type_id(), 29);
        assert_eq!(ExpertQuant::Iq2Xxs.type_id(), 16);
        // 64 MiB staging ring slots.
        assert_eq!(ring_slots_for_quant(64 * MIB, ExpertQuant::Iq1S), 9);
        assert_eq!(ring_slots_for_quant(64 * MIB, ExpertQuant::Iq1M), 8);
        assert_eq!(ring_slots_for_quant(64 * MIB, ExpertQuant::Iq2Xxs), 7);
    }

    #[test]
    fn zipf_model_hit_rates_are_monotone() {
        let w = zipf_weights(384, 1.0);
        assert_eq!(w.len(), 384);
        let sum: f64 = w.iter().sum();
        assert!((sum - 1.0).abs() < 1e-9);
        assert!(w[0] > w[1] && w[1] > w[2]);
        let h0 = expected_hit_rate(0, 384, 1.0);
        let h_half = expected_hit_rate(192, 384, 1.0);
        let h_all = expected_hit_rate(384, 384, 1.0);
        assert_eq!(h0, 0.0);
        assert!((h_all - 1.0).abs() < 1e-12);
        assert!(h_half > 0.5 && h_half < h_all);
        // Steeper Zipf => higher hit rate for the same hot count.
        assert!(expected_hit_rate(295, 384, 1.2) > expected_hit_rate(295, 384, 1.0));
        assert!(ZipfParams::new(384, 0.0).is_err());
        assert!(ZipfParams::new(384, f64::NAN).is_err());
    }

    #[test]
    fn zipfian_plan_iq1m_hot_count_in_range() {
        let budget = TierBudget::rtx_pro_6000_multi_session(16, 131_072);
        assert_eq!(budget.kv_bytes_total(), 16 * 132_925_960);
        let plan = plan_expert_tier(
            &budget,
            ExpertQuant::Iq1M,
            ExpertQuant::Iq1M,
            ZipfParams::default_384(),
        )
        .unwrap();
        assert!(plan.feasible);
        let min = *plan.hot_experts_per_layer.iter().min().unwrap();
        let max = *plan.hot_experts_per_layer.iter().max().unwrap();
        assert_eq!(plan.hot_experts_per_layer.len(), 40);
        assert!(max - min <= 1);
        assert!(
            min >= 290 && max <= 300,
            "IQ1_M hot/layer {min}..{max} outside 290..=300"
        );
        assert_eq!(
            plan.hot_experts_total,
            plan.hot_experts_per_layer.iter().sum::<usize>()
        );
        assert_eq!(plan.hot_bytes, plan.hot_experts_total as u64 * 7_741_440);
        assert_eq!(
            plan.vram_fixed_bytes + plan.hot_bytes + plan.vram_free_after,
            budget.vram_bytes
        );
        assert_eq!(plan.cold_experts_total + plan.hot_experts_total, 40 * 384);
        assert_eq!(plan.cold_bytes, plan.cold_experts_total as u64 * 7_741_440);
        assert_eq!(plan.cold_ram_bytes + plan.cold_ssd_bytes, plan.cold_bytes);
        assert_eq!(plan.cold_ssd_bytes, 0, "IQ1_M cold set should fit RAM");
        assert!(plan.expected_hit_rate > 0.9);
        println!("IQ1_M plan: {plan:#?}");
    }

    #[test]
    fn zipfian_plan_iq2xxs_hot_count_in_range() {
        let budget = TierBudget::rtx_pro_6000_multi_session(16, 131_072);
        let plan = plan_expert_tier(
            &budget,
            ExpertQuant::Iq2Xxs,
            ExpertQuant::Iq2Xxs,
            ZipfParams::default_384(),
        )
        .unwrap();
        assert!(plan.feasible);
        let min = *plan.hot_experts_per_layer.iter().min().unwrap();
        let max = *plan.hot_experts_per_layer.iter().max().unwrap();
        assert!(
            min >= 250 && max <= 260,
            "IQ2_XXS hot/layer {min}..{max} outside 250..=260"
        );
        assert_eq!(plan.hot_bytes, plan.hot_experts_total as u64 * 9_123_840);
        assert_eq!(plan.cold_ssd_bytes, 0);
        println!("IQ2_XXS plan: {plan:#?}");
    }

    #[test]
    fn hybrid_hot_iq2xxs_cold_iq1s_plan() {
        let budget = TierBudget::rtx_pro_6000_multi_session(16, 131_072);
        let plan = plan_hybrid_hot_iq2xxs_cold_iq1s(&budget).unwrap();
        assert_eq!(plan.hot_quant, ExpertQuant::Iq2Xxs);
        assert_eq!(plan.cold_quant, ExpertQuant::Iq1S);
        let min = *plan.hot_experts_per_layer.iter().min().unwrap();
        let max = *plan.hot_experts_per_layer.iter().max().unwrap();
        assert!(min >= 250 && max <= 260, "hybrid hot/layer {min}..{max}");
        assert_eq!(plan.hot_bytes, plan.hot_experts_total as u64 * 9_123_840);
        assert_eq!(plan.cold_bytes, plan.cold_experts_total as u64 * 6_912_000);
        // Cold IQ1_S set is larger than the uniform IQ1_M cold set (fewer hot
        // experts because IQ2_XXS is larger) but still fits pinned RAM, and the
        // hot set has higher precision.
        let uniform = plan_expert_tier(
            &budget,
            ExpertQuant::Iq1M,
            ExpertQuant::Iq1M,
            ZipfParams::default_384(),
        )
        .unwrap();
        assert!(plan.hot_experts_total < uniform.hot_experts_total);
        assert!(plan.cold_bytes > uniform.cold_bytes);
        assert_eq!(plan.cold_ssd_bytes, 0);
        assert_eq!(plan.cold_ram_bytes + plan.cold_ssd_bytes, plan.cold_bytes);
        assert!(plan.notes.iter().any(|n| n.contains("IQ2_XXS")));
        assert!(plan.notes.iter().any(|n| n.contains("IQ1_S")));
    }

    #[test]
    fn eight_session_256k_budget_plan() {
        let budget = TierBudget::rtx_pro_6000_multi_session(8, 262_144);
        assert_eq!(budget.kv_bytes_total(), 8 * 262_949_384);
        let plan = plan_expert_tier(
            &budget,
            ExpertQuant::Iq1M,
            ExpertQuant::Iq1M,
            ZipfParams::default_384(),
        )
        .unwrap();
        let min = *plan.hot_experts_per_layer.iter().min().unwrap();
        let max = *plan.hot_experts_per_layer.iter().max().unwrap();
        assert!(min >= 290 && max <= 300, "256K hot/layer {min}..{max}");
        // Tiny VRAM is infeasible rather than panicking.
        let tiny = TierBudget {
            vram_bytes: 8 * GIB,
            ..budget
        };
        let infeasible = plan_expert_tier(
            &tiny,
            ExpertQuant::Iq1M,
            ExpertQuant::Iq1M,
            ZipfParams::default_384(),
        )
        .unwrap();
        assert!(!infeasible.feasible);
        assert_eq!(infeasible.hot_experts_total, 0);
        assert_eq!(infeasible.cold_experts_total, 40 * 384);
    }

    #[test]
    fn hit_counter_profile_save_load_roundtrip_and_corruption_checks() {
        let dir = test_tmp_dir("profile");
        let path = dir.join("expert-profile.bin");
        let mut counter = ExpertHitCounter::new(40, 384).unwrap();
        counter.record(0, 5).unwrap();
        counter.record(0, 5).unwrap();
        counter.record(0, 7).unwrap();
        counter.record(39, 383).unwrap();
        assert_eq!(counter.count(0, 5), 2);
        assert_eq!(counter.count(0, 7), 1);
        assert_eq!(counter.layer_total(0), 3);
        assert_eq!(counter.total_hits(), 4);
        assert_eq!(counter.profile.top_k(0, 2), vec![5, 7]);

        counter.save_bin(&path).unwrap();
        let loaded = ExpertHitCounter::load_bin(&path).unwrap();
        assert_eq!(loaded, counter);
        assert_eq!(loaded.total_hits(), 4);
        assert_eq!(loaded.count(39, 383), 1);

        // Corrupt magic, truncation, checksum and length are all rejected.
        let bytes = counter.profile.to_bytes();
        assert_eq!(ExpertProfile::from_bytes(&bytes).unwrap(), counter.profile);
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert!(ExpertProfile::from_bytes(&bad_magic).is_err());
        assert!(ExpertProfile::from_bytes(&bytes[..bytes.len() - 1]).is_err());
        let mut bad_checksum = bytes.clone();
        let last = bad_checksum.len() - 1;
        bad_checksum[last] ^= 0xff;
        assert!(ExpertProfile::from_bytes(&bad_checksum).is_err());
        let mut bad_count = bytes.clone();
        bad_count[20] ^= 0x01;
        assert!(ExpertProfile::from_bytes(&bad_count).is_err());
        // Wrong dimensions in header produce a length mismatch error.
        let mut bad_dims = bytes.clone();
        bad_dims[12..16].copy_from_slice(&41u32.to_le_bytes());
        assert!(ExpertProfile::from_bytes(&bad_dims).is_err());

        // Out-of-range records error.
        assert!(counter.record(40, 0).is_err());
        assert!(counter.record(0, 384).is_err());
        counter.reset();
        assert_eq!(counter.total_hits(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn hot_expert_set_uses_profile_ranking() {
        let budget = TierBudget::rtx_pro_6000_multi_session(16, 131_072);
        let plan = plan_expert_tier(
            &budget,
            ExpertQuant::Iq1M,
            ExpertQuant::Iq1M,
            ZipfParams::default_384(),
        )
        .unwrap();
        let hot_count = plan.hot_experts_per_layer[0];
        let mut profile = ExpertProfile::new(40, 384).unwrap();
        // Make the last expert of layer 0 the hottest.
        profile.counts[383] = 10_000;
        for e in 0..10 {
            profile.counts[e] = (10 - e) as u64;
        }
        let set = HotExpertSet::from_plan(&plan, Some(&profile), ZipfParams::default_384())
            .unwrap();
        assert_eq!(set.hot[0][0], 383, "top profile expert must be hot");
        assert!(set.hot[0].contains(&0));
        assert_eq!(set.hot[0].len(), hot_count);
        assert_eq!(set.cold[0].len(), 384 - hot_count);
        assert_eq!(set.hot[0].len() + set.cold[0].len(), 384);
        assert!(set.is_hot(0, 383));
        let first_cold = set.cold[0][0];
        assert!(!set.is_hot(0, first_cold));
        assert_eq!(set.hot_counts[0], hot_count);
        // Without a profile, Zipf default ranks expert 0 first.
        let zipf_set =
            HotExpertSet::from_plan(&plan, None, ZipfParams::default_384()).unwrap();
        assert_eq!(zipf_set.hot[0][0], 0);
        // Dimension mismatch is rejected.
        let bad = ExpertProfile::new(39, 384).unwrap();
        assert!(
            HotExpertSet::from_plan(&plan, Some(&bad), ZipfParams::default_384()).is_err()
        );
    }

    fn sample_requests(hot: &HotExpertSet, sessions: usize) -> Vec<RouteRequest> {
        let mut reqs = Vec::new();
        for layer in [0usize, 2, 14, 39] {
            let cold_list = &hot.cold[layer];
            for s in 0..sessions {
                let mut experts = Vec::new();
                // 3 hot hits + 3 cold misses, with cold ids overlapping across sessions.
                for k in 0..3 {
                    experts.push(hot.hot[layer][(s * 7 + k) % hot.hot[layer].len()]);
                }
                for k in 0..3 {
                    let idx = (k * 5 + (s % 2)) % cold_list.len();
                    experts.push(cold_list[idx]);
                }
                reqs.push(RouteRequest {
                    session_id: s,
                    layer,
                    experts,
                });
            }
        }
        reqs
    }

    #[test]
    fn batch_miss_coalescer_dedups_and_plans_waves() {
        let budget = TierBudget::rtx_pro_6000_multi_session(16, 131_072);
        let plan = plan_expert_tier(
            &budget,
            ExpertQuant::Iq1M,
            ExpertQuant::Iq1M,
            ZipfParams::default_384(),
        )
        .unwrap();
        let hot = HotExpertSet::from_plan(&plan, None, ZipfParams::default_384()).unwrap();
        let ring_slots = ring_slots_for_quant(64 * MIB, ExpertQuant::Iq1M);
        assert_eq!(ring_slots, 8);
        let reqs = sample_requests(&hot, 16);
        let coalesced = coalesce_step_misses(&reqs, &hot, ring_slots).unwrap();

        let total_expected: usize = reqs.iter().map(|r| r.experts.len()).sum();
        assert_eq!(coalesced.total_requests, total_expected);
        assert_eq!(coalesced.total_requests, 16 * 6 * 4);
        assert_eq!(coalesced.hot_hits, 16 * 3 * 4);
        assert_eq!(coalesced.cold_requests, 16 * 3 * 4);
        assert_eq!(coalesced.layers_touched, vec![0, 2, 14, 39]);

        // Unique cold set size computed independently.
        let mut unique = std::collections::HashSet::new();
        for r in &reqs {
            for &e in &r.experts {
                if !hot.is_hot(r.layer, e) {
                    unique.insert((r.layer, e));
                }
            }
        }
        assert_eq!(coalesced.unique_misses, unique.len());
        assert_eq!(
            coalesced.dedup_saved,
            coalesced.cold_requests - coalesced.unique_misses
        );
        assert!(coalesced.dedup_saved > 0, "overlapping cold misses must dedup");

        // Every layer's waves cover each unique expert exactly once, each wave
        // <= ring_slots, and every cold request occurrence appears once.
        let mut seen_pairs = std::collections::HashSet::new();
        let mut seen_occurrences = 0usize;
        for wave in &coalesced.waves {
            assert!(wave.experts.len() <= ring_slots);
            assert!(!wave.experts.is_empty());
            for &e in &wave.experts {
                assert!(!hot.is_hot(wave.layer, e));
                assert!(seen_pairs.insert((wave.layer, e)));
            }
            for r in &wave.requests {
                assert!(wave.experts.contains(&r.expert));
                assert!(!hot.is_hot(wave.layer, r.expert));
                assert!(r.session_id < 16);
                assert!(r.route_index >= 3 && r.route_index < 6);
                seen_occurrences += 1;
            }
        }
        assert_eq!(seen_pairs.len(), coalesced.unique_misses);
        assert_eq!(seen_occurrences, coalesced.cold_requests);

        // Wave count per layer equals ceil(unique per layer / ring_slots).
        for &layer in &coalesced.layers_touched {
            let n_unique = coalesced
                .waves
                .iter()
                .filter(|w| w.layer == layer)
                .map(|w| w.experts.len())
                .sum::<usize>();
            let n_waves = coalesced.waves.iter().filter(|w| w.layer == layer).count();
            assert_eq!(n_waves, (n_unique + ring_slots - 1) / ring_slots);
        }

        // Single-expert ring forces one wave per unique expert.
        let tiny = coalesce_step_misses(&reqs[..1], &hot, 1).unwrap();
        for w in &tiny.waves {
            assert_eq!(w.experts.len(), 1);
        }

        // Invalid layer / expert / ring size rejected.
        let bad_layer = vec![RouteRequest {
            session_id: 0,
            layer: 40,
            experts: vec![0],
        }];
        assert!(coalesce_step_misses(&bad_layer, &hot, ring_slots).is_err());
        let bad_expert = vec![RouteRequest {
            session_id: 0,
            layer: 0,
            experts: vec![384],
        }];
        assert!(coalesce_step_misses(&bad_expert, &hot, ring_slots).is_err());
        assert!(coalesce_step_misses(&reqs, &hot, 0).is_err());
    }

    #[test]
    fn tier_manager_end_to_end_and_profile_reload() {
        let dir = test_tmp_dir("manager");
        let budget = TierBudget::rtx_pro_6000_multi_session(16, 131_072);
        let plan = plan_expert_tier(
            &budget,
            ExpertQuant::Iq1M,
            ExpertQuant::Iq1M,
            ZipfParams::default_384(),
        )
        .unwrap();
        let mut mgr =
            TierManager::new(plan, None, ZipfParams::default_384(), 64 * MIB).unwrap();
        assert_eq!(mgr.ring_slots, 8);
        assert!(mgr.is_hot(0, 0));

        let reqs = sample_requests(&mgr.hot, 16);
        let hits = mgr.observe_routes(&reqs).unwrap();
        assert_eq!(hits, 16 * 6 * 4);
        assert_eq!(mgr.hits.total_hits(), hits as u64);
        let staging = mgr.plan_step_misses(&reqs).unwrap();
        assert_eq!(staging.unique_misses, staging.cold_requests - staging.dedup_saved);

        // Save the online hit counter and rebuild a HotExpertSet from it.
        let path = dir.join("expert-profile.bin");
        mgr.hits.save_bin(&path).unwrap();
        let reloaded = ExpertHitCounter::load_bin(&path).unwrap();
        assert_eq!(reloaded.total_hits(), hits as u64);
        let hot2 = HotExpertSet::from_plan(
            &mgr.plan,
            Some(&reloaded.profile),
            ZipfParams::default_384(),
        )
        .unwrap();
        assert_eq!(hot2.hot_counts, mgr.hot.hot_counts);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
