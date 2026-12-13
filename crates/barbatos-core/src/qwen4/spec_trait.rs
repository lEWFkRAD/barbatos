//! Speculative decoding seam: `SpecMethod`, `SpecTapRequest`, and the `Qwen4Drafter` trait.
//!
//! Isolates target forward-pass tap capture and speculative draft/commit/rollback lifecycles
//! behind a narrow trait so DFlash2, Prompt-Lookup, and MTP (`feat/spec-selector-mtp`) share
//! one clean contract without editing `forward.rs` or `slot.rs` internals.

use std::fmt;
use std::str::FromStr;

use anyhow::{bail, Result};
use barbatos_cuda_sys::CudaStream;
use serde::{Deserialize, Serialize};

use crate::qwen4_dflash2::{
    Qwen4Dflash2Runtime, Qwen4Dflash2SlotState, Qwen4TapMode, QDF2_MAX_DRAFTS,
};
use crate::qwen4_weights::Qwen4Weights;

use super::slot::Qwen4SpecSlotState;

/// Active speculative decoding method attached to a `Qwen4Executor`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SpecMethod {
    #[default]
    None,
    Dflash2,
}

impl SpecMethod {
    pub fn as_str(self) -> &'static str {
        match self {
            SpecMethod::None => "none",
            SpecMethod::Dflash2 => "dflash2",
        }
    }

    /// Parse the canonical CLI/profile spelling (`dflash2` | `none`).
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "dflash2" => Some(SpecMethod::Dflash2),
            "none" => Some(SpecMethod::None),
            _ => None,
        }
    }

    #[inline]
    pub fn to_u8(self) -> u8 {
        match self {
            SpecMethod::None => 0,
            SpecMethod::Dflash2 => 1,
        }
    }

    #[inline]
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => SpecMethod::Dflash2,
            _ => SpecMethod::None,
        }
    }
}

impl fmt::Display for SpecMethod {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for SpecMethod {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "none" | "off" | "disabled" => Ok(SpecMethod::None),
            "dflash2" | "df2" => Ok(SpecMethod::Dflash2),
            other => bail!("unknown SpecMethod '{other}' (expected none|dflash2)"),
        }
    }
}

/// Target hidden-state tap contract requested by the active drafter during `forward_chunk_inner`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SpecTapRequest {
    #[default]
    None,
    Dflash2 {
        layer_ids: [usize; 5],
        mode: Qwen4TapMode,
        tap_first_pass: bool,
    },
}

impl SpecTapRequest {
    #[inline]
    pub fn is_active(&self) -> bool {
        !matches!(self, SpecTapRequest::None)
    }

    #[inline]
    fn should_tap_visit(
        layer: usize,
        pass: usize,
        eff_passes: usize,
        loop_start: usize,
        loop_end: usize,
        tap_first: bool,
    ) -> bool {
        let in_loop = eff_passes > 1 && layer >= loop_start && layer < loop_end;
        if !in_loop {
            true
        } else if tap_first {
            pass == 0
        } else {
            pass + 1 == eff_passes
        }
    }

    /// Returns the DFlash2 tap slot index (`0..5`) if `layer` should capture a `NextAttnHc` tap
    /// right before attention/GDN on this visit.
    #[inline]
    pub fn next_attn_tap_slot(
        &self,
        layer: usize,
        pass: usize,
        eff_passes: usize,
        loop_start: usize,
        loop_end: usize,
    ) -> Option<usize> {
        match *self {
            SpecTapRequest::Dflash2 {
                layer_ids,
                mode: Qwen4TapMode::NextAttnHc,
                tap_first_pass,
            } if Self::should_tap_visit(
                layer,
                pass,
                eff_passes,
                loop_start,
                loop_end,
                tap_first_pass,
            ) =>
            {
                layer_ids.iter().position(|&tid| tid + 1 == layer)
            }
            _ => None,
        }
    }

    /// Returns `(tap_idx, mode)` if `layer` should capture a post-layer hidden-state tap
    /// (`OutputHc` or `HcMean`) after FFN/MoE on this visit.
    #[inline]
    pub fn post_layer_tap(
        &self,
        layer: usize,
        pass: usize,
        eff_passes: usize,
        loop_start: usize,
        loop_end: usize,
    ) -> Option<(usize, Qwen4TapMode)> {
        match *self {
            SpecTapRequest::Dflash2 {
                layer_ids,
                mode,
                tap_first_pass,
            } if mode != Qwen4TapMode::NextAttnHc
                && Self::should_tap_visit(
                    layer,
                    pass,
                    eff_passes,
                    loop_start,
                    loop_end,
                    tap_first_pass,
                ) =>
            {
                layer_ids
                    .iter()
                    .position(|&tid| tid == layer)
                    .map(|ti| (ti, mode))
            }
            _ => None,
        }
    }
}

/// Optional GPU execution handles passed to `Qwen4Drafter` methods (`None` in pure-CPU mock tests).
pub struct Qwen4DraftBackend<'a> {
    pub weights: Option<&'a Qwen4Weights>,
    pub stream: Option<&'a CudaStream>,
}

impl<'a> Qwen4DraftBackend<'a> {
    pub fn gpu(weights: &'a Qwen4Weights, stream: &'a CudaStream) -> Self {
        Self {
            weights: Some(weights),
            stream: Some(stream),
        }
    }

    pub fn stream_only(stream: &'a CudaStream) -> Self {
        Self {
            weights: None,
            stream: Some(stream),
        }
    }

    pub fn cpu_mock() -> Self {
        Self {
            weights: None,
            stream: None,
        }
    }
}

/// Uniform speculative drafter interface implemented by `Qwen4Dflash2Runtime` and future MTP drafters.
pub trait Qwen4Drafter: Send {
    fn kind(&self) -> SpecMethod;
    fn uid(&self) -> u64;
    fn max_drafts(&self) -> usize;
    fn tap_request(&self) -> SpecTapRequest;

    fn can_draft(&self, slot_state: &Qwen4SpecSlotState, pos0: usize) -> bool;

    fn on_commit(
        &mut self,
        slot_state: &mut Qwen4SpecSlotState,
        start_idx: usize,
        count: usize,
        pos0: usize,
        backend: &Qwen4DraftBackend<'_>,
    ) -> Result<()>;

    fn on_commit_batch(
        &mut self,
        slot_states: &mut [&mut Qwen4SpecSlotState],
        start_idxs: &[usize],
        counts: &[usize],
        pos0s: &[usize],
        backend: &Qwen4DraftBackend<'_>,
    ) -> Result<()> {
        if slot_states.len() != start_idxs.len()
            || slot_states.len() != counts.len()
            || slot_states.len() != pos0s.len()
        {
            bail!(
                "Qwen4Drafter::on_commit_batch length mismatch: slots={} start_idxs={} counts={} pos0s={}",
                slot_states.len(),
                start_idxs.len(),
                counts.len(),
                pos0s.len()
            );
        }
        for (((st, &s0), &cnt), &p0) in slot_states
            .iter_mut()
            .zip(start_idxs.iter())
            .zip(counts.iter())
            .zip(pos0s.iter())
        {
            if cnt > 0 {
                self.on_commit(st, s0, cnt, p0, backend)?;
            }
        }
        Ok(())
    }

    fn on_rollback(&mut self, slot_state: &mut Qwen4SpecSlotState, keep_pos: usize);

    /// Draft up to `n_drafts` tokens for a single lane.
    ///
    /// Score contract: returns `(draft_token_ids, confidences)` where both vectors
    /// have length `n_drafts` (clamped to `max_drafts()`) and every confidence is a
    /// finite probability in `0.0..=1.0` (matching single-lane `df2_draft_conf` and
    /// batch `df2_batch_conf` threshold semantics).
    fn draft_single(
        &mut self,
        slot_state: &mut Qwen4SpecSlotState,
        anchor_token: u32,
        pos0: usize,
        n_drafts: usize,
        backend: &Qwen4DraftBackend<'_>,
    ) -> Result<(Vec<u32>, Vec<f32>)>;

    /// Batched variant of [`Self::draft_single`].
    ///
    /// Score contract: returns one `(draft_token_ids, confidences)` pair per lane in
    /// input order, each with length `n_drafts` and finite probabilities in `0.0..=1.0`.
    fn draft_batch(
        &mut self,
        slot_states: &mut [&mut Qwen4SpecSlotState],
        anchors: &[u32],
        pos0s: &[usize],
        n_drafts: usize,
        backend: &Qwen4DraftBackend<'_>,
    ) -> Result<Vec<(Vec<u32>, Vec<f32>)>> {
        if slot_states.len() != anchors.len() || slot_states.len() != pos0s.len() {
            bail!(
                "Qwen4Drafter::draft_batch length mismatch: slots={} anchors={} pos0s={}",
                slot_states.len(),
                anchors.len(),
                pos0s.len()
            );
        }
        let mut out = Vec::with_capacity(slot_states.len());
        for ((st, &anchor), &pos0) in slot_states
            .iter_mut()
            .zip(anchors.iter())
            .zip(pos0s.iter())
        {
            out.push(self.draft_single(st, anchor, pos0, n_drafts, backend)?);
        }
        Ok(out)
    }
}

impl Qwen4Drafter for Qwen4Dflash2Runtime {
    fn kind(&self) -> SpecMethod {
        SpecMethod::Dflash2
    }

    fn uid(&self) -> u64 {
        self.dflash2_uid
    }

    fn max_drafts(&self) -> usize {
        QDF2_MAX_DRAFTS
    }

    fn tap_request(&self) -> SpecTapRequest {
        SpecTapRequest::Dflash2 {
            layer_ids: self.weights.target_layers,
            mode: self.tap_mode,
            tap_first_pass: self.tap_first_pass,
        }
    }

    fn can_draft(&self, slot_state: &Qwen4SpecSlotState, pos0: usize) -> bool {
        slot_state
            .dflash2
            .as_ref()
            .map(|s| s.can_draft(pos0))
            .unwrap_or(false)
    }

    fn on_commit(
        &mut self,
        slot_state: &mut Qwen4SpecSlotState,
        start_idx: usize,
        count: usize,
        pos0: usize,
        backend: &Qwen4DraftBackend<'_>,
    ) -> Result<()> {
        let stream = backend
            .stream
            .ok_or_else(|| anyhow::anyhow!("Qwen4Dflash2Runtime::on_commit requires CudaStream"))?;
        let n_layers = self.weights.layers.len();
        let df2_slot = match slot_state.dflash2.as_mut() {
            Some(s) => s,
            None => {
                slot_state.dflash2 = Some(Qwen4Dflash2SlotState::alloc(n_layers, stream)?);
                slot_state.dflash2.as_mut().unwrap()
            }
        };
        self.commit_taps(df2_slot, start_idx, count, pos0, stream)
    }

    fn on_commit_batch(
        &mut self,
        slot_states: &mut [&mut Qwen4SpecSlotState],
        start_idxs: &[usize],
        counts: &[usize],
        pos0s: &[usize],
        backend: &Qwen4DraftBackend<'_>,
    ) -> Result<()> {
        let stream = backend.stream.ok_or_else(|| {
            anyhow::anyhow!("Qwen4Dflash2Runtime::on_commit_batch requires CudaStream")
        })?;
        let n_layers = self.weights.layers.len();
        let mut df2_slots: Vec<&mut Qwen4Dflash2SlotState> = Vec::with_capacity(slot_states.len());
        for st in slot_states.iter_mut() {
            if st.dflash2.is_none() {
                st.dflash2 = Some(Qwen4Dflash2SlotState::alloc(n_layers, stream)?);
            }
            df2_slots.push(st.dflash2.as_mut().unwrap());
        }
        self.commit_taps_batch(&mut df2_slots, start_idxs, counts, pos0s, stream)
    }

    fn on_rollback(&mut self, slot_state: &mut Qwen4SpecSlotState, keep_pos: usize) {
        if let Some(ref mut df2_slot) = slot_state.dflash2 {
            df2_slot.truncate_hi(keep_pos);
        }
    }

    fn draft_single(
        &mut self,
        slot_state: &mut Qwen4SpecSlotState,
        anchor_token: u32,
        pos0: usize,
        n_drafts: usize,
        backend: &Qwen4DraftBackend<'_>,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let weights = backend.weights.ok_or_else(|| {
            anyhow::anyhow!("Qwen4Dflash2Runtime::draft_single requires Qwen4Weights")
        })?;
        let stream = backend.stream.ok_or_else(|| {
            anyhow::anyhow!("Qwen4Dflash2Runtime::draft_single requires CudaStream")
        })?;
        let df2_slot = slot_state.dflash2.as_mut().ok_or_else(|| {
            anyhow::anyhow!("Qwen4Dflash2Runtime::draft_single called with uninitialized slot state")
        })?;
        self.draft_block(df2_slot, anchor_token, pos0, n_drafts, weights, stream)
    }

    fn draft_batch(
        &mut self,
        slot_states: &mut [&mut Qwen4SpecSlotState],
        anchors: &[u32],
        pos0s: &[usize],
        n_drafts: usize,
        backend: &Qwen4DraftBackend<'_>,
    ) -> Result<Vec<(Vec<u32>, Vec<f32>)>> {
        let weights = backend.weights.ok_or_else(|| {
            anyhow::anyhow!("Qwen4Dflash2Runtime::draft_batch requires Qwen4Weights")
        })?;
        let stream = backend.stream.ok_or_else(|| {
            anyhow::anyhow!("Qwen4Dflash2Runtime::draft_batch requires CudaStream")
        })?;
        let mut df2_slots: Vec<&mut Qwen4Dflash2SlotState> = Vec::with_capacity(slot_states.len());
        for s in slot_states.iter_mut() {
            let ds = s.dflash2.as_mut().ok_or_else(|| {
                anyhow::anyhow!("Qwen4Dflash2Runtime::draft_batch called with uninitialized slot state")
            })?;
            df2_slots.push(ds);
        }
        self.draft_block_many(&mut df2_slots, anchors, pos0s, n_drafts, weights, stream)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockDrafter {
        method: SpecMethod,
        max_k: usize,
        synced_pos: Option<usize>,
        commit_log: Vec<(usize, usize, usize)>,
        rollback_log: Vec<usize>,
    }

    impl MockDrafter {
        fn new(method: SpecMethod, max_k: usize) -> Self {
            Self {
                method,
                max_k,
                synced_pos: None,
                commit_log: Vec::new(),
                rollback_log: Vec::new(),
            }
        }
    }

    impl Qwen4Drafter for MockDrafter {
        fn kind(&self) -> SpecMethod {
            self.method
        }

        fn uid(&self) -> u64 {
            42
        }

        fn max_drafts(&self) -> usize {
            self.max_k
        }

        fn tap_request(&self) -> SpecTapRequest {
            match self.method {
                SpecMethod::None => SpecTapRequest::None,
                SpecMethod::Dflash2 => SpecTapRequest::Dflash2 {
                    layer_ids: [1, 10, 19, 28, 37],
                    mode: Qwen4TapMode::OutputHc,
                    tap_first_pass: false,
                },
            }
        }

        fn can_draft(&self, _slot_state: &Qwen4SpecSlotState, pos0: usize) -> bool {
            self.synced_pos == Some(pos0)
        }

        fn on_commit(
            &mut self,
            _slot_state: &mut Qwen4SpecSlotState,
            start_idx: usize,
            count: usize,
            pos0: usize,
            _backend: &Qwen4DraftBackend<'_>,
        ) -> Result<()> {
            self.commit_log.push((start_idx, count, pos0));
            self.synced_pos = Some(pos0 + count);
            Ok(())
        }

        fn on_rollback(&mut self, _slot_state: &mut Qwen4SpecSlotState, keep_pos: usize) {
            self.rollback_log.push(keep_pos);
            self.synced_pos = Some(keep_pos);
        }

        fn draft_single(
            &mut self,
            slot_state: &mut Qwen4SpecSlotState,
            anchor_token: u32,
            pos0: usize,
            n_drafts: usize,
            _backend: &Qwen4DraftBackend<'_>,
        ) -> Result<(Vec<u32>, Vec<f32>)> {
            if !self.can_draft(slot_state, pos0) {
                bail!("mock drafter not synced to pos0={pos0}");
            }
            let k = n_drafts.min(self.max_k);
            let ids = (1..=k as u32).map(|d| anchor_token + d).collect();
            let confs = vec![0.95f32; k];
            Ok((ids, confs))
        }
    }

    #[test]
    fn spec_method_display_fromstr_and_serde_roundtrip() {
        for (m, s) in [
            (SpecMethod::None, "none"),
            (SpecMethod::Dflash2, "dflash2"),
        ] {
            assert_eq!(m.to_string(), s);
            assert_eq!(SpecMethod::from_str(s).unwrap(), m);
            let json = serde_json::to_string(&m).unwrap();
            assert_eq!(json, format!("\"{s}\""));
            let back: SpecMethod = serde_json::from_str(&json).unwrap();
            assert_eq!(back, m);
        }
        assert_eq!(SpecMethod::from_str("OFF").unwrap(), SpecMethod::None);
        assert_eq!(SpecMethod::from_str("DF2").unwrap(), SpecMethod::Dflash2);
        assert!(SpecMethod::from_str("bogus").is_err());
        assert!(SpecMethod::from_str("mtp").is_err());
        for m in [SpecMethod::Dflash2, SpecMethod::None] {
            assert_eq!(SpecMethod::from_name(m.as_str()), Some(m));
            assert_eq!(SpecMethod::from_u8(m.to_u8()), m);
        }
        assert_eq!(SpecMethod::from_name("DFLASH2"), Some(SpecMethod::Dflash2));
        assert_eq!(SpecMethod::from_name("bogus"), None);
        assert_eq!(SpecMethod::default(), SpecMethod::None);
    }

    #[test]
    fn spec_tap_request_matches_loop_pass_and_modes() {
        let req_next = SpecTapRequest::Dflash2 {
            layer_ids: [1, 10, 19, 28, 37],
            mode: Qwen4TapMode::NextAttnHc,
            tap_first_pass: false,
        };
        assert!(req_next.is_active());
        // Layer 2 captures tap for target_layer 1 (outside loop [16, 24))
        assert_eq!(req_next.next_attn_tap_slot(2, 0, 2, 16, 24), Some(0));
        // Layer 20 is inside loop [16, 24): tap_first_pass=false -> skip pass 0, fire on pass 1
        assert_eq!(req_next.next_attn_tap_slot(20, 0, 2, 16, 24), None);
        assert_eq!(req_next.next_attn_tap_slot(20, 1, 2, 16, 24), Some(2));
        // Post-layer taps never fire in NextAttnHc mode
        assert_eq!(req_next.post_layer_tap(19, 1, 2, 16, 24), None);

        let req_out = SpecTapRequest::Dflash2 {
            layer_ids: [1, 10, 19, 28, 37],
            mode: Qwen4TapMode::OutputHc,
            tap_first_pass: true,
        };
        assert_eq!(
            req_out.post_layer_tap(19, 0, 2, 16, 24),
            Some((2, Qwen4TapMode::OutputHc))
        );
        assert_eq!(req_out.post_layer_tap(19, 1, 2, 16, 24), None);
    }

    #[test]
    fn mock_drafter_contract_commit_draft_batch_and_rollback() {
        let mut drafter = MockDrafter::new(SpecMethod::Dflash2, 3);
        assert_eq!(drafter.kind(), SpecMethod::Dflash2);
        assert_eq!(drafter.max_drafts(), 3);

        let backend = Qwen4DraftBackend::cpu_mock();
        let mut s0 = Qwen4SpecSlotState::new();
        let mut s1 = Qwen4SpecSlotState::new();
        assert!(!drafter.can_draft(&s0, 16));

        // Commit prefill positions -> drafter becomes ready
        drafter.on_commit(&mut s0, 0, 16, 0, &backend).unwrap();
        assert!(drafter.can_draft(&s0, 16));

        // Single-lane draft (capped to max_drafts=3)
        let (ids, confs) = drafter
            .draft_single(&mut s0, 100, 16, 7, &backend)
            .unwrap();
        assert_eq!(ids, vec![101, 102, 103]);
        assert_eq!(confs.len(), 3);

        // Multi-lane default batch draft
        let mut batch_slots = [&mut s0, &mut s1];
        let batch_out = drafter
            .draft_batch(&mut batch_slots, &[100, 200], &[16, 16], 2, &backend)
            .unwrap();
        assert_eq!(batch_out[0].0, vec![101, 102]);
        assert_eq!(batch_out[1].0, vec![201, 202]);

        // Rollback truncates state cleanly and updates readiness
        drafter.on_rollback(&mut s0, 18);
        assert!(drafter.can_draft(&s0, 18));
        assert!(!drafter.can_draft(&s0, 16));
        assert_eq!(drafter.commit_log, vec![(0, 16, 0)]);
        assert_eq!(drafter.rollback_log, vec![18]);
    }
}
