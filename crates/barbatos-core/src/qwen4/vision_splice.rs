//! Qwen4 vision embedding splice (Phase 4 of the Barbatos native-vision
//! program; see `docs/vision-design.md`).
//!
//! The splice is the one place where vision-tower output rows enter the
//! language model's prefill: after token embedding produces `x_emb`
//! (`[rows, n_embd]` F32) and **before** hyper-connection expansion, the
//! rows at `<|image_pad|>` positions are overwritten with vision-tower
//! output rows, in order. Everything downstream (HC expansion, per-layer
//! PLE injection, attention, KV writes) then treats those rows exactly
//! like text rows: a spliced row occupies an ordinary sequence position
//! and an ordinary KV row.
//!
//! Contract (hard errors, never silent partial behavior):
//! - Vision embeddings supplied: their row count must equal the number
//!   of `image_token_id` positions in the token stream **exactly**, and
//!   their width must equal the LM embedding width. Any mismatch aborts
//!   the forward before any embedding work happens.
//! - No vision embeddings supplied: a token stream containing
//!   `image_token_id` positions is a hard error (a "stray" image_pad).
//!   Silently embedding `<|image_pad|>` as a text token would feed the
//!   model a meaningless learned row and produce confident garbage;
//!   erroring is the honest behavior. (This applies on the fresh-embed
//!   path in `run_embed_and_ple`; CUDA-graph capture/replay paths stage
//!   embeddings ahead of time and never re-run the splice.)
//! - Vision embeddings supplied but the pack declares no
//!   `image_token_id`: hard error — there is nowhere to splice.
//! - No image tokens and no vision embeddings: the splice is a no-op
//!   and the text-only path is byte-for-byte unchanged.
//!
//! Position scheme: **flat** — a spliced row at sequence index `i` of a
//! chunk starting at `pos_start` gets position `pos_start + i`, exactly
//! like a text row. Upstream Qwen3-VL uses 3-D M-RoPE positions for
//! vision tokens in the LM; whether this pack's multimodal training did
//! the same cannot be read off the weights (design doc §5), so the
//! Phase 5 parity gate arbitrates. To make that switch cheap, the
//! position assigned to an image row is computed in exactly one place:
//! [`vision_row_position`]. The forward kernels derive positions as
//! `pos_start + row_index` for every row, so this function is the
//! canonical statement of the scheme the kernels implement for image
//! rows today.

use anyhow::{bail, Result};
use barbatos_cuda_sys::{check, ffi, CudaStream, DeviceBuf};

/// Host-side bundle of vision-tower output rows destined for the
/// splice: `row_count * hidden` F32 values in row-major order, one row
/// per `<|image_pad|>` position, in token-stream order.
#[derive(Debug, Clone)]
pub struct Qwen4VisionEmbeddings {
    data: Vec<f32>,
    hidden: usize,
}

impl Qwen4VisionEmbeddings {
    /// Wrap raw tower output. `data.len()` must be a non-zero multiple
    /// of `hidden` (the LM embedding width the tower projects to).
    pub fn new(data: Vec<f32>, hidden: usize) -> Result<Self> {
        if hidden == 0 {
            bail!("Qwen4VisionEmbeddings: hidden width must be > 0");
        }
        if data.is_empty() || !data.len().is_multiple_of(hidden) {
            bail!(
                "Qwen4VisionEmbeddings: data len {} is not a non-zero multiple of hidden {hidden}",
                data.len()
            );
        }
        Ok(Self { data, hidden })
    }

    pub fn row_count(&self) -> usize {
        self.data.len() / self.hidden
    }

    pub fn hidden(&self) -> usize {
        self.hidden
    }

    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }

    /// One row of tower output (`hidden` values), by splice order.
    pub fn row(&self, idx: usize) -> &[f32] {
        &self.data[idx * self.hidden..(idx + 1) * self.hidden]
    }
}

/// Sequence indices of the `image_token_id` positions in `tokens`, in
/// order. These are the rows the splice overwrites, and the order the
/// vision embeddings are consumed in.
pub fn image_pad_positions(tokens: &[u32], image_token_id: u32) -> Vec<usize> {
    tokens
        .iter()
        .enumerate()
        .filter(|(_, &t)| t == image_token_id)
        .map(|(i, _)| i)
        .collect()
}

/// THE position assignment for a spliced image row (see module docs):
/// flat — `pos_start + row_index`, identical to a text row. The Phase 5
/// parity gate may replace this scheme; this function is the single
/// place that states it.
pub fn vision_row_position(pos_start: i32, row_index: usize) -> i32 {
    pos_start + row_index as i32
}

/// Positions assigned to every image row in `tokens` under the current
/// scheme, in splice order.
pub fn image_row_positions(tokens: &[u32], image_token_id: u32, pos_start: i32) -> Vec<i32> {
    image_pad_positions(tokens, image_token_id)
        .into_iter()
        .map(|i| vision_row_position(pos_start, i))
        .collect()
}

/// Validate a prospective splice without touching any buffer. Returns
/// the number of rows that would be spliced. See the module docs for
/// the hard-error contract.
pub fn validate_vision_splice(
    tokens: &[u32],
    image_token_id: Option<u32>,
    hidden: usize,
    vision: Option<&Qwen4VisionEmbeddings>,
) -> Result<usize> {
    let Some(vision) = vision else {
        // No embeddings: only an error if the stream carries image
        // tokens with nowhere to get their rows from.
        if let Some(id) = image_token_id {
            let n = tokens.iter().filter(|&&t| t == id).count();
            if n > 0 {
                bail!(
                    "vision splice: token stream contains {n} image_pad (id {id}) positions \
                     but no vision embeddings were supplied"
                );
            }
        }
        return Ok(0);
    };
    let Some(id) = image_token_id else {
        bail!(
            "vision splice: {} vision rows supplied but the pack declares no image_token_id",
            vision.row_count()
        );
    };
    if vision.hidden() != hidden {
        bail!(
            "vision splice: vision row width {} != LM embedding width {hidden}",
            vision.hidden()
        );
    }
    let positions = image_pad_positions(tokens, id);
    if positions.len() != vision.row_count() {
        bail!(
            "vision splice: {} vision rows supplied for {} image_pad positions \
             (counts must match exactly)",
            vision.row_count(),
            positions.len()
        );
    }
    Ok(positions.len())
}

/// Host-buffer splice: overwrite the rows of `x_emb` (`tokens.len() *
/// hidden` F32, row-major) at image_pad positions with the vision
/// rows, in order. Validates first; on error `x_emb` is untouched.
pub fn splice_vision_rows_host(
    tokens: &[u32],
    image_token_id: Option<u32>,
    x_emb: &mut [f32],
    hidden: usize,
    vision: Option<&Qwen4VisionEmbeddings>,
) -> Result<usize> {
    let n = validate_vision_splice(tokens, image_token_id, hidden, vision)?;
    if n == 0 {
        return Ok(0);
    }
    if x_emb.len() != tokens.len() * hidden {
        bail!(
            "vision splice: x_emb len {} != rows {} * hidden {hidden}",
            x_emb.len(),
            tokens.len()
        );
    }
    let vision = vision.expect("validated: vision present when n > 0");
    let id = image_token_id.expect("validated: image_token_id present when n > 0");
    for (pos_start, k_start, run_len) in image_pad_spans(tokens, id) {
        let src_start = k_start * hidden;
        let dst_start = pos_start * hidden;
        let elems = run_len * hidden;
        x_emb[dst_start..dst_start + elems]
            .copy_from_slice(&vision.as_slice()[src_start..src_start + elems]);
    }
    Ok(n)
}

/// Group contiguous `<|image_pad|>` runs into `(token_pos_start, vision_row_start, run_len)`.
/// Each image in a Qwen4 prompt forms a single contiguous pad span, so splicing per-span
/// turns up to 4,096 per-row H2D driver calls into 1 contiguous copy per image.
pub fn image_pad_spans(tokens: &[u32], image_token_id: u32) -> Vec<(usize, usize, usize)> {
    let mut spans = Vec::new();
    let mut k = 0usize;
    let mut i = 0usize;
    while i < tokens.len() {
        if tokens[i] == image_token_id {
            let start = i;
            let k_start = k;
            while i < tokens.len() && tokens[i] == image_token_id {
                i += 1;
                k += 1;
            }
            spans.push((start, k_start, i - start));
        } else {
            i += 1;
        }
    }
    spans
}

/// Device-buffer splice: same contract as [`splice_vision_rows_host`],
/// for an `x_emb` that already lives on the GPU (the device
/// token-embedding path). Each contiguous image span is copied in one
/// `barbatos_cuda_memcpy_h2d_async` call on `stream`, in order, so the copies
/// are ordered before any later kernel on the same stream.
pub fn splice_vision_rows_device(
    tokens: &[u32],
    image_token_id: Option<u32>,
    x_emb: &mut DeviceBuf,
    hidden: usize,
    vision: Option<&Qwen4VisionEmbeddings>,
    stream: &CudaStream,
) -> Result<usize> {
    let n = validate_vision_splice(tokens, image_token_id, hidden, vision)?;
    if n == 0 {
        return Ok(0);
    }
    let need = tokens.len() * hidden * 4;
    if x_emb.bytes() < need {
        bail!(
            "vision splice: x_emb buffer {} bytes < required {need}",
            x_emb.bytes()
        );
    }
    let vision = vision.expect("validated: vision present when n > 0");
    let id = image_token_id.expect("validated: image_token_id present when n > 0");
    let base = x_emb.as_mut_ptr() as *mut f32;
    let row_bytes = hidden * 4;
    for (pos_start, k_start, run_len) in image_pad_spans(tokens, id) {
        check(unsafe {
            ffi::barbatos_cuda_memcpy_h2d_async(
                base.add(pos_start * hidden) as *mut std::ffi::c_void,
                vision.row(k_start).as_ptr() as *const std::ffi::c_void,
                run_len * row_bytes,
                stream.raw(),
            )
        })?;
    }
    Ok(n)
}

/// Stateful cursor that hands a `Qwen4VisionEmbeddings` bundle out in
/// per-chunk sub-bundles, in token-stream order (Phase 6). Each
/// `take_for` call counts the `image_pad` positions in one forward
/// chunk and returns exactly that many rows from the front of the
/// remaining bundle (an owned copy, mirroring the chunk splitting in
/// `forward_tokens_logits_with_vision`). `finish` proves every row was
/// consumed, so a stream/embeddings mismatch can never pass silently.
pub struct VisionChunkCursor<'a> {
    emb: &'a Qwen4VisionEmbeddings,
    image_token_id: Option<u32>,
    off: usize,
}

impl<'a> VisionChunkCursor<'a> {
    pub fn new(emb: &'a Qwen4VisionEmbeddings, image_token_id: Option<u32>) -> Self {
        Self {
            emb,
            image_token_id,
            off: 0,
        }
    }

    /// Rows consumed so far.
    pub fn consumed(&self) -> usize {
        self.off
    }

    /// The sub-bundle for `tokens` (one forward chunk), or `None` when
    /// the chunk carries no `image_pad` positions.
    pub fn take_for(&mut self, tokens: &[u32]) -> Result<Option<Qwen4VisionEmbeddings>> {
        let Some(id) = self.image_token_id else {
            if self.emb.row_count() > 0 {
                bail!(
                    "vision cursor: {} rows supplied but the pack declares no image_token_id",
                    self.emb.row_count()
                );
            }
            return Ok(None);
        };
        let n = tokens.iter().filter(|&&t| t == id).count();
        if n == 0 {
            return Ok(None);
        }
        let end = self.off + n;
        if end > self.emb.row_count() {
            bail!(
                "vision cursor: chunk needs {n} rows at offset {} but only {} remain",
                self.off,
                self.emb.row_count() - self.off
            );
        }
        let h = self.emb.hidden();
        let sub =
            Qwen4VisionEmbeddings::new(self.emb.as_slice()[self.off * h..end * h].to_vec(), h)?;
        self.off = end;
        Ok(Some(sub))
    }

    /// Prove the whole bundle was consumed by the token stream.
    pub fn finish(self) -> Result<()> {
        if self.off != self.emb.row_count() {
            bail!(
                "vision cursor: {} of {} rows consumed (token stream / embeddings mismatch)",
                self.off,
                self.emb.row_count()
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const IMG: u32 = 248056;
    const HIDDEN: usize = 4;

    fn text_emb(tokens: &[u32]) -> Vec<f32> {
        // Deterministic stand-in for token embedding rows: row i is
        // filled with (token_id + 1) * 100 + column, so any row's
        // provenance is recognizable at a glance.
        let mut v = Vec::with_capacity(tokens.len() * HIDDEN);
        for &t in tokens {
            for c in 0..HIDDEN {
                v.push((t + 1) as f32 * 100.0 + c as f32);
            }
        }
        v
    }

    fn vision_rows(rows: &[f32]) -> Qwen4VisionEmbeddings {
        // Constant vision rows: row k filled with -(k+1), distinct from
        // every text row above.
        let mut data = Vec::new();
        for (k, _) in rows.iter().enumerate() {
            data.extend(std::iter::repeat_n(-((k + 1) as f32), HIDDEN));
        }
        Qwen4VisionEmbeddings::new(data, HIDDEN).unwrap()
    }

    #[test]
    fn splice_overwrites_image_rows_only_and_positions_are_flat() {
        let tokens = [10u32, IMG, 20, IMG, 30];
        let vision = vision_rows(&[0.0, 0.0]);
        let mut x = text_emb(&tokens);
        let orig = x.clone();
        let n = splice_vision_rows_host(&tokens, Some(IMG), &mut x, HIDDEN, Some(&vision))
            .expect("splice");
        assert_eq!(n, 2);
        // Image rows equal the vision rows, in order.
        assert_eq!(&x[HIDDEN..2 * HIDDEN], &[-1.0f32; HIDDEN]);
        assert_eq!(&x[3 * HIDDEN..4 * HIDDEN], &[-2.0f32; HIDDEN]);
        // Text rows are byte-identical to their token embeddings.
        for row in [0usize, 2, 4] {
            assert_eq!(
                &x[row * HIDDEN..(row + 1) * HIDDEN],
                &orig[row * HIDDEN..(row + 1) * HIDDEN],
                "text row {row} changed"
            );
        }
        // Flat positions: image rows sit at pos_start + their sequence
        // index, like any text row.
        assert_eq!(image_row_positions(&tokens, IMG, 100), vec![101, 103]);
        assert_eq!(vision_row_position(100, 3), 103);
    }

    #[test]
    fn splice_count_mismatch_is_a_hard_error_both_ways() {
        let tokens = [10u32, IMG, 20];
        let mut x = text_emb(&tokens);
        // Too many vision rows.
        let too_many = vision_rows(&[0.0, 0.0]);
        assert!(
            splice_vision_rows_host(&tokens, Some(IMG), &mut x, HIDDEN, Some(&too_many)).is_err()
        );
        // Too few vision rows.
        let two_pads = [10u32, IMG, IMG];
        let mut x2 = text_emb(&two_pads);
        let too_few = vision_rows(&[0.0]);
        assert!(
            splice_vision_rows_host(&two_pads, Some(IMG), &mut x2, HIDDEN, Some(&too_few)).is_err()
        );
        // Width mismatch.
        let wide = Qwen4VisionEmbeddings::new(vec![0.0; 2 * (HIDDEN + 1)], HIDDEN + 1).unwrap();
        assert!(splice_vision_rows_host(&tokens, Some(IMG), &mut x, HIDDEN, Some(&wide)).is_err());
        // Vision rows but pack has no image_token_id.
        let one = vision_rows(&[0.0]);
        assert!(splice_vision_rows_host(&tokens, None, &mut x, HIDDEN, Some(&one)).is_err());
    }

    #[test]
    fn stray_image_pad_without_embeddings_is_a_hard_error() {
        let tokens = [10u32, IMG, 20];
        let mut x = text_emb(&tokens);
        assert!(splice_vision_rows_host(&tokens, Some(IMG), &mut x, HIDDEN, None).is_err());
    }

    #[test]
    fn no_vision_no_pads_is_a_noop() {
        let tokens = [10u32, 20, 30];
        let mut x = text_emb(&tokens);
        let orig = x.clone();
        let n = splice_vision_rows_host(&tokens, Some(IMG), &mut x, HIDDEN, None).expect("noop");
        assert_eq!(n, 0);
        assert_eq!(x, orig);
    }

    #[test]
    fn device_splice_matches_host_splice() {
        let Ok(stream) = CudaStream::new() else {
            return;
        };
        let tokens = [10u32, IMG, 20, IMG, 30];
        let vision = vision_rows(&[0.0, 0.0]);
        let host_x = text_emb(&tokens);
        let mut buf = DeviceBuf::alloc(host_x.len() * 4).expect("alloc");
        buf.copy_from_host_async(
            unsafe { std::slice::from_raw_parts(host_x.as_ptr() as *const u8, host_x.len() * 4) },
            &stream,
        )
        .expect("upload");
        let n =
            splice_vision_rows_device(&tokens, Some(IMG), &mut buf, HIDDEN, Some(&vision), &stream)
                .expect("device splice");
        assert_eq!(n, 2);
        let mut back = vec![0.0f32; host_x.len()];
        buf.copy_to_host_async(
            unsafe { std::slice::from_raw_parts_mut(back.as_mut_ptr() as *mut u8, back.len() * 4) },
            &stream,
        )
        .expect("download");
        stream.sync().expect("sync");
        let mut expected = host_x.clone();
        splice_vision_rows_host(&tokens, Some(IMG), &mut expected, HIDDEN, Some(&vision))
            .expect("host splice");
        assert_eq!(back, expected);
    }

    /// Live-pack end-to-end splice (Phase 4 item (d)): a short prefill
    /// mixing text tokens with one preprocessed test image's tower
    /// embeddings completes and yields finite logits. Generation
    /// quality is NOT claimed here — that is the Phase 5/6 gates' job.
    /// Gated on BARBATOS_TEST_VISION_PACK + BARBATOS_TEST_VISION_IMAGE +
    /// BARBATOS_TEST_VISION_SPLICE=1 (loads the full LM weights, so it
    /// is opt-in separately from the tower-only live tests).
    #[test]
    fn live_pack_prefill_with_spliced_image() {
        use std::sync::Arc;

        use barbatos_loader::{BasaltContainer, ModelPack};

        use super::super::slot::Qwen4SlotStateGpu;
        use super::super::vision::{Qwen4VisionConfig, Qwen4VisionTower, Qwen4VisionWeights};
        use super::super::vision_preprocess::Qwen4ImagePreprocessor;
        use super::super::Qwen4Executor;
        use crate::qwen4_weights::Qwen4Weights;

        if std::env::var("BARBATOS_TEST_VISION_SPLICE").is_err() {
            return;
        }
        let Ok(pack_path) = std::env::var("BARBATOS_TEST_VISION_PACK") else {
            return;
        };
        let Ok(image_path) = std::env::var("BARBATOS_TEST_VISION_IMAGE") else {
            return;
        };
        if !std::path::Path::new(&pack_path).exists() || !std::path::Path::new(&image_path).exists()
        {
            return;
        }
        let Ok(stream) = CudaStream::new() else {
            return;
        };
        let pack = BasaltContainer::open(&pack_path).expect("open live pack");
        let image_token_id = pack.geometry().image_token_id.expect("pack image_token_id") as u32;

        // Tower embeddings for the real test image.
        let spec = pack.vision_tower().expect("vision tower spec").clone();
        let cfg = Qwen4VisionConfig::from_spec(&spec).expect("vision config");
        let pre = Qwen4ImagePreprocessor::from_vision_config(&cfg);
        let img = pre
            .preprocess_image_bytes(&std::fs::read(&image_path).expect("read image"))
            .expect("preprocess image");
        let n_img_tokens = (img.grid_w / cfg.spatial_merge) * (img.grid_h / cfg.spatial_merge);
        let tower_weights =
            Qwen4VisionWeights::load(&pack, &cfg, &stream).expect("upload tower weights");
        let tower = Qwen4VisionTower::new(cfg, tower_weights).expect("tower");
        let tower_out = tower
            .forward_host(&img.patches, img.grid_w, img.grid_h, &stream)
            .expect("tower forward");
        assert_eq!(tower_out.len(), n_img_tokens * cfg.out_dim);
        let vision = Qwen4VisionEmbeddings::new(tower_out, cfg.out_dim).expect("embeddings");

        // LM prefill: [text, vision_start, image_pad x N, vision_end, text].
        let weights = Arc::new(Qwen4Weights::load(Arc::new(pack), &stream).expect("LM weights"));
        let mut exec = Qwen4Executor::new(Arc::clone(&weights)).expect("executor");
        let mut slot = Qwen4SlotStateGpu::alloc_for_passes(&weights, 8192, 1, &exec.stream)
            .expect("slot alloc");
        let mut tokens: Vec<u32> = vec![9707, 25]; // arbitrary in-vocab text ids
        tokens.push(248053); // <|vision_start|>
        tokens.extend(std::iter::repeat_n(image_token_id, n_img_tokens));
        tokens.push(248054); // <|vision_end|>
        tokens.push(9707);
        let logits = exec
            .forward_tokens_logits_with_vision(&mut slot, &tokens, Some(&vision))
            .expect("prefill with spliced image");
        assert_eq!(logits.len(), weights.geometry.n_vocab);
        assert!(
            logits.iter().all(|v| v.is_finite()),
            "non-finite logits after spliced prefill"
        );
        assert!(
            logits.iter().any(|v| *v != 0.0),
            "degenerate all-zero logits"
        );
    }

    #[test]
    fn cursor_hands_out_rows_in_stream_order() {
        let vision = vision_rows(&[0.0, 0.0, 0.0]);
        let mut cur = VisionChunkCursor::new(&vision, Some(IMG));
        // A chunk without image tokens yields no sub-bundle.
        assert!(cur.take_for(&[10, 20]).unwrap().is_none());
        let sub = cur.take_for(&[IMG, 30, IMG]).unwrap().unwrap();
        assert_eq!(sub.row_count(), 2);
        assert_eq!(sub.row(0), &[-1.0f32; HIDDEN]);
        assert_eq!(sub.row(1), &[-2.0f32; HIDDEN]);
        let sub = cur.take_for(&[IMG]).unwrap().unwrap();
        assert_eq!(sub.row(0), &[-3.0f32; HIDDEN]);
        assert_eq!(cur.consumed(), 3);
        cur.finish().unwrap();
    }

    #[test]
    fn cursor_mismatch_is_a_hard_error() {
        // More image tokens than rows: hard error, never a silent pass.
        let vision = vision_rows(&[0.0]);
        let mut cur = VisionChunkCursor::new(&vision, Some(IMG));
        assert!(cur.take_for(&[IMG, IMG]).is_err());
        // Unconsumed rows at finish: hard error.
        let vision2 = vision_rows(&[0.0, 0.0]);
        let cur2 = VisionChunkCursor::new(&vision2, Some(IMG));
        assert!(cur2.finish().is_err());
        // Rows supplied but the pack declares no image token id: error.
        let mut cur3 = VisionChunkCursor::new(&vision2, None);
        assert!(cur3.take_for(&[IMG]).is_err());
    }
}
