//! Qwen3-VL image preprocessing for the Qwen4 vision tower (Phase 3 of
//! the Barbatos native-vision program; see `docs/vision-design.md`).
//!
//! Pipeline, mirroring the estate llama.cpp fork's mtmd path for this
//! model (`tools/mtmd/models/qwen3vl.cpp` + `mtmd-image.cpp`, the Phase 5
//! parity reference):
//!
//! 1. Decode to interleaved RGB8 (the reference decodes with stb_image at
//!    3 channels; alpha is dropped, never composited).
//! 2. Size with the reference's smart-resize: aspect preserved, edges
//!    rounded to the nearest multiple of `patch_size * spatial_merge`
//!    (32) with half-to-even rounding, then clamped into the pixel budget
//!    (see the pinned table in the design doc's Phase 3 section).
//! 3. Resize with Pillow-compatible **bicubic** resampling (separable,
//!    horizontal pass then vertical, fixed-point weights) — a direct port
//!    of `img_tool::resize_pillow` in the reference.
//! 4. Normalize per channel: `(px / 255 - mean) / std`, mean = std = 0.5.
//! 5. Patchify into the Phase 2 tower's input boundary: one F32 vector
//!    per 16x16 patch, patches in natural raster order, each vector
//!    ordered `[channel][temporal][dy][dx]`. A still image is duplicated
//!    over the temporal dim (the reference sums both temporal Conv2D
//!    slices over the same frame, `build_inp_temporal_merge`).

use anyhow::{bail, Result};

use super::vision::Qwen4VisionConfig;

/// Per-channel normalization mean (GGUF twin `clip.vision.image_mean`).
pub const QWEN3VL_IMAGE_MEAN: [f32; 3] = [0.5, 0.5, 0.5];
/// Per-channel normalization std (GGUF twin `clip.vision.image_std`).
pub const QWEN3VL_IMAGE_STD: [f32; 3] = [0.5, 0.5, 0.5];

/// Pixel budget lower bound. The mmproj GGUF carries no
/// `clip.vision.image_min_pixels` key, so the reference falls back to
/// `set_limit_image_tokens(8, 4096)`: `8 * (16 * 2)^2 = 8192`.
pub const QWEN3VL_IMAGE_MIN_PIXELS: i64 = 8 * 1024;
/// Pixel budget upper bound: `4096 * (16 * 2)^2 = 4_194_304` (same
/// fallback as [`QWEN3VL_IMAGE_MIN_PIXELS`]).
pub const QWEN3VL_IMAGE_MAX_PIXELS: i64 = 4096 * 1024;

/// Decode guard: refuse absurd pixel counts before allocation. The
/// reference guards its bitmap loads the same way in spirit; the exact
/// cap is ours (any real input is orders of magnitude below it).
const MAX_IMAGE_PIXELS: u64 = 1 << 28;

/// Preprocessing parameters for one vision tower configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Qwen4ImagePreprocessor {
    pub patch_size: usize,
    pub temporal_patch: usize,
    pub in_channels: usize,
    pub spatial_merge: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub min_pixels: i64,
    pub max_pixels: i64,
}

impl Qwen4ImagePreprocessor {
    /// Parameters for the Phase 2 tower described by `cfg`, with the
    /// reference normalization and pixel budget for this model.
    pub fn from_vision_config(cfg: &Qwen4VisionConfig) -> Self {
        Self {
            patch_size: cfg.patch_size,
            temporal_patch: cfg.temporal_patch,
            in_channels: cfg.in_channels,
            spatial_merge: cfg.spatial_merge,
            mean: QWEN3VL_IMAGE_MEAN,
            std: QWEN3VL_IMAGE_STD,
            min_pixels: QWEN3VL_IMAGE_MIN_PIXELS,
            max_pixels: QWEN3VL_IMAGE_MAX_PIXELS,
        }
    }

    /// Patch-vector length, identical to the tower's `patch_dim`.
    pub fn patch_dim(&self) -> usize {
        self.in_channels * self.temporal_patch * self.patch_size * self.patch_size
    }

    /// Alignment factor of the smart-resize: `patch_size * spatial_merge`
    /// (32 for this tower), so image tokens come out `(H/32) x (W/32)`.
    pub fn size_factor(&self) -> usize {
        self.patch_size * self.spatial_merge
    }

    /// Target size for an image of `width` x `height` under the
    /// reference sizing rules.
    pub fn target_size(&self, width: usize, height: usize) -> (usize, usize) {
        smart_resize(
            width,
            height,
            self.size_factor(),
            self.min_pixels,
            self.max_pixels,
        )
    }

    /// Full pipeline from encoded image bytes (PNG/JPEG; the `image`
    /// crate sniffs the format from the bytes, as stb_image does for
    /// the reference).
    pub fn preprocess_image_bytes(&self, bytes: &[u8]) -> Result<PreprocessedImage> {
        let img = ImageDecodeBudget::default().decode(bytes)?;
        let (w, h) = (img.width() as usize, img.height() as usize);
        check_pixel_count(w, h)?;
        let rgb = img;
        self.preprocess_rgb8(rgb.as_raw(), w, h)
    }

    /// Full pipeline from an interleaved RGB8 buffer of `width` x
    /// `height` pixels.
    pub fn preprocess_rgb8(
        &self,
        rgb: &[u8],
        width: usize,
        height: usize,
    ) -> Result<PreprocessedImage> {
        if width == 0 || height == 0 {
            bail!("image dimensions must be non-zero, got {width}x{height}");
        }
        check_pixel_count(width, height)?;
        let need = width * height * 3;
        if rgb.len() != need {
            bail!(
                "RGB buffer len {} != {width}x{height}x3 = {need}",
                rgb.len()
            );
        }
        if self.in_channels != 3 {
            bail!(
                "preprocessor expects 3 input channels, config has {}",
                self.in_channels
            );
        }
        let (tw, th) = self.target_size(width, height);
        let resized = if (tw, th) == (width, height) {
            rgb.to_vec()
        } else {
            resize_bicubic_pillow(rgb, width, height, tw, th)
        };
        let patches = self.patchify(&resized, tw, th);
        Ok(PreprocessedImage {
            grid_w: tw / self.patch_size,
            grid_h: th / self.patch_size,
            resized_width: tw,
            resized_height: th,
            patches,
        })
    }

    /// Normalize + patchify an already-resized interleaved RGB8 image
    /// whose dimensions are multiples of the patch size. Layout per
    /// patch vector: `[channel][temporal][dy][dx]`; the still image is
    /// duplicated over the temporal dim.
    fn patchify(&self, rgb: &[u8], width: usize, height: usize) -> Vec<f32> {
        let p = self.patch_size;
        let grid_w = width / p;
        let grid_h = height / p;
        let patch_dim = self.patch_dim();
        let mut out = vec![0.0f32; grid_w * grid_h * patch_dim];
        for py in 0..grid_h {
            for px in 0..grid_w {
                let patch_idx = py * grid_w + px;
                let base = patch_idx * patch_dim;
                for c in 0..self.in_channels {
                    for t in 0..self.temporal_patch {
                        for dy in 0..p {
                            let y = py * p + dy;
                            for dx in 0..p {
                                let x = px * p + dx;
                                let px_val = rgb[(y * width + x) * 3 + c] as f32 / 255.0;
                                let v = (px_val - self.mean[c]) / self.std[c];
                                let off = ((c * self.temporal_patch + t) * p + dy) * p + dx;
                                out[base + off] = v;
                            }
                        }
                    }
                }
            }
        }
        out
    }
}

/// Output of preprocessing: tower-ready patch vectors plus the patch
/// grid they belong to.
#[derive(Debug, Clone)]
pub struct PreprocessedImage {
    /// F32 patch vectors in natural raster order, in the Phase 2
    /// tower's input layout. Length `grid_w * grid_h * patch_dim`.
    pub patches: Vec<f32>,
    /// Patch grid width (`resized_width / patch_size`).
    pub grid_w: usize,
    /// Patch grid height (`resized_height / patch_size`).
    pub grid_h: usize,
    pub resized_width: usize,
    pub resized_height: usize,
}

impl PreprocessedImage {
    /// Merged (LLM-side) image tokens for this grid at the given
    /// spatial merge factor: `(grid_w / merge) * (grid_h / merge)`.
    pub fn num_image_tokens(&self, spatial_merge: usize) -> usize {
        (self.grid_w / spatial_merge) * (self.grid_h / spatial_merge)
    }
}

fn check_pixel_count(width: usize, height: usize) -> Result<()> {
    let n = (width as u64).saturating_mul(height as u64);
    if n > MAX_IMAGE_PIXELS {
        bail!("image {width}x{height} exceeds the {MAX_IMAGE_PIXELS}-pixel decode guard");
    }
    Ok(())
}

/// The reference smart-resize (`img_tool::calc_size_preserved_ratio` in
/// mtmd-image.cpp, reached via `mtmd_image_preprocessor_dyn_size` —
/// Qwen3-VL images use the dyn-size path): round each edge to the
/// nearest multiple of `factor` (half-to-even, like Python `round()`),
/// with a floor of one factor; if the result exceeds `max_pixels`,
/// scale down by `beta = sqrt(w*h/max_pixels)` and floor to the
/// factor; if below `min_pixels`, scale up by
/// `beta = sqrt(min_pixels/(w*h))` and ceil to the factor. A bound of
/// 0 disables that clamp. Arithmetic is f32, as in the reference.
pub fn smart_resize(
    width: usize,
    height: usize,
    factor: usize,
    min_pixels: i64,
    max_pixels: i64,
) -> (usize, usize) {
    if width == 0 || height == 0 || factor == 0 {
        return (0, 0);
    }
    let f = factor as f32;
    let fi = factor as i64;
    let round_by_factor = |x: f32| -> i64 { ((x / f).round_ties_even() as i64) * fi };
    let ceil_by_factor = |x: f32| -> i64 { ((x / f).ceil() as i64) * fi };
    let floor_by_factor = |x: f32| -> i64 { ((x / f).floor() as i64) * fi };

    let mut w_bar = fi.max(round_by_factor(width as f32));
    let mut h_bar = fi.max(round_by_factor(height as f32));

    if max_pixels > 0 && h_bar * w_bar > max_pixels {
        let beta = ((height as f32 * width as f32) / max_pixels as f32).sqrt();
        h_bar = fi.max(floor_by_factor(height as f32 / beta));
        w_bar = fi.max(floor_by_factor(width as f32 / beta));
    } else if min_pixels > 0 && h_bar * w_bar < min_pixels {
        let beta = (min_pixels as f32 / (height as f32 * width as f32)).sqrt();
        h_bar = ceil_by_factor(height as f32 * beta);
        w_bar = ceil_by_factor(width as f32 * beta);
    }

    (w_bar as usize, h_bar as usize)
}

// ---------------------------------------------------------------------------
// Pillow-compatible bicubic resampling (port of the reference's
// `img_tool::resize_pillow` with RESIZE_ALGO_BICUBIC, no torch flag):
// separable two-pass (horizontal, then vertical), Catmull-Rom-style
// kernel with a = -0.5, antialiased by widening the filter on
// downscale, weights quantized to 22-bit fixed point, per-pass
// rounding bias of 0.5 and clipping to [0, 255].
// ---------------------------------------------------------------------------

const RESAMPLE_PRECISION_BITS: i32 = 22;

fn bicubic_filter(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

/// Precompute fixed-point filter weights for one dimension, exactly as
/// the reference does. Returns (bounds, weights, ksize) with bounds as
/// (xmin, count) pairs per output position.
fn precompute_resample_weights(
    in_size: usize,
    out_size: usize,
) -> (Vec<(i32, i32)>, Vec<i32>, usize) {
    let filter_support = 2.0f64; // bicubic
    let scale = in_size as f64 / out_size as f64;
    let filterscale = if scale < 1.0 { 1.0 } else { scale };
    let support = filter_support * filterscale;
    let ksize = (support.ceil() as usize) * 2 + 1;

    let mut pre_weights = vec![0.0f64; out_size * ksize];
    let mut bounds = vec![(0i32, 0i32); out_size];
    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let ss = 1.0 / filterscale;
        let mut xmin = (center - support + 0.5) as i32;
        if xmin < 0 {
            xmin = 0;
        }
        let mut xmax = (center + support + 0.5) as i32;
        if xmax > in_size as i32 {
            xmax = in_size as i32;
        }
        xmax -= xmin;
        let mut ww = 0.0f64;
        for x in 0..xmax {
            // Distance from the input pixel center to the output pixel
            // center in input space, as in the reference.
            let w = bicubic_filter(((x + xmin) as f64 - center + 0.5) * ss);
            pre_weights[xx * ksize + x as usize] = w;
            ww += w;
        }
        if ww != 0.0 {
            for x in 0..xmax {
                pre_weights[xx * ksize + x as usize] /= ww;
            }
        }
        bounds[xx] = (xmin, xmax);
    }

    let fxp_scale = (1i64 << RESAMPLE_PRECISION_BITS) as f64;
    let weights: Vec<i32> = pre_weights
        .iter()
        .map(|&w| {
            let rounded = w * fxp_scale + if w < 0.0 { -0.5 } else { 0.5 };
            rounded as i32
        })
        .collect();
    (bounds, weights, ksize)
}

fn clip8(v: i64) -> u8 {
    v.clamp(0, 255) as u8
}

fn resample_horizontal(
    src: &[u8],
    in_w: usize,
    in_h: usize,
    out_w: usize,
    bounds: &[(i32, i32)],
    weights: &[i32],
    ksize: usize,
) -> Vec<u8> {
    let mut out = vec![0u8; out_w * in_h * 3];
    let bias: i64 = 1 << (RESAMPLE_PRECISION_BITS - 1);
    for yy in 0..in_h {
        let src_row = &src[yy * in_w * 3..(yy + 1) * in_w * 3];
        for xx in 0..out_w {
            let (xmin, xcnt) = bounds[xx];
            let k = &weights[xx * ksize..xx * ksize + ksize];
            let mut acc = [bias, bias, bias];
            for x in 0..xcnt as usize {
                let p = &src_row[(xmin as usize + x) * 3..];
                let kv = k[x] as i64;
                acc[0] += p[0] as i64 * kv;
                acc[1] += p[1] as i64 * kv;
                acc[2] += p[2] as i64 * kv;
            }
            let dst = &mut out[(yy * out_w + xx) * 3..];
            dst[0] = clip8(acc[0] >> RESAMPLE_PRECISION_BITS);
            dst[1] = clip8(acc[1] >> RESAMPLE_PRECISION_BITS);
            dst[2] = clip8(acc[2] >> RESAMPLE_PRECISION_BITS);
        }
    }
    out
}

fn resample_vertical(
    src: &[u8],
    width: usize,
    out_h: usize,
    bounds: &[(i32, i32)],
    weights: &[i32],
    ksize: usize,
) -> Vec<u8> {
    let row_elems = width * 3;
    let mut out = vec![0u8; row_elems * out_h];
    let bias: i64 = 1 << (RESAMPLE_PRECISION_BITS - 1);
    let mut acc = vec![0i64; row_elems];
    for yy in 0..out_h {
        let (ymin, ycnt) = bounds[yy];
        let k = &weights[yy * ksize..yy * ksize + ksize];
        acc.iter_mut().for_each(|a| *a = bias);
        for y in 0..ycnt as usize {
            let src_row =
                &src[(ymin as usize + y) * row_elems..(ymin as usize + y + 1) * row_elems];
            let kv = k[y] as i64;
            for i in 0..row_elems {
                acc[i] += src_row[i] as i64 * kv;
            }
        }
        let dst = &mut out[yy * row_elems..(yy + 1) * row_elems];
        for i in 0..row_elems {
            dst[i] = clip8(acc[i] >> RESAMPLE_PRECISION_BITS);
        }
    }
    out
}

/// Resize an interleaved RGB8 image with the reference's
/// Pillow-compatible bicubic resampling. Dimensions that already match
/// are copied through untouched, as in the reference.
pub fn resize_bicubic_pillow(
    src: &[u8],
    in_w: usize,
    in_h: usize,
    out_w: usize,
    out_h: usize,
) -> Vec<u8> {
    debug_assert_eq!(src.len(), in_w * in_h * 3);
    let need_h = out_w != in_w;
    let need_v = out_h != in_h;
    if !need_h && !need_v {
        return src.to_vec();
    }
    let mut cur: Vec<u8> = src.to_vec();
    let mut cur_w = in_w;
    if need_h {
        let (bounds, weights, ksize) = precompute_resample_weights(in_w, out_w);
        cur = resample_horizontal(&cur, in_w, in_h, out_w, &bounds, &weights, ksize);
        cur_w = out_w;
    }
    if need_v {
        let (bounds, weights, ksize) = precompute_resample_weights(in_h, out_h);
        cur = resample_vertical(&cur, cur_w, out_h, &bounds, &weights, ksize);
    }
    cur
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_preprocessor() -> Qwen4ImagePreprocessor {
        Qwen4ImagePreprocessor {
            patch_size: 16,
            temporal_patch: 2,
            in_channels: 3,
            spatial_merge: 2,
            mean: QWEN3VL_IMAGE_MEAN,
            std: QWEN3VL_IMAGE_STD,
            min_pixels: QWEN3VL_IMAGE_MIN_PIXELS,
            max_pixels: QWEN3VL_IMAGE_MAX_PIXELS,
        }
    }

    fn norm(v: u8) -> f32 {
        (v as f32 / 255.0 - 0.5) / 0.5
    }

    // ---- smart_resize -------------------------------------------------

    #[test]
    fn smart_resize_aligned_image_unchanged() {
        // 1024x768 is already a multiple of 32 and inside the budget.
        assert_eq!(smart_resize(1024, 768, 32, 8192, 4_194_304), (1024, 768));
        assert_eq!(smart_resize(32, 32, 32, 8192, 4_194_304), (96, 96));
    }

    #[test]
    fn smart_resize_rounds_to_factor() {
        // 100 -> 96 (3.125 rounds to 3); product stays above min_pixels.
        assert_eq!(smart_resize(100, 100, 32, 8192, 4_194_304), (96, 96));
        // 200x50 -> 192x64, product 12288 >= 8192, no budget clamp.
        assert_eq!(smart_resize(200, 50, 32, 8192, 4_194_304), (192, 64));
    }

    #[test]
    fn smart_resize_half_even_rounding() {
        // 80/32 = 2.5 -> nearbyint gives 2 (even), not 3: Python round().
        assert_eq!(smart_resize(80, 4096, 32, 8192, 4_194_304), (64, 4096));
        // 48/32 = 1.5 -> 2 (even).
        assert_eq!(smart_resize(48, 4096, 32, 8192, 4_194_304), (64, 4096));
    }

    #[test]
    fn smart_resize_min_pixels_upscale() {
        // 64x64 = 4096 px < 8192: beta = sqrt(2), edges ceil to 96.
        assert_eq!(smart_resize(64, 64, 32, 8192, 4_194_304), (96, 96));
    }

    #[test]
    fn smart_resize_max_pixels_downscale() {
        let (w, h) = smart_resize(4000, 3000, 32, 8192, 4_194_304);
        assert_eq!(w % 32, 0);
        assert_eq!(h % 32, 0);
        assert!((w * h) as i64 <= 4_194_304, "product {} over budget", w * h);
        // Aspect roughly preserved (within one factor step).
        let want = 4000.0f64 / 3000.0;
        let got = w as f64 / h as f64;
        assert!((got - want).abs() < 0.05, "aspect drifted: {got} vs {want}");
        // Token count within the 4096-token cap.
        assert!((w / 32) * (h / 32) <= 4096);
    }

    #[test]
    fn smart_resize_bounds_disabled() {
        // min/max of 0 disable the clamps (reference behavior).
        assert_eq!(smart_resize(100, 100, 32, 0, 0), (96, 96));
        assert_eq!(smart_resize(4000, 3000, 32, 0, 0), (4000, 3008));
    }

    // ---- bicubic resize ------------------------------------------------

    #[test]
    fn resize_identity_is_exact_copy() {
        let src: Vec<u8> = (0..3 * 2 * 3).map(|i| (i * 37 % 256) as u8).collect();
        let out = resize_bicubic_pillow(&src, 3, 2, 3, 2);
        assert_eq!(out, src);
    }

    #[test]
    fn resize_solid_color_is_invariant() {
        let src = [77u8, 150, 201].repeat(7 * 5);
        let out = resize_bicubic_pillow(&src, 7, 5, 13, 11);
        assert_eq!(out.len(), 13 * 11 * 3);
        for px in out.as_chunks::<3>().0 {
            assert_eq!(*px, [77, 150, 201]);
        }
        // Downscale too.
        let out = resize_bicubic_pillow(&src, 7, 5, 3, 2);
        for px in out.as_chunks::<3>().0 {
            assert_eq!(*px, [77, 150, 201]);
        }
    }

    #[test]
    fn resize_single_pixel_fills() {
        let src = vec![10u8, 20, 30];
        let out = resize_bicubic_pillow(&src, 1, 1, 32, 32);
        assert!(out.as_chunks::<3>().0.iter().all(|px| *px == [10, 20, 30]));
    }

    // ---- patchify -------------------------------------------------------

    #[test]
    fn patchify_solid_color_exact_values() {
        let pp = Qwen4ImagePreprocessor {
            min_pixels: 0,
            max_pixels: 0,
            ..test_preprocessor()
        };
        let rgb = [200u8, 100, 50].repeat(32 * 32);
        let out = pp.preprocess_rgb8(&rgb, 32, 32).expect("preprocess");
        assert_eq!((out.grid_w, out.grid_h), (2, 2));
        assert_eq!(out.patches.len(), 4 * pp.patch_dim());
        let expect = [norm(200), norm(100), norm(50)];
        for patch in out.patches.chunks_exact(pp.patch_dim()) {
            for (c, &exp) in expect.iter().enumerate() {
                for t in 0..2 {
                    for i in 0..256 {
                        let off = (c * 2 + t) * 256 + i;
                        assert_eq!(patch[off], exp, "c={c} t={t} i={i}");
                    }
                }
            }
        }
    }

    #[test]
    fn patchify_layout_positions() {
        let pp = Qwen4ImagePreprocessor {
            min_pixels: 0,
            max_pixels: 0,
            ..test_preprocessor()
        };
        // 64x32 image, pixel value encodes (x, y, c) so every position
        // is checkable: v = (x + 64*y + 7*c) % 256.
        let (w, h) = (64usize, 32usize);
        let mut rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                for c in 0..3 {
                    rgb[(y * w + x) * 3 + c] = ((x + 64 * y + 7 * c) % 256) as u8;
                }
            }
        }
        let out = pp.preprocess_rgb8(&rgb, w, h).expect("preprocess");
        assert_eq!((out.grid_w, out.grid_h), (4, 2));
        let pd = pp.patch_dim();
        // Patch (py=1, px=2) is raster index 1*4+2 = 6.
        let patch = &out.patches[6 * pd..7 * pd];
        for c in 0..3 {
            for t in 0..2 {
                for dy in 0..16 {
                    for dx in 0..16 {
                        let x = 2 * 16 + dx;
                        let y = 16 + dy;
                        let want = norm(((x + 64 * y + 7 * c) % 256) as u8);
                        let off = ((c * 2 + t) * 16 + dy) * 16 + dx;
                        assert_eq!(patch[off], want, "c={c} t={t} dy={dy} dx={dx}");
                    }
                }
            }
        }
        // First patch, last element: c=2, t=1, dy=15, dx=15 -> pixel (15,15).
        let p0 = &out.patches[..pd];
        assert_eq!(p0[pd - 1], norm(((15 + 64 * 15 + 14) % 256) as u8));
    }

    #[test]
    fn patchify_checkerboard() {
        let pp = Qwen4ImagePreprocessor {
            min_pixels: 0,
            max_pixels: 0,
            ..test_preprocessor()
        };
        let (w, h) = (32usize, 32usize);
        let mut rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let v = if (x + y) % 2 == 0 { 255u8 } else { 0u8 };
                for c in 0..3 {
                    rgb[(y * w + x) * 3 + c] = v;
                }
            }
        }
        let out = pp.preprocess_rgb8(&rgb, w, h).expect("preprocess");
        let pd = pp.patch_dim();
        // norm(255) = 1.0, norm(0) = -1.0 exactly.
        for (pi, patch) in out.patches.chunks_exact(pd).enumerate() {
            let px0 = (pi % 2) * 16;
            let py0 = (pi / 2) * 16;
            for dy in 0..16 {
                for dx in 0..16 {
                    let want = if (px0 + dx + py0 + dy) % 2 == 0 {
                        1.0
                    } else {
                        -1.0
                    };
                    assert_eq!(patch[dy * 16 + dx], want, "patch {pi} dy={dy} dx={dx}");
                }
            }
        }
    }

    // ---- full pipeline sizing -------------------------------------------

    #[test]
    fn pipeline_token_grid_for_aspect_ratios() {
        let pp = test_preprocessor();
        let cases = [
            ((1024usize, 768usize), (64usize, 48usize), 768usize),
            ((200, 50), (12, 4), 12),
            ((100, 100), (6, 6), 9),
            ((1920, 1080), (120, 68), 2040),
        ];
        for ((w, h), (gw, gh), tokens) in cases {
            let rgb = vec![128u8; w * h * 3];
            let out = pp.preprocess_rgb8(&rgb, w, h).expect("preprocess");
            assert_eq!((out.grid_w, out.grid_h), (gw, gh), "input {w}x{h}");
            assert_eq!(out.num_image_tokens(2), tokens, "input {w}x{h}");
            assert_eq!(out.patches.len(), gw * gh * pp.patch_dim());
            assert!(out.patches.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn pipeline_rejects_bad_input() {
        let pp = test_preprocessor();
        assert!(pp.preprocess_rgb8(&[], 0, 0).is_err());
        assert!(pp.preprocess_rgb8(&[0u8; 10], 32, 32).is_err());
        assert!(pp.preprocess_image_bytes(b"this is not an image").is_err());
        assert!(pp.preprocess_image_bytes(&[]).is_err());
    }

    // ---- decode path ------------------------------------------------------

    fn encode_png(rgb: &[u8], w: u32, h: u32) -> Vec<u8> {
        let mut buf = Vec::new();
        let img = image::RgbImage::from_raw(w, h, rgb.to_vec()).expect("buffer");
        img.write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png)
            .expect("png encode");
        buf
    }

    #[test]
    fn decode_png_roundtrip_exact() {
        let pp = Qwen4ImagePreprocessor {
            min_pixels: 0,
            max_pixels: 0,
            ..test_preprocessor()
        };
        // 32x32 gradient.
        let (w, h) = (32usize, 32usize);
        let mut rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                rgb[(y * w + x) * 3] = x as u8 * 8;
                rgb[(y * w + x) * 3 + 1] = y as u8 * 8;
                rgb[(y * w + x) * 3 + 2] = 99;
            }
        }
        let png = encode_png(&rgb, 32, 32);
        let out = pp.preprocess_image_bytes(&png).expect("preprocess png");
        assert_eq!((out.grid_w, out.grid_h), (2, 2));
        // Patch (0,0), c=0, t=0, dy=3, dx=5 -> pixel (5,3) red = 40.
        assert_eq!(out.patches[3 * 16 + 5], norm(40));
        // Truncated PNG must error, not panic.
        assert!(pp.preprocess_image_bytes(&png[..24]).is_err());
    }

    #[test]
    fn decode_jpeg_shape_and_range() {
        let pp = test_preprocessor();
        let (w, h) = (64u32, 48u32);
        let mut rgb = vec![0u8; (w * h * 3) as usize];
        for i in 0..(w * h) as usize {
            rgb[i * 3] = (i % 256) as u8;
            rgb[i * 3 + 1] = 128;
            rgb[i * 3 + 2] = 255 - (i % 256) as u8;
        }
        let img = image::RgbImage::from_raw(w, h, rgb).expect("buffer");
        let mut buf = Vec::new();
        let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut buf, 92);
        enc.encode_image(&img).expect("jpeg encode");
        let out = pp.preprocess_image_bytes(&buf).expect("preprocess jpeg");
        // 64x48 -> round to 64x64 (48/32 = 1.5 rounds to 2), product
        // 4096 < 8192 -> beta = sqrt(8192/3072) ~= 1.633 -> ceil to
        // 128x96.
        assert_eq!((out.resized_width, out.resized_height), (128, 96));
        assert_eq!(out.num_image_tokens(2), 12);
        assert!(out
            .patches
            .iter()
            .all(|v| v.is_finite() && *v >= -1.05 && *v <= 1.05));
    }

    // ---- live end-to-end (env-gated, like the Phase 2 tower tests) -------

    #[test]
    fn live_pack_preprocess_and_tower_forward() {
        use barbatos_cuda_sys::CudaStream;
        use barbatos_loader::BasaltContainer;

        use super::super::vision::{Qwen4VisionConfig, Qwen4VisionTower, Qwen4VisionWeights};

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
        let bytes = std::fs::read(&image_path).expect("read test image");
        let pack = BasaltContainer::open(&pack_path).expect("open live pack");
        let spec = pack.vision_tower().expect("vision tower spec").clone();
        let cfg = Qwen4VisionConfig::from_spec(&spec).expect("config");
        let pp = Qwen4ImagePreprocessor::from_vision_config(&cfg);
        let pre = pp.preprocess_image_bytes(&bytes).expect("preprocess");
        let tokens = pre.num_image_tokens(cfg.spatial_merge);
        assert_eq!(
            tokens,
            (pre.resized_width / 32) * (pre.resized_height / 32),
            "token count must follow the (H/32)x(W/32) sizing rule"
        );
        assert_eq!(pre.patches.len(), pre.grid_w * pre.grid_h * cfg.patch_dim);
        assert!(pre.patches.iter().all(|v| v.is_finite()));

        let weights = Qwen4VisionWeights::load(&pack, &cfg, &stream).expect("tower weights");
        let tower = Qwen4VisionTower::new(cfg, weights).expect("tower");
        let out = tower
            .forward_host(&pre.patches, pre.grid_w, pre.grid_h, &stream)
            .expect("tower forward");
        assert_eq!(out.len(), tokens * cfg.out_dim);
        assert_eq!(cfg.out_dim, 2048);
        assert!(out.iter().all(|v| v.is_finite()), "non-finite embeddings");
        assert!(
            out.iter().any(|v| *v != 0.0),
            "degenerate all-zero embeddings"
        );
    }

    // ---- Phase 5 tower-parity dump (env-gated) --------------------------
    //
    // Writes the tower embeddings for one image to a VDMP binary dump
    // (magic "VDMP", u32 rows, u32 width, u32 grid_nx, u32 grid_ny,
    // then f32 rows) for comparison against the llama.cpp mtmd
    // reference (tools/vision-parity/mtmd_dump.cpp). Also writes the
    // preprocessed patch tensor next to it as `<out>.patches` in the
    // same format (rows = patch count, width = patch_dim).
    //
    // Env: BARBATOS_TEST_VISION_PACK + BARBATOS_TEST_VISION_DUMP=<out>
    // and exactly one input route:
    //   BARBATOS_TEST_VISION_IMAGE=<file>          (decode from bytes)
    //   BARBATOS_TEST_VISION_RGB=<file> + _RGB_W + _RGB_H (raw RGB24)
    #[test]
    fn dump_live_tower_embeddings_for_parity() {
        use barbatos_cuda_sys::CudaStream;
        use barbatos_loader::BasaltContainer;

        use super::super::vision::{Qwen4VisionConfig, Qwen4VisionTower, Qwen4VisionWeights};

        let Ok(pack_path) = std::env::var("BARBATOS_TEST_VISION_PACK") else {
            return;
        };
        let Ok(dump_path) = std::env::var("BARBATOS_TEST_VISION_DUMP") else {
            return;
        };
        if !std::path::Path::new(&pack_path).exists() {
            return;
        }
        let Ok(stream) = CudaStream::new() else {
            return;
        };
        let pack = BasaltContainer::open(&pack_path).expect("open live pack");
        let spec = pack.vision_tower().expect("vision tower spec").clone();
        let cfg = Qwen4VisionConfig::from_spec(&spec).expect("config");
        let pp = Qwen4ImagePreprocessor::from_vision_config(&cfg);

        let pre = if let Ok(image_path) = std::env::var("BARBATOS_TEST_VISION_IMAGE") {
            let bytes = std::fs::read(&image_path).expect("read test image");
            pp.preprocess_image_bytes(&bytes).expect("preprocess bytes")
        } else if let Ok(rgb_path) = std::env::var("BARBATOS_TEST_VISION_RGB") {
            let w: usize = std::env::var("BARBATOS_TEST_VISION_RGB_W")
                .expect("RGB_W")
                .parse()
                .expect("RGB_W parse");
            let h: usize = std::env::var("BARBATOS_TEST_VISION_RGB_H")
                .expect("RGB_H")
                .parse()
                .expect("RGB_H parse");
            let rgb = std::fs::read(&rgb_path).expect("read raw rgb");
            assert_eq!(rgb.len(), w * h * 3, "raw rgb size");
            pp.preprocess_rgb8(&rgb, w, h).expect("preprocess rgb")
        } else {
            return;
        };

        fn write_vdmp(path: &str, rows: &[f32], n_rows: usize, width: usize, nx: usize, ny: usize) {
            let mut buf = Vec::with_capacity(20 + rows.len() * 4);
            buf.extend_from_slice(b"VDMP");
            for v in [n_rows as u32, width as u32, nx as u32, ny as u32] {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            for v in rows {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            std::fs::write(path, buf).expect("write dump");
        }

        let tokens = pre.num_image_tokens(cfg.spatial_merge);
        write_vdmp(
            &format!("{dump_path}.patches"),
            &pre.patches,
            pre.grid_w * pre.grid_h,
            cfg.patch_dim,
            pre.grid_w,
            pre.grid_h,
        );

        let weights = Qwen4VisionWeights::load(&pack, &cfg, &stream).expect("tower weights");
        let tower = Qwen4VisionTower::new(cfg, weights).expect("tower");
        let out = tower
            .forward_host(&pre.patches, pre.grid_w, pre.grid_h, &stream)
            .expect("tower forward");
        assert_eq!(out.len(), tokens * cfg.out_dim);
        write_vdmp(
            &dump_path,
            &out,
            tokens,
            cfg.out_dim,
            pre.resized_width / 32,
            pre.resized_height / 32,
        );
        eprintln!(
            "vision parity dump: {} tokens (grid {}x{}), resized {}x{} -> {dump_path}",
            tokens,
            pre.resized_width / 32,
            pre.resized_height / 32,
            pre.resized_width,
            pre.resized_height
        );
    }
}
/// Share one budget across all images in a request, before acquiring a slot.
#[derive(Default)]
pub struct ImageDecodeBudget {
    pixels: u64,
    bytes: u64,
    encoded: usize,
    count: usize,
}
impl ImageDecodeBudget {
    pub fn decode(&mut self, data: &[u8]) -> Result<image::RgbImage> {
        use image::{ImageDecoder, ImageFormat, ImageReader};
        let format = image::guess_format(data).ok();
        let codec = match format {
            Some(ImageFormat::Png) => "png",
            Some(ImageFormat::Jpeg) => "jpeg",
            _ => "unknown",
        };
        let bucket = match data.len() {
            0..=65535 => "lt64KiB",
            65536..=1048575 => "lt1MiB",
            _ => "ge1MiB",
        };
        let index = self.count;
        let err = |cause: &str| {
            anyhow::anyhow!("invalid image[{index}] codec={codec} bucket={bucket} cause={cause}")
        };
        if index >= 16 || data.len() > 20 << 20 || self.encoded + data.len() > 40 << 20 {
            return Err(err("input_limit"));
        }
        let format = format
            .filter(|_| codec != "unknown")
            .ok_or_else(|| err("unsupported"))?;
        let mut reader = ImageReader::with_format(std::io::Cursor::new(data), format);
        let mut limits = image::Limits::default();
        limits.max_image_width = Some(16384);
        limits.max_image_height = Some(16384);
        limits.max_alloc = Some(256 << 20);
        reader.limits(limits);
        let sanitize = |e: image::ImageError| {
            err(match e {
                image::ImageError::Limits(_) => "limit",
                image::ImageError::IoError(ref io)
                    if io.kind() == std::io::ErrorKind::UnexpectedEof =>
                {
                    "truncated"
                }
                _ => "decode",
            })
        };
        let decoder = reader.into_decoder().map_err(sanitize)?;
        let (w, h) = decoder.dimensions();
        let pixels = u64::from(w) * u64::from(h);
        if pixels == 0 || pixels > (32 << 20) - self.pixels {
            return Err(err("pixel_limit"));
        }
        // Charge both native raster and RGB conversion before allocating either.
        let bytes = decoder.total_bytes().saturating_add(3 * pixels);
        if bytes > (256 << 20) - self.bytes {
            return Err(err("byte_limit"));
        }
        let rgb = image::DynamicImage::from_decoder(decoder)
            .map_err(sanitize)?
            .into_rgb8();
        self.pixels += pixels;
        self.bytes += bytes;
        self.encoded += data.len();
        self.count += 1;
        Ok(rgb)
    }
}
#[cfg(test)]
mod decode_budget_tests {
    use super::*;
    #[test]
    fn malformed_signatures() {
        for (data, codec) in [
            (b"\x89PNG\r\n\x1a\nprivate".as_slice(), "png"),
            (b"\xff\xd8\xffprivate".as_slice(), "jpeg"),
        ] {
            let e = ImageDecodeBudget::default()
                .decode(data)
                .unwrap_err()
                .to_string();
            assert!(e.contains(codec) && e.contains("bucket=lt64KiB") && !e.contains("private"));
        }
    }
    #[test]
    fn aggregate_limits() {
        for fmt in [image::ImageFormat::Png, image::ImageFormat::Jpeg] {
            let mut buf = std::io::Cursor::new(Vec::new());
            image::RgbImage::new(1, 1).write_to(&mut buf, fmt).unwrap();
            let data = buf.get_ref();
            let mut b = ImageDecodeBudget {
                pixels: (32 << 20) - 2,
                ..Default::default()
            };
            b.decode(data).unwrap();
            b.decode(data).unwrap();
            assert!(b
                .decode(data)
                .unwrap_err()
                .to_string()
                .contains("pixel_limit"));
            let mut b = ImageDecodeBudget {
                bytes: (256 << 20) - 6,
                ..Default::default()
            };
            b.decode(data).unwrap();
            assert!(b
                .decode(data)
                .unwrap_err()
                .to_string()
                .contains("byte_limit"));
        }
    }
}
