//! Qwen3-VL vision tower forward (Phase 2 of the Barbatos native-vision
//! program; see `docs/vision-design.md`).
//!
//! Pipeline, mirroring the estate llama.cpp fork's qwen3vl mtmd graph
//! (`tools/mtmd/models/qwen3vl.cpp`), which is the Phase 5 parity reference:
//!
//! 1. Patch embedding: the fused `[16,16,2,3,1152]` conv weight is applied as
//!    a BF16 GEMM over preprocessed patch vectors (the two temporal slices
//!    sum, exactly like the reference's two Conv2D passes over a duplicated
//!    still frame), plus patch bias.
//! 2. Token permutation into spatial-merge order (2x2 blocks, dx fastest
//!    inside a block) — the same order the reference's reshape/permute chain
//!    produces, so the merger is a plain row-group reinterpretation.
//! 3. Learned position embedding: 48x48 table, bilinear interpolation with
//!    align-corners (ggml upscale semantics), added per token.
//! 4. 27 pre-LayerNorm blocks: fused-QKV attention with vision M-RoPE
//!    (ggml `rope_vision`), full bidirectional SDPA at scale
//!    `1/sqrt(head_dim)`, output projection, then GELU MLP. All biases kept.
//! 5. Merger: per-token LayerNorm, 2x2 group concat (4608), fc1 + GELU,
//!    fc2 -> 2048 (the LLM embedding width).
//!
//! Input boundary (Phase 3 preprocessing feeds this): one F32 patch vector
//! per patch, patches in natural raster order (row-major over the patch
//! grid), each vector of length `in_channels * temporal_patch * patch_size^2`
//! ordered `[channel][temporal][dy][dx]` with pixel values already
//! normalized. The fused patch weight's memory layout
//! (`out * patch_dim + c*(t*P*P) + t*(P*P) + dy*P + dx`) matches that order.
//!
//! Pinned numerics (evidence in the design doc's Phase 2 section):
//! - GELU is the **tanh approximation** (`ggml_gelu`), not erf-exact.
//! - Position interpolation is bilinear with **align corners**.
//! - RoPE theta is 10000; per-axis pair frequencies span the full
//!   half-head range (ggml `rope_vision` sections `[18, 18]` of 72).
//! - Attention head count (16) comes from the GGUF twin's
//!   `clip.vision.attention.head_count`; it is not shape-derivable.

use anyhow::{bail, Context, Result};
use barbatos_cuda_sys::{check, ffi, CudaStream, DeviceBuf};
use barbatos_loader::{BasaltContainer, ModelPack, VisionTowerSpec};

/// Attention head count of the Qwen3-VL tower in the Qwen4 pack.
/// Source: GGUF twin `mmproj-BF16.gguf`, `clip.vision.attention.head_count`.
/// The pack itself carries no vision config keys (design doc §5 caveat 1),
/// so this family constant is stated deliberately rather than derived.
pub const QWEN3VL_VISION_HEAD_COUNT: usize = 16;

/// Vision M-RoPE base (`ggml_rope_multi(..., GGML_ROPE_TYPE_VISION, ..., 10000, ...)`
/// in the reference graph).
pub const QWEN3VL_VISION_ROPE_THETA: f32 = 10000.0;

/// LayerNorm epsilon (GGUF `clip.vision.attention.layer_norm_epsilon`).
pub const QWEN3VL_VISION_NORM_EPS: f32 = 1e-6;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Qwen4VisionConfig {
    pub n_blocks: usize,
    pub hidden: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub mlp: usize,
    /// Patch vector length: `in_channels * temporal_patch * patch_size^2`.
    pub patch_dim: usize,
    pub patch_size: usize,
    pub temporal_patch: usize,
    pub in_channels: usize,
    /// Learned position table grid side (48 for the 2304-row table).
    pub pos_side: usize,
    pub spatial_merge: usize,
    /// Merger fc1 in-features: `hidden * spatial_merge^2`.
    pub merger_inner: usize,
    pub out_dim: usize,
    pub eps: f32,
}

impl Qwen4VisionConfig {
    pub fn from_spec(spec: &VisionTowerSpec) -> Result<Self> {
        let n_heads = QWEN3VL_VISION_HEAD_COUNT;
        if spec.hidden_size == 0 || !spec.hidden_size.is_multiple_of(n_heads) {
            bail!(
                "vision hidden {} not divisible by head count {n_heads}",
                spec.hidden_size
            );
        }
        let head_dim = spec.hidden_size / n_heads;
        if !head_dim.is_multiple_of(4) {
            bail!("vision head_dim {head_dim} must be divisible by 4 for vision M-RoPE sections");
        }
        let pos_side = (spec.pos_embed_len as f64).sqrt() as usize;
        if pos_side * pos_side != spec.pos_embed_len {
            bail!(
                "vision pos_embed_len {} is not a square grid",
                spec.pos_embed_len
            );
        }
        let merger_inner = spec.hidden_size * spec.spatial_merge * spec.spatial_merge;
        if merger_inner != spec.merger_inner {
            bail!(
                "vision merger_inner {} != hidden * merge^2 = {merger_inner}",
                spec.merger_inner
            );
        }
        let patch_dim = spec.in_channels * spec.temporal_patch * spec.patch_size * spec.patch_size;
        Ok(Self {
            n_blocks: spec.n_blocks,
            hidden: spec.hidden_size,
            n_heads,
            head_dim,
            mlp: spec.mlp_size,
            patch_dim,
            patch_size: spec.patch_size,
            temporal_patch: spec.temporal_patch,
            in_channels: spec.in_channels,
            pos_side,
            spatial_merge: spec.spatial_merge,
            merger_inner: spec.merger_inner,
            out_dim: spec.out_dim,
            eps: QWEN3VL_VISION_NORM_EPS,
        })
    }
}

/// Permutation into spatial-merge order: `perm[p]` is the natural raster
/// token index (row-major over the patch grid) sitting at permuted row `p`.
/// Order: merge blocks row-major; inside a block, `dy` outer / `dx` inner —
/// the exact sequence the reference's permute/reshape chain produces
/// (verified by index simulation against ggml semantics, design doc §Phase 2).
pub fn merge_permutation(grid_w: usize, grid_h: usize, merge: usize) -> Vec<i32> {
    let mut perm = Vec::with_capacity(grid_w * grid_h);
    for by in 0..grid_h / merge {
        for bx in 0..grid_w / merge {
            for dy in 0..merge {
                for dx in 0..merge {
                    let x = bx * merge + dx;
                    let y = by * merge + dy;
                    perm.push((y * grid_w + x) as i32);
                }
            }
        }
    }
    perm
}

/// Grid coordinates `(pos_x, pos_y)` of each permuted row, in permuted order.
pub fn permuted_grid_coords(grid_w: usize, grid_h: usize, merge: usize) -> (Vec<i32>, Vec<i32>) {
    let mut xs = Vec::with_capacity(grid_w * grid_h);
    let mut ys = Vec::with_capacity(grid_w * grid_h);
    for by in 0..grid_h / merge {
        for bx in 0..grid_w / merge {
            for dy in 0..merge {
                for dx in 0..merge {
                    xs.push((bx * merge + dx) as i32);
                    ys.push((by * merge + dy) as i32);
                }
            }
        }
    }
    (xs, ys)
}

fn upload_bf16_tensor(
    pack: &BasaltContainer,
    name: &str,
    expected_elems: usize,
    stream: &CudaStream,
) -> Result<(DeviceBuf, usize)> {
    let spec = pack
        .vision_tensor(name)
        .ok_or_else(|| anyhow::anyhow!("missing vision tensor '{name}'"))?;
    let bytes = spec.bytes as usize;
    if bytes != expected_elems * 2 {
        bail!(
            "vision tensor '{name}' bytes {bytes} != expected BF16 {}",
            expected_elems * 2
        );
    }
    let mut host = vec![0u8; bytes];
    pack.read_tensor_into(name, &mut host)
        .with_context(|| format!("reading vision tensor '{name}'"))?;
    let mut dev = DeviceBuf::alloc(bytes)?;
    dev.copy_from_host_async(&host, stream)?;
    Ok((dev, bytes))
}

pub struct Qwen4VisionBlockWeights {
    pub norm1_w: DeviceBuf,
    pub norm1_b: DeviceBuf,
    pub qkv_w: DeviceBuf,
    pub qkv_b: DeviceBuf,
    pub proj_w: DeviceBuf,
    pub proj_b: DeviceBuf,
    pub norm2_w: DeviceBuf,
    pub norm2_b: DeviceBuf,
    pub fc1_w: DeviceBuf,
    pub fc1_b: DeviceBuf,
    pub fc2_w: DeviceBuf,
    pub fc2_b: DeviceBuf,
}

pub struct Qwen4VisionWeights {
    pub patch_w: DeviceBuf,
    pub patch_b: DeviceBuf,
    pub pos_embed: DeviceBuf,
    pub blocks: Vec<Qwen4VisionBlockWeights>,
    pub merger_norm_w: DeviceBuf,
    pub merger_norm_b: DeviceBuf,
    pub merger_fc1_w: DeviceBuf,
    pub merger_fc1_b: DeviceBuf,
    pub merger_fc2_w: DeviceBuf,
    pub merger_fc2_b: DeviceBuf,
    /// Total uploaded weight bytes (the full tower is ~893 MB for the real pack).
    pub total_bytes: usize,
}

impl Qwen4VisionWeights {
    /// Upload the full tower from a pack whose loader enumerated a vision
    /// tower (Phase 1). Read-only against the pack file.
    pub fn load(
        pack: &BasaltContainer,
        cfg: &Qwen4VisionConfig,
        stream: &CudaStream,
    ) -> Result<Self> {
        let h = cfg.hidden;
        let mut total = 0usize;
        let mut up = |name: &str, elems: usize| -> Result<DeviceBuf> {
            let (buf, bytes) = upload_bf16_tensor(pack, name, elems, stream)?;
            total += bytes;
            Ok(buf)
        };

        let patch_w = up("model.visual.patch_embed.proj.weight", h * cfg.patch_dim)?;
        let patch_b = up("model.visual.patch_embed.proj.bias", h)?;
        let pos_embed = up(
            "model.visual.pos_embed.weight",
            h * cfg.pos_side * cfg.pos_side,
        )?;

        let mut blocks = Vec::with_capacity(cfg.n_blocks);
        for i in 0..cfg.n_blocks {
            let p = format!("model.visual.blocks.{i}");
            blocks.push(Qwen4VisionBlockWeights {
                norm1_w: up(&format!("{p}.norm1.weight"), h)?,
                norm1_b: up(&format!("{p}.norm1.bias"), h)?,
                qkv_w: up(&format!("{p}.attn.qkv.weight"), 3 * h * h)?,
                qkv_b: up(&format!("{p}.attn.qkv.bias"), 3 * h)?,
                proj_w: up(&format!("{p}.attn.proj.weight"), h * h)?,
                proj_b: up(&format!("{p}.attn.proj.bias"), h)?,
                norm2_w: up(&format!("{p}.norm2.weight"), h)?,
                norm2_b: up(&format!("{p}.norm2.bias"), h)?,
                fc1_w: up(&format!("{p}.mlp.linear_fc1.weight"), cfg.mlp * h)?,
                fc1_b: up(&format!("{p}.mlp.linear_fc1.bias"), cfg.mlp)?,
                fc2_w: up(&format!("{p}.mlp.linear_fc2.weight"), h * cfg.mlp)?,
                fc2_b: up(&format!("{p}.mlp.linear_fc2.bias"), h)?,
            });
        }

        let merger_norm_w = up("model.visual.merger.norm.weight", h)?;
        let merger_norm_b = up("model.visual.merger.norm.bias", h)?;
        let merger_fc1_w = up(
            "model.visual.merger.linear_fc1.weight",
            cfg.merger_inner * cfg.merger_inner,
        )?;
        let merger_fc1_b = up("model.visual.merger.linear_fc1.bias", cfg.merger_inner)?;
        let merger_fc2_w = up(
            "model.visual.merger.linear_fc2.weight",
            cfg.out_dim * cfg.merger_inner,
        )?;
        let merger_fc2_b = up("model.visual.merger.linear_fc2.bias", cfg.out_dim)?;

        stream.sync()?;
        Ok(Self {
            patch_w,
            patch_b,
            pos_embed,
            blocks,
            merger_norm_w,
            merger_norm_b,
            merger_fc1_w,
            merger_fc1_b,
            merger_fc2_w,
            merger_fc2_b,
            total_bytes: total,
        })
    }
}

fn f32_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

fn i32_bytes(v: &[i32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

fn alloc_f32(n: usize) -> Result<DeviceBuf> {
    // No zero-init: every buffer below is fully written by a kernel before
    // any read (residual accumulators are assigned by the patch GEMM first).
    Ok(DeviceBuf::alloc(n * 4)?)
}

/// Maximum patch count retained in persistent `VisionScratch` between calls (`4096` patches =
/// `1024` merged tokens, ~260 MiB VRAM). Oversized max-budget images (up to `16,384` patches,
/// ~1.06 GiB scratch) release their scratch right after `stream.sync()` so VRAM isn't pinned.
const VISION_SCRATCH_RETAIN_MAX_PATCHES: usize = 4096;

#[inline]
pub(crate) fn should_release_vision_scratch(cap_n: usize) -> bool {
    cap_n > VISION_SCRATCH_RETAIN_MAX_PATCHES
}

struct VisionScratch {
    cap_n: usize,
    x: DeviceBuf,
    xp: DeviceBuf,
    perm_dev: DeviceBuf,
    posx_dev: DeviceBuf,
    posy_dev: DeviceBuf,
    normed: DeviceBuf,
    qkv: DeviceBuf,
    attn: DeviceBuf,
    proj: DeviceBuf,
    mlp: DeviceBuf,
    mhid: DeviceBuf,
    patches_dev: DeviceBuf,
}

impl VisionScratch {
    fn alloc(n: usize, cfg: &Qwen4VisionConfig) -> Result<Self> {
        let h = cfg.hidden;
        let m = cfg.spatial_merge;
        let n_merged = n.div_ceil(m * m);
        Ok(Self {
            cap_n: n,
            x: alloc_f32(n * h)?,
            xp: alloc_f32(n * h)?,
            perm_dev: DeviceBuf::alloc(n * 4)?,
            posx_dev: DeviceBuf::alloc(n * 4)?,
            posy_dev: DeviceBuf::alloc(n * 4)?,
            normed: alloc_f32(n * h)?,
            qkv: alloc_f32(n * 3 * h)?,
            attn: alloc_f32(n * h)?,
            proj: alloc_f32(n * h)?,
            mlp: alloc_f32(n * cfg.mlp)?,
            mhid: alloc_f32(n_merged.max(1) * cfg.merger_inner)?,
            patches_dev: alloc_f32(n * cfg.patch_dim)?,
        })
    }
}

pub struct Qwen4VisionTower {
    pub cfg: Qwen4VisionConfig,
    pub weights: Qwen4VisionWeights,
    scratch: parking_lot::Mutex<Option<VisionScratch>>,
}

impl Qwen4VisionTower {
    pub fn new(cfg: Qwen4VisionConfig, weights: Qwen4VisionWeights) -> Result<Self> {
        if weights.blocks.len() != cfg.n_blocks {
            bail!(
                "vision weights carry {} blocks, config expects {}",
                weights.blocks.len(),
                cfg.n_blocks
            );
        }
        Ok(Self {
            cfg,
            weights,
            scratch: parking_lot::Mutex::new(None),
        })
    }

    /// Number of merged (LLM-side) tokens for a `grid_w` x `grid_h` patch grid.
    pub fn merged_tokens(&self, grid_w: usize, grid_h: usize) -> usize {
        let m = self.cfg.spatial_merge;
        (grid_w / m) * (grid_h / m)
    }

    /// Forward pass. `patches` is a device buffer of
    /// `grid_w * grid_h * patch_dim` F32 values in the boundary layout
    /// documented at the top of this module. Returns a device buffer of
    /// `merged_tokens * out_dim` F32 image embeddings.
    pub fn forward(
        &self,
        patches: &DeviceBuf,
        grid_w: usize,
        grid_h: usize,
        stream: &CudaStream,
    ) -> Result<DeviceBuf> {
        let mut guard = self.scratch.lock();
        let n = grid_w * grid_h;
        let need_realloc = guard.as_ref().map(|s| s.cap_n < n).unwrap_or(true);
        if need_realloc {
            *guard = Some(VisionScratch::alloc(n.max(256), &self.cfg)?);
        }
        let scr = guard.as_mut().unwrap();
        self.forward_with_scratch(patches, grid_w, grid_h, scr, stream)
    }

    fn forward_with_scratch(
        &self,
        patches: &DeviceBuf,
        grid_w: usize,
        grid_h: usize,
        scr: &mut VisionScratch,
        stream: &CudaStream,
    ) -> Result<DeviceBuf> {
        let cfg = &self.cfg;
        let w = &self.weights;
        let m = cfg.spatial_merge;
        if grid_w == 0 || grid_h == 0 || !grid_w.is_multiple_of(m) || !grid_h.is_multiple_of(m) {
            bail!("vision grid {grid_w}x{grid_h} must be non-zero and divisible by merge {m}");
        }
        let n = grid_w * grid_h;
        let need = n * cfg.patch_dim * 4;
        if patches.bytes() < need {
            bail!("patches buffer {} bytes < required {need}", patches.bytes());
        }
        let h = cfg.hidden;
        let st = stream.raw();
        let rows = n as i32;
        let hd = h as i32;

        // -- Patch embedding (GEMM) + bias, natural raster order.
        check(unsafe {
            ffi::barbatos_bf16_gemm_f32(
                w.patch_w.as_ptr() as *const u16,
                patches.as_ptr() as *const f32,
                scr.x.as_mut_ptr() as *mut f32,
                rows,
                hd,
                cfg.patch_dim as i32,
                st,
            )
        })?;
        check(unsafe {
            ffi::barbatos_vit_add_bias_bf16_f32(
                scr.x.as_mut_ptr() as *mut f32,
                w.patch_b.as_ptr() as *const u16,
                rows,
                hd,
                st,
            )
        })?;

        // -- Permute into spatial-merge order.
        let perm = merge_permutation(grid_w, grid_h, m);
        let (pos_x, pos_y) = permuted_grid_coords(grid_w, grid_h, m);
        scr.perm_dev
            .copy_from_host_async(i32_bytes(&perm), stream)?;
        scr.posx_dev
            .copy_from_host_async(i32_bytes(&pos_x), stream)?;
        scr.posy_dev
            .copy_from_host_async(i32_bytes(&pos_y), stream)?;
        check(unsafe {
            ffi::barbatos_vit_permute_rows_f32(
                scr.x.as_ptr() as *const f32,
                scr.xp.as_mut_ptr() as *mut f32,
                scr.perm_dev.as_ptr() as *const i32,
                rows,
                hd,
                st,
            )
        })?;
        // Subsequent layers operate on `scr.xp` as the active residual buffer.
        let x = &mut scr.xp;

        // -- Learned position embedding (bilinear, align corners).
        check(unsafe {
            ffi::barbatos_vit_pos_embed_add_bf16(
                x.as_mut_ptr() as *mut f32,
                w.pos_embed.as_ptr() as *const u16,
                scr.posx_dev.as_ptr() as *const i32,
                scr.posy_dev.as_ptr() as *const i32,
                rows,
                hd,
                cfg.pos_side as i32,
                grid_w as i32,
                grid_h as i32,
                st,
            )
        })?;

        // -- Transformer blocks (reusing pre-allocated scratch — zero per-image cudaMalloc!).
        let normed = &mut scr.normed;
        let qkv = &mut scr.qkv;
        let attn = &mut scr.attn;
        let proj = &mut scr.proj;
        let mlp = &mut scr.mlp;
        let posx_dev = &scr.posx_dev;
        let posy_dev = &scr.posy_dev;
        let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        for blk in &w.blocks {
            // Attention sub-block.
            check(unsafe {
                ffi::barbatos_vit_layernorm_f32(
                    x.as_ptr() as *const f32,
                    blk.norm1_w.as_ptr() as *const u16,
                    blk.norm1_b.as_ptr() as *const u16,
                    normed.as_mut_ptr() as *mut f32,
                    rows,
                    hd,
                    cfg.eps,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_bf16_gemm_f32(
                    blk.qkv_w.as_ptr() as *const u16,
                    normed.as_ptr() as *const f32,
                    qkv.as_mut_ptr() as *mut f32,
                    rows,
                    3 * hd,
                    hd,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_vit_add_bias_bf16_f32(
                    qkv.as_mut_ptr() as *mut f32,
                    blk.qkv_b.as_ptr() as *const u16,
                    rows,
                    3 * hd,
                    st,
                )
            })?;
            for slice_offset in [0i32, hd] {
                check(unsafe {
                    ffi::barbatos_vit_rope_f32(
                        qkv.as_mut_ptr() as *mut f32,
                        slice_offset,
                        3 * hd,
                        rows,
                        cfg.n_heads as i32,
                        cfg.head_dim as i32,
                        posx_dev.as_ptr() as *const i32,
                        posy_dev.as_ptr() as *const i32,
                        QWEN3VL_VISION_ROPE_THETA,
                        st,
                    )
                })?;
            }
            check(unsafe {
                ffi::barbatos_vit_sdpa_f32(
                    qkv.as_ptr() as *const f32,
                    attn.as_mut_ptr() as *mut f32,
                    rows,
                    hd,
                    cfg.n_heads as i32,
                    scale,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_bf16_gemm_f32(
                    blk.proj_w.as_ptr() as *const u16,
                    attn.as_ptr() as *const f32,
                    proj.as_mut_ptr() as *mut f32,
                    rows,
                    hd,
                    hd,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_vit_add_bias_bf16_f32(
                    proj.as_mut_ptr() as *mut f32,
                    blk.proj_b.as_ptr() as *const u16,
                    rows,
                    hd,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_cuda_vec_add_f32(
                    x.as_ptr() as *const f32,
                    proj.as_ptr() as *const f32,
                    x.as_mut_ptr() as *mut f32,
                    (n * h) as i32,
                    st,
                )
            })?;

            // MLP sub-block.
            check(unsafe {
                ffi::barbatos_vit_layernorm_f32(
                    x.as_ptr() as *const f32,
                    blk.norm2_w.as_ptr() as *const u16,
                    blk.norm2_b.as_ptr() as *const u16,
                    normed.as_mut_ptr() as *mut f32,
                    rows,
                    hd,
                    cfg.eps,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_bf16_gemm_f32(
                    blk.fc1_w.as_ptr() as *const u16,
                    normed.as_ptr() as *const f32,
                    mlp.as_mut_ptr() as *mut f32,
                    rows,
                    cfg.mlp as i32,
                    hd,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_vit_add_bias_bf16_f32(
                    mlp.as_mut_ptr() as *mut f32,
                    blk.fc1_b.as_ptr() as *const u16,
                    rows,
                    cfg.mlp as i32,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_vit_gelu_tanh_f32(
                    mlp.as_ptr() as *const f32,
                    mlp.as_mut_ptr() as *mut f32,
                    (n * cfg.mlp) as i32,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_bf16_gemm_f32(
                    blk.fc2_w.as_ptr() as *const u16,
                    mlp.as_ptr() as *const f32,
                    proj.as_mut_ptr() as *mut f32,
                    rows,
                    hd,
                    cfg.mlp as i32,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_vit_add_bias_bf16_f32(
                    proj.as_mut_ptr() as *mut f32,
                    blk.fc2_b.as_ptr() as *const u16,
                    rows,
                    hd,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_cuda_vec_add_f32(
                    x.as_ptr() as *const f32,
                    proj.as_ptr() as *const f32,
                    x.as_mut_ptr() as *mut f32,
                    (n * h) as i32,
                    st,
                )
            })?;
        }

        // -- Merger: per-token norm, 2x2 group concat (a reinterpretation of
        // the permuted buffer), fc1 + GELU, fc2.
        check(unsafe {
            ffi::barbatos_vit_layernorm_f32(
                x.as_ptr() as *const f32,
                w.merger_norm_w.as_ptr() as *const u16,
                w.merger_norm_b.as_ptr() as *const u16,
                normed.as_mut_ptr() as *mut f32,
                rows,
                hd,
                cfg.eps,
                st,
            )
        })?;
        let n_merged = self.merged_tokens(grid_w, grid_h);
        let mhid = &mut scr.mhid;
        check(unsafe {
            ffi::barbatos_bf16_gemm_f32(
                w.merger_fc1_w.as_ptr() as *const u16,
                normed.as_ptr() as *const f32,
                mhid.as_mut_ptr() as *mut f32,
                n_merged as i32,
                cfg.merger_inner as i32,
                cfg.merger_inner as i32,
                st,
            )
        })?;
        check(unsafe {
            ffi::barbatos_vit_add_bias_bf16_f32(
                mhid.as_mut_ptr() as *mut f32,
                w.merger_fc1_b.as_ptr() as *const u16,
                n_merged as i32,
                cfg.merger_inner as i32,
                st,
            )
        })?;
        check(unsafe {
            ffi::barbatos_vit_gelu_tanh_f32(
                mhid.as_ptr() as *const f32,
                mhid.as_mut_ptr() as *mut f32,
                (n_merged * cfg.merger_inner) as i32,
                st,
            )
        })?;
        let mut out = alloc_f32(n_merged * cfg.out_dim)?;
        check(unsafe {
            ffi::barbatos_bf16_gemm_f32(
                w.merger_fc2_w.as_ptr() as *const u16,
                mhid.as_ptr() as *const f32,
                out.as_mut_ptr() as *mut f32,
                n_merged as i32,
                cfg.out_dim as i32,
                cfg.merger_inner as i32,
                st,
            )
        })?;
        check(unsafe {
            ffi::barbatos_vit_add_bias_bf16_f32(
                out.as_mut_ptr() as *mut f32,
                w.merger_fc2_b.as_ptr() as *const u16,
                n_merged as i32,
                cfg.out_dim as i32,
                st,
            )
        })?;
        Ok(out)
    }

    /// Host convenience wrapper: upload patches, run, download embeddings.
    pub fn forward_host(
        &self,
        patches: &[f32],
        grid_w: usize,
        grid_h: usize,
        stream: &CudaStream,
    ) -> Result<Vec<f32>> {
        let n = grid_w * grid_h;
        if patches.len() != n * self.cfg.patch_dim {
            bail!(
                "patches len {} != grid tokens {} * patch_dim {}",
                patches.len(),
                n,
                self.cfg.patch_dim
            );
        }
        let mut guard = self.scratch.lock();
        let need_realloc = guard.as_ref().map(|s| s.cap_n < n).unwrap_or(true);
        if need_realloc {
            *guard = Some(VisionScratch::alloc(n.max(256), &self.cfg)?);
        }
        let scr = guard.as_mut().unwrap();
        scr.patches_dev
            .copy_from_host_async(f32_bytes(patches), stream)?;
        // Borrow `patches_dev` out via raw ptr? Avoid double-borrow cleanly by passing a small slice view or splitting struct:
        let out = {
            let patches_ptr = scr.patches_dev.as_ptr();
            let patches_bytes = scr.patches_dev.bytes();
            // `forward_with_scratch` never touches `scr.patches_dev`
            let mut tmp_patch = DeviceBuf::alloc(0)?;
            let _ = (patches_ptr, patches_bytes, &mut tmp_patch);
            drop(tmp_patch);
            // Reuse `patches_dev` safely by temporarily swapping it out of `scr`
            let dev = std::mem::replace(&mut scr.patches_dev, DeviceBuf::alloc(0)?);
            let res = self.forward_with_scratch(&dev, grid_w, grid_h, scr, stream);
            scr.patches_dev = dev;
            res?
        };
        let mut host = vec![0f32; self.merged_tokens(grid_w, grid_h) * self.cfg.out_dim];
        let bytes: &mut [u8] = unsafe {
            std::slice::from_raw_parts_mut(
                host.as_mut_ptr() as *mut u8,
                std::mem::size_of_val(&host[..]),
            )
        };
        out.copy_to_host_async(bytes, stream)?;
        stream.sync()?;
        if guard
            .as_ref()
            .is_some_and(|s| should_release_vision_scratch(s.cap_n))
        {
            *guard = None;
        }
        Ok(host)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn real_spec() -> VisionTowerSpec {
        VisionTowerSpec {
            section: "vision/mmproj".to_string(),
            file_offset: 0,
            section_bytes: 893_575_168,
            tensor_count: 333,
            n_blocks: 27,
            hidden_size: 1152,
            mlp_size: 4304,
            patch_size: 16,
            temporal_patch: 2,
            in_channels: 3,
            pos_embed_len: 2304,
            spatial_merge: 2,
            merger_inner: 4608,
            out_dim: 2048,
            dtype_name: "BF16".to_string(),
        }
    }

    #[test]
    fn config_from_real_spec() {
        let cfg = Qwen4VisionConfig::from_spec(&real_spec()).expect("config");
        assert_eq!(cfg.n_blocks, 27);
        assert_eq!(cfg.head_dim, 72);
        assert_eq!(cfg.patch_dim, 3 * 2 * 16 * 16);
        assert_eq!(cfg.pos_side, 48);
        assert_eq!(cfg.merger_inner, 4608);
        assert_eq!(cfg.out_dim, 2048);
    }

    #[test]
    fn config_rejects_inconsistent_spec() {
        let mut spec = real_spec();
        spec.merger_inner = 4096;
        assert!(Qwen4VisionConfig::from_spec(&spec).is_err());
        let mut spec = real_spec();
        spec.pos_embed_len = 2300;
        assert!(Qwen4VisionConfig::from_spec(&spec).is_err());
    }

    #[test]
    fn merge_permutation_groups_2x2_blocks() {
        // Matches the ggml permute/reshape simulation of the reference graph:
        // blocks row-major; inside a block (dx, dy) = (0,0), (1,0), (0,1), (1,1).
        let perm = merge_permutation(4, 4, 2);
        assert_eq!(
            perm,
            vec![0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15]
        );
        let (xs, ys) = permuted_grid_coords(4, 4, 2);
        assert_eq!(xs, vec![0, 1, 0, 1, 2, 3, 2, 3, 0, 1, 0, 1, 2, 3, 2, 3]);
        assert_eq!(ys, vec![0, 0, 1, 1, 0, 0, 1, 1, 2, 2, 3, 3, 2, 2, 3, 3]);
        // Every natural token appears exactly once.
        let mut sorted = perm.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..16).collect::<Vec<i32>>());
    }

    // ---- GPU tests (skipped when no CUDA device is available) ----

    fn f32_to_bf16(v: f32) -> u16 {
        let bits = v.to_bits();
        ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
    }

    struct Lcg(u64);
    impl Lcg {
        fn next_f32(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let v = ((self.0 >> 33) as u32) as f32 / (u32::MAX as f32);
            v * 0.4 - 0.2
        }
    }

    fn dev_bf16(rng: &mut Lcg, elems: usize, stream: &CudaStream) -> DeviceBuf {
        let host: Vec<u8> = (0..elems)
            .flat_map(|_| f32_to_bf16(rng.next_f32()).to_le_bytes())
            .collect();
        let mut buf = DeviceBuf::alloc(elems * 2).expect("alloc bf16");
        buf.copy_from_host_async(&host, stream)
            .expect("upload bf16");
        buf
    }

    fn dev_bf16_const(elems: usize, v: f32, stream: &CudaStream) -> DeviceBuf {
        let host: Vec<u8> = (0..elems)
            .flat_map(|_| f32_to_bf16(v).to_le_bytes())
            .collect();
        let mut buf = DeviceBuf::alloc(elems * 2).expect("alloc bf16 const");
        buf.copy_from_host_async(&host, stream)
            .expect("upload bf16 const");
        buf
    }

    fn tiny_config() -> Qwen4VisionConfig {
        // Dims chosen as multiples of 32/64 where the shared BF16 GEMM's
        // tiled paths require them; the patch GEMM (in_dim 12) exercises the
        // generic vector path.
        Qwen4VisionConfig {
            n_blocks: 2,
            hidden: 64,
            n_heads: 4,
            head_dim: 16,
            mlp: 128,
            patch_dim: 3 * 2 * 2,
            patch_size: 2,
            temporal_patch: 1,
            in_channels: 3,
            pos_side: 4,
            spatial_merge: 2,
            merger_inner: 64 * 4,
            out_dim: 32,
            eps: QWEN3VL_VISION_NORM_EPS,
        }
    }

    fn tiny_weights(cfg: &Qwen4VisionConfig, stream: &CudaStream) -> Qwen4VisionWeights {
        let mut rng = Lcg(0x5eed_2026_1208);
        let h = cfg.hidden;
        let mut blocks = Vec::new();
        for _ in 0..cfg.n_blocks {
            blocks.push(Qwen4VisionBlockWeights {
                norm1_w: dev_bf16_const(h, 1.0, stream),
                norm1_b: dev_bf16(&mut rng, h, stream),
                qkv_w: dev_bf16(&mut rng, 3 * h * h, stream),
                qkv_b: dev_bf16(&mut rng, 3 * h, stream),
                proj_w: dev_bf16(&mut rng, h * h, stream),
                proj_b: dev_bf16(&mut rng, h, stream),
                norm2_w: dev_bf16_const(h, 1.0, stream),
                norm2_b: dev_bf16(&mut rng, h, stream),
                fc1_w: dev_bf16(&mut rng, cfg.mlp * h, stream),
                fc1_b: dev_bf16(&mut rng, cfg.mlp, stream),
                fc2_w: dev_bf16(&mut rng, h * cfg.mlp, stream),
                fc2_b: dev_bf16(&mut rng, h, stream),
            });
        }
        Qwen4VisionWeights {
            patch_w: dev_bf16(&mut rng, h * cfg.patch_dim, stream),
            patch_b: dev_bf16(&mut rng, h, stream),
            pos_embed: dev_bf16(&mut rng, h * cfg.pos_side * cfg.pos_side, stream),
            blocks,
            merger_norm_w: dev_bf16_const(h, 1.0, stream),
            merger_norm_b: dev_bf16(&mut rng, h, stream),
            merger_fc1_w: dev_bf16(&mut rng, cfg.merger_inner * cfg.merger_inner, stream),
            merger_fc1_b: dev_bf16(&mut rng, cfg.merger_inner, stream),
            merger_fc2_w: dev_bf16(&mut rng, cfg.out_dim * cfg.merger_inner, stream),
            merger_fc2_b: dev_bf16(&mut rng, cfg.out_dim, stream),
            total_bytes: 0,
        }
    }

    #[test]
    fn tiny_tower_forward_shape_and_determinism() {
        let Ok(stream) = CudaStream::new() else {
            return;
        };
        let cfg = tiny_config();
        let tower = Qwen4VisionTower::new(cfg, tiny_weights(&cfg, &stream)).expect("tower");
        // 8x8 patch grid -> 64 tokens -> 16 merged tokens of width 32.
        // The 8-wide grid against a 4-side pos table also exercises the
        // bilinear position interpolation (upsampling path).
        let mut rng = Lcg(42);
        let patches: Vec<f32> = (0..64 * cfg.patch_dim).map(|_| rng.next_f32()).collect();
        let out1 = tower
            .forward_host(&patches, 8, 8, &stream)
            .expect("forward 1");
        assert_eq!(out1.len(), 16 * cfg.out_dim);
        assert!(
            out1.iter().all(|v| v.is_finite()),
            "non-finite output: {out1:?}"
        );
        assert!(out1.iter().any(|v| *v != 0.0), "degenerate all-zero output");
        let out2 = tower
            .forward_host(&patches, 8, 8, &stream)
            .expect("forward 2");
        assert_eq!(out1, out2, "forward must be deterministic");
    }

    #[test]
    fn load_live_pack_tower_weights() {
        let Ok(live_pack) = std::env::var("BARBATOS_TEST_VISION_PACK") else {
            return;
        };
        if !std::path::Path::new(&live_pack).exists() {
            return;
        }
        let Ok(stream) = CudaStream::new() else {
            return;
        };
        let pack = BasaltContainer::open(&live_pack).expect("open live pack");
        let spec = pack.vision_tower().expect("vision tower spec").clone();
        let cfg = Qwen4VisionConfig::from_spec(&spec).expect("config");
        let weights = Qwen4VisionWeights::load(&pack, &cfg, &stream).expect("upload tower weights");
        assert_eq!(weights.blocks.len(), 27);
        // Sum of the 333 BF16 tensor byte sizes (design doc §1).
        assert_eq!(weights.total_bytes, 893_142_496);

        // Optional smoke forward on a 2x2 patch grid (1 merged token):
        // gated separately because it allocates tower activations.
        if std::env::var("BARBATOS_TEST_VISION_FWD").is_ok() {
            let tower = Qwen4VisionTower::new(cfg, weights).expect("tower");
            let patches = vec![0.05f32; 4 * cfg.patch_dim];
            let out = tower
                .forward_host(&patches, 2, 2, &stream)
                .expect("real tower forward");
            assert_eq!(out.len(), cfg.out_dim);
            assert!(
                out.iter().all(|v| v.is_finite()),
                "non-finite real-tower output"
            );
        }
    }

    #[test]
    fn vit_sdpa_fa2_matches_cpu_fp64_reference() {
        let Ok(stream) = CudaStream::new() else {
            return;
        };
        // Cover both D_PAD=80 (head_dim <= 80, including Qwen3-VL head_dim=72)
        // and D_PAD=128 (head_dim=96, 128), plus partial/multi-tile row counts.
        let cases: &[(usize, usize, usize)] = &[
            (1, 2, 72),
            (17, 4, 72),
            (64, 4, 72),
            (131, 4, 72),
            (70, 2, 96),
            (67, 2, 128),
        ];
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_f32 = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((seed >> 33) as u32) as f32 / (u32::MAX as f32 * 0.5);
            (u - 1.0) * 1.5
        };

        for &(rows, n_heads, head_dim) in cases {
            let hidden = n_heads * head_dim;
            let scale = 1.0f32 / (head_dim as f32).sqrt();
            let qkv: Vec<f32> = (0..rows * 3 * hidden).map(|_| next_f32()).collect();

            // CPU FP64 exact reference.
            let mut ref_out = vec![0.0f32; rows * hidden];
            for h in 0..n_heads {
                let hoff = h * head_dim;
                for r in 0..rows {
                    let mut scores = vec![0.0f64; rows];
                    let mut mmax = f64::NEG_INFINITY;
                    for s in 0..rows {
                        let mut dot = 0.0f64;
                        for d in 0..head_dim {
                            let qv = qkv[r * 3 * hidden + hoff + d] as f64;
                            let kv = qkv[s * 3 * hidden + hidden + hoff + d] as f64;
                            dot += qv * kv;
                        }
                        let sc = dot * (scale as f64);
                        scores[s] = sc;
                        if sc > mmax {
                            mmax = sc;
                        }
                    }
                    let mut denom = 0.0f64;
                    for sc in &mut scores {
                        *sc = (*sc - mmax).exp();
                        denom += *sc;
                    }
                    for d in 0..head_dim {
                        let mut acc = 0.0f64;
                        for s in 0..rows {
                            let vv = qkv[s * 3 * hidden + 2 * hidden + hoff + d] as f64;
                            acc += (scores[s] / denom) * vv;
                        }
                        ref_out[r * hidden + hoff + d] = acc as f32;
                    }
                }
            }

            // GPU FlashAttention-2 BF16 kernel.
            let mut qkv_dev = DeviceBuf::alloc(qkv.len() * 4).unwrap();
            let qkv_bytes =
                unsafe { std::slice::from_raw_parts(qkv.as_ptr() as *const u8, qkv.len() * 4) };
            qkv_dev.copy_from_host_async(qkv_bytes, &stream).unwrap();
            let mut out_dev = DeviceBuf::alloc(rows * hidden * 4).unwrap();
            check(unsafe {
                ffi::barbatos_vit_sdpa_f32(
                    qkv_dev.as_ptr() as *const f32,
                    out_dev.as_mut_ptr() as *mut f32,
                    rows as i32,
                    hidden as i32,
                    n_heads as i32,
                    scale,
                    stream.raw(),
                )
            })
            .unwrap();
            let mut gpu_out = vec![0.0f32; rows * hidden];
            let out_bytes = unsafe {
                std::slice::from_raw_parts_mut(gpu_out.as_mut_ptr() as *mut u8, gpu_out.len() * 4)
            };
            out_dev.copy_to_host_async(out_bytes, &stream).unwrap();
            stream.sync().unwrap();

            let mut max_abs = 0.0f32;
            let mut dot = 0.0f64;
            let mut nr = 0.0f64;
            let mut ng = 0.0f64;
            for (&a, &b) in ref_out.iter().zip(gpu_out.iter()) {
                assert!(
                    b.is_finite(),
                    "non-finite output for case ({rows},{n_heads},{head_dim})"
                );
                max_abs = max_abs.max((a - b).abs());
                dot += (a as f64) * (b as f64);
                nr += (a as f64) * (a as f64);
                ng += (b as f64) * (b as f64);
            }
            let cos = dot / (nr.sqrt() * ng.sqrt() + 1e-30);
            eprintln!("SDPA case ({rows}x{n_heads}x{head_dim}): cos={cos:.6} max_abs={max_abs:.6}");
            assert!(
                cos > 0.9999,
                "cosine too low ({cos}) for ({rows},{n_heads},{head_dim})"
            );
            assert!(
                max_abs < 0.02,
                "max_abs too high ({max_abs}) for ({rows},{n_heads},{head_dim})"
            );
        }
    }

    #[test]
    fn bf16_mma_gemm_mod16_k_matches_cpu_reference() {
        // Regression test for Qwen3-VL ViT fc2 (in_dim=4304, which is 16 mod 32).
        let Ok(stream) = CudaStream::new() else {
            return;
        };
        let rows = 70usize;
        let out_dim = 128usize;
        let in_dim = 4304usize;
        let mut seed: u64 = 0x1234_5678_9ABC_DEF0;
        let mut next_bf16 = || -> u16 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let f = (((seed >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 0.1;
            ((f.to_bits() + 0x7fff) >> 16) as u16
        };
        let w_bf16: Vec<u16> = (0..out_dim * in_dim).map(|_| next_bf16()).collect();
        let x_bf16: Vec<u16> = (0..rows * in_dim).map(|_| next_bf16()).collect();
        let x_f32: Vec<f32> = x_bf16
            .iter()
            .map(|&u| f32::from_bits((u as u32) << 16))
            .collect();

        let mut w_dev = DeviceBuf::alloc(w_bf16.len() * 2).unwrap();
        let mut x_dev = DeviceBuf::alloc(x_f32.len() * 4).unwrap();
        let mut o_dev = DeviceBuf::alloc(rows * out_dim * 4).unwrap();
        w_dev
            .copy_from_host_async(
                unsafe {
                    std::slice::from_raw_parts(w_bf16.as_ptr() as *const u8, w_bf16.len() * 2)
                },
                &stream,
            )
            .unwrap();
        x_dev
            .copy_from_host_async(
                unsafe { std::slice::from_raw_parts(x_f32.as_ptr() as *const u8, x_f32.len() * 4) },
                &stream,
            )
            .unwrap();
        check(unsafe {
            ffi::barbatos_bf16_gemm_f32(
                w_dev.as_ptr() as *const u16,
                x_dev.as_ptr() as *const f32,
                o_dev.as_mut_ptr() as *mut f32,
                rows as i32,
                out_dim as i32,
                in_dim as i32,
                stream.raw(),
            )
        })
        .unwrap();
        let mut gpu = vec![0.0f32; rows * out_dim];
        o_dev
            .copy_to_host_async(
                unsafe {
                    std::slice::from_raw_parts_mut(gpu.as_mut_ptr() as *mut u8, gpu.len() * 4)
                },
                &stream,
            )
            .unwrap();
        stream.sync().unwrap();

        let mut max_abs = 0.0f32;
        for r in [0, 31, 32, 63, 69] {
            for m in [0, 31, 63, 64, 127] {
                let mut acc = 0.0f64;
                for k in 0..in_dim {
                    let wf = f32::from_bits((w_bf16[m * in_dim + k] as u32) << 16) as f64;
                    let xf = x_f32[r * in_dim + k] as f64;
                    acc += wf * xf;
                }
                let diff = (acc as f32 - gpu[r * out_dim + m]).abs();
                max_abs = max_abs.max(diff);
            }
        }
        eprintln!("BF16 MMA GEMM (70x128x4304): max_abs={max_abs:.6}");
        assert!(max_abs < 1e-3, "max_abs too high: {max_abs}");
    }
}
