//! Muse Glimmer DFlash-2 drafter: `cuda/include/barbatos_glimmer_dflash2.h`.
//!
//! The descriptor structs mirror the C header field for field. Both the C++ and the Rust drafter
//! read them, so change the header and this file together.

use std::ffi::c_void;

/// Decoder layers in the drafter.
pub const GDF_LAYERS: usize = 5;

/// NVFP4 matrix in 36-byte blocks (4 UE4M3 scales, then 64 E2M1 codes) and its global scale.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GdfMatrix {
    pub data: *const u8,
    pub scale: f32,
}

/// The same weight in the native cuBLASLt NVFP4 layout. Null when cuBLASLt is off.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GdfLtMatrix {
    pub codes: *const u8,
    pub scales: *const u8,
}

impl GdfLtMatrix {
    pub fn null() -> Self {
        Self {
            codes: std::ptr::null(),
            scales: std::ptr::null(),
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GdfLayer {
    pub q: GdfMatrix,
    pub k: GdfMatrix,
    pub v: GdfMatrix,
    pub o: GdfMatrix,
    pub gate: GdfMatrix,
    pub up: GdfMatrix,
    pub down: GdfMatrix,
    pub q_lt: GdfLtMatrix,
    pub k_lt: GdfLtMatrix,
    pub v_lt: GdfLtMatrix,
    pub o_lt: GdfLtMatrix,
    pub gate_lt: GdfLtMatrix,
    pub up_lt: GdfLtMatrix,
    pub down_lt: GdfLtMatrix,
    pub input_norm: *const f32,
    pub post_norm: *const f32,
    pub qn: *const f32,
    pub kn: *const f32,
    /// Per side (attention, MLP): `[pre/post][current/previous][H]`.
    pub base: [*const f32; 2],
    /// Per side: BF16 `[1664, H]`.
    pub projection: [*const u16; 2],
    /// BF16 `[slots][ring_cap][1024]` context rings.
    pub keys: *mut u16,
    pub values: *mut u16,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GdfDescriptor {
    pub fc: GdfMatrix,
    pub embedding: GdfMatrix,
    pub head: GdfMatrix,
    pub fc_lt: GdfLtMatrix,
    pub head_lt: GdfLtMatrix,
    /// `BarbatosGlimmerLtCtx*`
    pub lt_ctx: *mut c_void,
    pub lt: i32,
    pub hidden_norm: *const f32,
    pub norm: *const f32,
    pub layers: [GdfLayer; GDF_LAYERS],
    pub selector: *const u16,
    pub pred: *const u16,
    pub succ: *const u16,
    pub anchors: *const i32,
    pub positions: *const i32,
    /// Null means lane `b` uses slot `b`.
    pub slot_ids: *const i32,
    pub ids: *mut i32,
    pub workspace: *mut f32,
    /// 1: dense NVFP4 GEMM, 0: scalar fallback.
    pub fast: i32,
    pub ring_cap: i32,
}

extern "C" {
    /// Workspace size for `batch` lanes, or 0 when `batch` is outside `1..=32`.
    pub fn barbatos_glimmer_df2_workspace_bytes(batch: i32) -> usize;

    /// Runs the 5-layer block diffusion forward and writes `b * k` draft tokens to `ids`.
    ///
    /// # Safety
    /// `d` must point to a `GdfDescriptor` whose device pointers match the header's shapes.
    pub fn barbatos_glimmer_df2_forward(
        d: *const c_void,
        b: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;

    /// Commits `n <= 512` tap rows to one slot at positions `pos0..pos0 + n`.
    ///
    /// # Safety
    /// As for `barbatos_glimmer_df2_forward`; `taps` must cover `n` strided rows.
    pub fn barbatos_glimmer_df2_commit_slot(
        d: *const c_void,
        n: i32,
        taps: *const f32,
        token_stride: i32,
        tap_stride: i32,
        slot: i32,
        pos0: i32,
        stream: *mut c_void,
    ) -> i32;

    /// Commits tap rows `src_rows[0..n]` to `pairs[r] = {slot, position}`.
    ///
    /// # Safety
    /// As for `barbatos_glimmer_df2_commit_slot`; ring cells in `pairs` must be unique.
    pub fn barbatos_glimmer_df2_commit_indexed(
        d: *const c_void,
        n: i32,
        taps: *const f32,
        token_stride: i32,
        tap_stride: i32,
        src_rows: *const i32,
        pairs: *const i32,
        stream: *mut c_void,
    ) -> i32;

    /// Zeroes ring cells for positions `lo_pos..hi_pos` of one slot.
    ///
    /// # Safety
    /// As for `barbatos_glimmer_df2_forward`.
    pub fn barbatos_glimmer_df2_clear_cells(
        d: *const c_void,
        slot: i32,
        lo_pos: i32,
        hi_pos: i32,
        stream: *mut c_void,
    ) -> i32;
}
