//! Routing and thin launch dispatch for the opt-in 32-row Qwen4 verify kernels.
//!
//! Routing is pure and unit-tested so the Linux-only `verify32` entry points can
//! never be selected on other targets or for unsupported shapes. The launch
//! helpers keep the kernel arguments identical to the legacy <=24-row paths.

use std::ffi::c_void;

use anyhow::Result;
use barbatos_cuda_sys::{check, ffi, CudaStream};

use crate::qwen4_weights::Qwen4HcWeights;

use super::scratch::Qwen4Scratch;
use super::verify_fast::Paths;
use super::{QWEN4_MAX_BATCH_DECODE, QWEN4_MAX_BATCH_DECODE_128};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum VerifyRoute {
    Legacy24,
    SinglePass32,
    Batch64,
}

#[inline]
fn verify32_even_rows(rows: usize) -> bool {
    (26..=32).contains(&rows) && (rows & 1) == 0
}

#[inline]
fn verify32_odd_rows(rows: usize) -> bool {
    (QWEN4_MAX_BATCH_DECODE + 1..=31).contains(&rows) && (rows & 1) == 1
}

#[inline]
fn verify32_rows(rows: usize) -> bool {
    (QWEN4_MAX_BATCH_DECODE + 1..=32).contains(&rows)
}

#[inline]
fn verify64_rows(decode64: bool, rows: usize) -> bool {
    decode64 && (QWEN4_MAX_BATCH_DECODE + 1..=QWEN4_MAX_BATCH_DECODE_128).contains(&rows)
}

/// HC multi-row projection: Linux pure-decode rows 25..=128 use the batch64 kernel when
/// `decode64` is active. Even rows 26..=32 use the verify32 single-pass route; odd rows
/// {25, 27, 29, 31} route to batch64 because `barbatos_qwen4_hc_verify32_f32` rejects odd rows.
pub(super) fn hc_route(on_linux: bool, decode64: bool, rows: usize) -> VerifyRoute {
    if on_linux && (verify64_rows(decode64, rows) || verify32_odd_rows(rows)) {
        VerifyRoute::Batch64
    } else if on_linux && verify32_even_rows(rows) {
        VerifyRoute::SinglePass32
    } else {
        VerifyRoute::Legacy24
    }
}

/// Fused Q6 projection: Linux, enabled by `Paths`, aligned input, at least 200 tiles.
/// Odd rows {25, 27, 29, 31} route to batch64 because `barbatos_qwen4_gemm_q6_verify32_f32`
/// rejects odd rows.
pub(super) fn gemm_q6_route(
    on_linux: bool,
    fast_gemm: bool,
    decode64: bool,
    rows: usize,
    h_dim: usize,
    gemm_tiles: i32,
) -> VerifyRoute {
    if on_linux && fast_gemm && (h_dim & 127) == 0 && gemm_tiles >= 200 {
        if verify64_rows(decode64, rows) || verify32_odd_rows(rows) {
            VerifyRoute::Batch64
        } else if verify32_even_rows(rows) {
            VerifyRoute::SinglePass32
        } else {
            VerifyRoute::Legacy24
        }
    } else {
        VerifyRoute::Legacy24
    }
}

/// Shared expert: the verify32/batch64 kernels only support width 2048 and FF width 512.
/// Odd rows {25, 27, 29, 31} route to batch64 because `barbatos_qwen4_shexp_verify32_f32`
/// rejects odd rows.
pub(super) fn shexp_route(
    on_linux: bool,
    fast_shared: bool,
    decode64: bool,
    rows: usize,
    h_dim: usize,
    n_ff_shared: usize,
) -> VerifyRoute {
    if on_linux && fast_shared && h_dim == 2048 && n_ff_shared == 512 {
        if verify64_rows(decode64, rows) || verify32_odd_rows(rows) {
            VerifyRoute::Batch64
        } else if verify32_even_rows(rows) {
            VerifyRoute::SinglePass32
        } else {
            VerifyRoute::Legacy24
        }
    } else {
        VerifyRoute::Legacy24
    }
}

/// Verify LM head: Linux, enabled by `Paths`, vocab >= 4096, aligned input.
/// Odd rows {25, 27, 29, 31} route to batch64 because `barbatos_qwen4_gemm_preq_verify32_f32`
/// rejects odd rows.
pub(super) fn lm_head_route(
    on_linux: bool,
    fast_gemm: bool,
    decode64: bool,
    rows: usize,
    h_dim: usize,
    n_vocab: usize,
) -> VerifyRoute {
    if on_linux && fast_gemm && (h_dim & 127) == 0 && n_vocab >= 4096 {
        if verify64_rows(decode64, rows) || verify32_odd_rows(rows) {
            VerifyRoute::Batch64
        } else if verify32_even_rows(rows) {
            VerifyRoute::SinglePass32
        } else {
            VerifyRoute::Legacy24
        }
    } else {
        VerifyRoute::Legacy24
    }
}

/// BF16 dense projection (MoE router, PLE key/val): opt-in Linux rows 25..=64
/// (batch64) or 25..=32 (verify32), out_dim 32..=8192, in_dim % 64 == 0.
/// Default legacy dispatch is unchanged when both flags are off.
pub(super) fn bf16_gemm32_route(
    on_linux: bool,
    enabled: bool,
    decode64: bool,
    rows: usize,
    out_dim: usize,
    in_dim: usize,
) -> VerifyRoute {
    if on_linux
        && enabled
        && (32..=8192).contains(&out_dim)
        && in_dim > 0
        && (in_dim & 63) == 0
    {
        if verify64_rows(decode64, rows) {
            VerifyRoute::Batch64
        } else if verify32_rows(rows) {
            VerifyRoute::SinglePass32
        } else {
            VerifyRoute::Legacy24
        }
    } else {
        VerifyRoute::Legacy24
    }
}

/// Q8_0 preq attn_out projection: opt-in Linux rows 25..=64 (batch64) or 25..=32
/// (verify32), out_dim 512..=4096, in_dim % 128 == 0.
pub(super) fn q8_outproj32_route(
    on_linux: bool,
    enabled: bool,
    decode64: bool,
    rows: usize,
    out_dim: usize,
    in_dim: usize,
) -> VerifyRoute {
    if on_linux
        && enabled
        && (512..=4096).contains(&out_dim)
        && in_dim > 0
        && (in_dim & 127) == 0
    {
        if verify64_rows(decode64, rows) {
            VerifyRoute::Batch64
        } else if verify32_rows(rows) {
            VerifyRoute::SinglePass32
        } else {
            VerifyRoute::Legacy24
        }
    } else {
        VerifyRoute::Legacy24
    }
}

/// Resolve the optional Q8 SoA HC matrices without panicking on missing weights.
pub(super) fn require_hc_q8_ptrs(
    down: Option<*const c_void>,
    up: Option<*const c_void>,
) -> Result<(*const c_void, *const c_void)> {
    let down = down.ok_or_else(|| anyhow::anyhow!("Qwen4 HC verify: down_q8_soa is required"))?;
    let up = up.ok_or_else(|| anyhow::anyhow!("Qwen4 HC verify: up_q8_soa is required"))?;
    Ok((down, up))
}

/// Caller has already produced `h_norm` and the Q8_1 input.
#[allow(clippy::too_many_arguments)]
pub(super) fn project_multi_hc(
    fast: Paths,
    scratch: &mut Qwen4Scratch,
    stream: &CudaStream,
    hc: &Qwen4HcWeights,
    rows: usize,
    rows_i: i32,
    h_dim: i32,
    hc_c: i32,
    hc_dim: i32,
    inject: bool,
    save_mixed: bool,
) -> Result<()> {
    let (down, up) = require_hc_q8_ptrs(
        hc.down_q8_soa.as_ref().map(|b| b.as_ptr()),
        hc.up_q8_soa.as_ref().map(|b| b.as_ptr()),
    )?;
    let norm = scratch.h_norm.as_ptr() as *const f32;
    let z = scratch.hc_z.as_mut_ptr() as *mut f32;
    let inj = scratch.hc_inj.as_mut_ptr() as *mut f32;
    let acts = scratch.q8_act.as_mut_ptr();
    let weight = hc
        .inject
        .as_ref()
        .filter(|_| inject)
        .map_or(std::ptr::null(), |w| w.as_ptr() as *const u16);
    let mixed = if save_mixed {
        scratch.branch_in.as_mut_ptr() as *mut f32
    } else {
        std::ptr::null_mut()
    };
    let st = stream.raw();
    match hc_route(cfg!(target_os = "linux"), fast.decode64, rows) {
        VerifyRoute::Legacy24 => {
            check(unsafe {
                ffi::barbatos_qwen4_hc_down_q8_silu_inject_multi_f32(
                    down, weight, acts, norm, z, inj, rows_i, 256, hc_dim, hc_c, st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_qwen4_hc_up_q8_mix_q8_multi_f32(
                    up, z, norm, mixed, acts, rows_i, h_dim, 256, st,
                )
            })?;
            Ok(())
        }
        VerifyRoute::SinglePass32 => {
            #[cfg(target_os = "linux")]
            {
                debug_assert!(if inject { fast.hc } else { fast.head });
                check(unsafe {
                    ffi::barbatos_qwen4_hc_verify32_f32(
                        down, up, weight, norm, acts, z, inj, mixed, rows_i, st,
                    )
                })?;
                Ok(())
            }
            #[cfg(not(target_os = "linux"))]
            {
                let _ = (
                    fast, down, up, weight, norm, acts, z, inj, mixed, rows_i, h_dim, hc_c, hc_dim,
                    st,
                );
                anyhow::bail!("Qwen4 HC verify32 route requires Linux")
            }
        }
        VerifyRoute::Batch64 => {
            #[cfg(target_os = "linux")]
            {
                debug_assert!(fast.decode64 || if inject { fast.hc } else { fast.head });
                check(unsafe {
                    ffi::barbatos_qwen4_hc_batch64_f32(
                        down, up, weight, norm, acts, z, inj, mixed, rows_i, st,
                    )
                })?;
                Ok(())
            }
            #[cfg(not(target_os = "linux"))]
            {
                let _ = (
                    fast, down, up, weight, norm, acts, z, inj, mixed, rows_i, h_dim, hc_c, hc_dim,
                    st,
                );
                anyhow::bail!("Qwen4 HC batch64 route requires Linux")
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_gemm_q6(
    route: VerifyRoute,
    w0: *const c_void,
    out0: *mut f32,
    d0: i32,
    w1: *const c_void,
    out1: *mut f32,
    d1: i32,
    w2: *const c_void,
    out2: *mut f32,
    d2: i32,
    w3: *const c_void,
    out3: *mut f32,
    d3: i32,
    w4: *const c_void,
    out4: *mut f32,
    d4: i32,
    w5: *const c_void,
    out5: *mut f32,
    d5: i32,
    x_q8: *const c_void,
    rows: i32,
    in_dim: i32,
    stream: *mut c_void,
) -> Result<()> {
    match route {
        VerifyRoute::Legacy24 => {
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_q6_preq_f32(
                    w0, out0, d0, w1, out1, d1, w2, out2, d2, w3, out3, d3, w4, out4, d4, w5, out5,
                    d5, x_q8, rows, in_dim, stream,
                )
            })?;
            Ok(())
        }
        VerifyRoute::SinglePass32 => {
            #[cfg(target_os = "linux")]
            {
                check(unsafe {
                    ffi::barbatos_qwen4_gemm_q6_verify32_f32(
                        w0, out0, d0, w1, out1, d1, w2, out2, d2, w3, out3, d3, w4, out4, d4, w5,
                        out5, d5, x_q8, rows, in_dim, stream,
                    )
                })?;
                Ok(())
            }
            #[cfg(not(target_os = "linux"))]
            {
                anyhow::bail!("Qwen4 gemm_q6 verify32 route requires Linux")
            }
        }
        VerifyRoute::Batch64 => {
            #[cfg(target_os = "linux")]
            {
                check(unsafe {
                    ffi::barbatos_qwen4_gemm_q6_batch64_f32(
                        w0, out0, d0, w1, out1, d1, w2, out2, d2, w3, out3, d3, w4, out4, d4, w5,
                        out5, d5, x_q8, rows, in_dim, stream,
                    )
                })?;
                Ok(())
            }
            #[cfg(not(target_os = "linux"))]
            {
                let _ = (
                    w0, out0, d0, w1, out1, d1, w2, out2, d2, w3, out3, d3, w4, out4, d4, w5, out5,
                    d5, x_q8, rows, in_dim, stream,
                );
                anyhow::bail!("Qwen4 gemm_q6 batch64 route requires Linux")
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_shexp_multi(
    route: VerifyRoute,
    gate: *const c_void,
    up: *const c_void,
    down: *const c_void,
    gate_inp: *const u16,
    x_q8: *const c_void,
    x: *const f32,
    hidden: *mut c_void,
    sig: *mut f32,
    out: *mut f32,
    rows: i32,
    out_dim: i32,
    n_ff: i32,
    in_dim: i32,
    stream: *mut c_void,
) -> Result<()> {
    match route {
        VerifyRoute::Legacy24 => {
            check(unsafe {
                ffi::barbatos_q8_0_soa_shexp_fused_multi_f32(
                    gate, up, down, gate_inp, x_q8, x, hidden, sig, out, rows, out_dim, n_ff,
                    in_dim, stream,
                )
            })?;
            Ok(())
        }
        VerifyRoute::SinglePass32 => {
            #[cfg(target_os = "linux")]
            {
                check(unsafe {
                    ffi::barbatos_qwen4_shexp_verify32_f32(
                        gate,
                        up,
                        down,
                        gate_inp,
                        x_q8,
                        x,
                        hidden as *mut f32,
                        sig,
                        out,
                        rows,
                        out_dim,
                        n_ff,
                        in_dim,
                        stream,
                    )
                })?;
                Ok(())
            }
            #[cfg(not(target_os = "linux"))]
            {
                anyhow::bail!("Qwen4 shexp verify32 route requires Linux")
            }
        }
        VerifyRoute::Batch64 => {
            #[cfg(target_os = "linux")]
            {
                check(unsafe {
                    ffi::barbatos_qwen4_shexp_batch64_f32(
                        gate,
                        up,
                        down,
                        gate_inp,
                        x_q8,
                        x,
                        hidden as *mut f32,
                        sig,
                        out,
                        rows,
                        out_dim,
                        n_ff,
                        in_dim,
                        stream,
                    )
                })?;
                Ok(())
            }
            #[cfg(not(target_os = "linux"))]
            {
                let _ = (
                    gate, up, down, gate_inp, x_q8, x, hidden, sig, out, rows, out_dim, n_ff,
                    in_dim, stream,
                );
                anyhow::bail!("Qwen4 shexp batch64 route requires Linux")
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_verify_lm_head(
    route: VerifyRoute,
    w_q8: *const c_void,
    x_q8: *const c_void,
    logits: *mut f32,
    rows: i32,
    n_vocab: i32,
    h_dim: i32,
    stream: *mut c_void,
) -> Result<()> {
    match route {
        VerifyRoute::Legacy24 => {
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    w_q8, x_q8, logits, rows, n_vocab, h_dim, stream,
                )
            })?;
            Ok(())
        }
        VerifyRoute::SinglePass32 => {
            #[cfg(target_os = "linux")]
            {
                check(unsafe {
                    ffi::barbatos_qwen4_gemm_preq_verify32_f32(
                        w_q8, x_q8, logits, rows, n_vocab, h_dim, stream,
                    )
                })?;
                Ok(())
            }
            #[cfg(not(target_os = "linux"))]
            {
                anyhow::bail!("Qwen4 lm_head verify32 route requires Linux")
            }
        }
        VerifyRoute::Batch64 => {
            #[cfg(target_os = "linux")]
            {
                check(unsafe {
                    ffi::barbatos_qwen4_gemm_preq_batch64_f32(
                        w_q8, x_q8, logits, rows, n_vocab, h_dim, stream,
                    )
                })?;
                Ok(())
            }
            #[cfg(not(target_os = "linux"))]
            {
                let _ = (w_q8, x_q8, logits, rows, n_vocab, h_dim, stream);
                anyhow::bail!("Qwen4 lm_head batch64 route requires Linux")
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_bf16_gemm(
    route: VerifyRoute,
    w_bf16: *const u16,
    x_f32: *const f32,
    out_f32: *mut f32,
    rows: i32,
    out_dim: i32,
    in_dim: i32,
    stream: *mut c_void,
) -> Result<()> {
    match route {
        VerifyRoute::Legacy24 => {
            check(unsafe {
                ffi::barbatos_bf16_gemm_f32(
                    w_bf16, x_f32, out_f32, rows, out_dim, in_dim, stream,
                )
            })?;
            Ok(())
        }
        VerifyRoute::SinglePass32 => {
            #[cfg(target_os = "linux")]
            {
                check(unsafe {
                    ffi::barbatos_bf16_gemm_32_f32(
                        w_bf16, x_f32, out_f32, rows, out_dim, in_dim, stream,
                    )
                })?;
                Ok(())
            }
            #[cfg(not(target_os = "linux"))]
            {
                let _ = (w_bf16, x_f32, out_f32, rows, out_dim, in_dim, stream);
                anyhow::bail!("Qwen4 bf16 32-row GEMM route requires Linux")
            }
        }
        VerifyRoute::Batch64 => {
            #[cfg(target_os = "linux")]
            {
                check(unsafe {
                    ffi::barbatos_bf16_gemm_64_f32(
                        w_bf16, x_f32, out_f32, rows, out_dim, in_dim, stream,
                    )
                })?;
                Ok(())
            }
            #[cfg(not(target_os = "linux"))]
            {
                let _ = (w_bf16, x_f32, out_f32, rows, out_dim, in_dim, stream);
                anyhow::bail!("Qwen4 bf16 64-row GEMM route requires Linux")
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_q8_outproj32(
    route: VerifyRoute,
    w_q8: *const c_void,
    x_q8: *const c_void,
    out_f32: *mut f32,
    rows: i32,
    out_dim: i32,
    in_dim: i32,
    stream: *mut c_void,
) -> Result<()> {
    match route {
        VerifyRoute::Legacy24 => {
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    w_q8, x_q8, out_f32, rows, out_dim, in_dim, stream,
                )
            })?;
            Ok(())
        }
        VerifyRoute::SinglePass32 => {
            #[cfg(target_os = "linux")]
            {
                check(unsafe {
                    ffi::barbatos_q8_0_soa_gemm_preq_outproj32_f32(
                        w_q8, x_q8, out_f32, rows, out_dim, in_dim, stream,
                    )
                })?;
                Ok(())
            }
            #[cfg(not(target_os = "linux"))]
            {
                let _ = (w_q8, x_q8, out_f32, rows, out_dim, in_dim, stream);
                anyhow::bail!("Qwen4 q8 outproj32 route requires Linux")
            }
        }
        VerifyRoute::Batch64 => {
            #[cfg(target_os = "linux")]
            {
                check(unsafe {
                    ffi::barbatos_qwen4_gemm_preq_batch64_f32(
                        w_q8, x_q8, out_f32, rows, out_dim, in_dim, stream,
                    )
                })?;
                Ok(())
            }
            #[cfg(not(target_os = "linux"))]
            {
                let _ = (w_q8, x_q8, out_f32, rows, out_dim, in_dim, stream);
                anyhow::bail!("Qwen4 q8 outproj batch64 route requires Linux")
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROWS: [usize; 16] = [
        24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 64, 65, 96, 127, 128, 129,
    ];
    const H_DIMS: [usize; 2] = [1024, 2048];
    const VOCABS: [usize; 2] = [2048, 248_320];
    const GEMM_TILES: [i32; 2] = [199, 200];
    const N_FF_SHARED: usize = 512;

    fn expected_verify32_route(
        on_linux: bool,
        enabled: bool,
        shape_ok: bool,
        decode64: bool,
        rows: usize,
    ) -> VerifyRoute {
        if !(on_linux && enabled && shape_ok) {
            return VerifyRoute::Legacy24;
        }
        if (decode64 && (QWEN4_MAX_BATCH_DECODE + 1..=QWEN4_MAX_BATCH_DECODE_128).contains(&rows))
            || ((QWEN4_MAX_BATCH_DECODE + 1..=31).contains(&rows) && (rows & 1) == 1)
        {
            VerifyRoute::Batch64
        } else if (26..=32).contains(&rows) && (rows & 1) == 0 {
            VerifyRoute::SinglePass32
        } else {
            VerifyRoute::Legacy24
        }
    }

    fn expected_route(
        on_linux: bool,
        enabled: bool,
        shape_ok: bool,
        decode64: bool,
        rows: usize,
    ) -> VerifyRoute {
        if !(on_linux && enabled && shape_ok) {
            return VerifyRoute::Legacy24;
        }
        if decode64 && (QWEN4_MAX_BATCH_DECODE + 1..=QWEN4_MAX_BATCH_DECODE_128).contains(&rows) {
            VerifyRoute::Batch64
        } else if (QWEN4_MAX_BATCH_DECODE + 1..=32).contains(&rows) {
            VerifyRoute::SinglePass32
        } else {
            VerifyRoute::Legacy24
        }
    }

    #[test]
    fn odd_rows_25_to_31_never_select_even_only_verify32() {
        for rows in [25usize, 27, 29, 31] {
            assert_eq!(hc_route(true, false, rows), VerifyRoute::Batch64);
            assert_eq!(
                gemm_q6_route(true, true, false, rows, 2048, 200),
                VerifyRoute::Batch64
            );
            assert_eq!(
                shexp_route(true, true, false, rows, 2048, 512),
                VerifyRoute::Batch64
            );
            assert_eq!(
                lm_head_route(true, true, false, rows, 2048, 248_320),
                VerifyRoute::Batch64
            );
        }
        for rows in [26usize, 28, 30, 32] {
            assert_eq!(hc_route(true, false, rows), VerifyRoute::SinglePass32);
            assert_eq!(
                gemm_q6_route(true, true, false, rows, 2048, 200),
                VerifyRoute::SinglePass32
            );
            assert_eq!(
                shexp_route(true, true, false, rows, 2048, 512),
                VerifyRoute::SinglePass32
            );
            assert_eq!(
                lm_head_route(true, true, false, rows, 2048, 248_320),
                VerifyRoute::SinglePass32
            );
        }
    }

    #[test]
    fn verify64_rows_boundaries() {
        for decode64 in [false, true] {
            for rows in ROWS {
                assert_eq!(
                    verify64_rows(decode64, rows),
                    decode64 && (25..=128).contains(&rows),
                    "decode64={decode64} rows={rows}"
                );
            }
        }
    }

    #[test]
    fn hc_route_covers_rows_decode_cap_and_linux() {
        for on_linux in [false, true] {
            for decode64 in [false, true] {
                for rows in ROWS {
                    let expected = expected_verify32_route(on_linux, true, true, decode64, rows);
                    assert_eq!(
                        hc_route(on_linux, decode64, rows),
                        expected,
                        "linux={on_linux} decode64={decode64} rows={rows}"
                    );
                }
            }
        }
    }

    #[test]
    fn gemm_q6_route_covers_rows_decode_cap_dims_tiles_and_linux() {
        for on_linux in [false, true] {
            for fast_gemm in [false, true] {
                for decode64 in [false, true] {
                    for rows in ROWS {
                        for h_dim in H_DIMS {
                            for gemm_tiles in GEMM_TILES {
                                let shape_ok = (h_dim & 127) == 0 && gemm_tiles >= 200;
                                let expected = expected_verify32_route(
                                    on_linux,
                                    fast_gemm,
                                    shape_ok,
                                    decode64,
                                    rows,
                                );
                                assert_eq!(
                                    gemm_q6_route(
                                        on_linux,
                                        fast_gemm,
                                        decode64,
                                        rows,
                                        h_dim,
                                        gemm_tiles,
                                    ),
                                    expected,
                                    "linux={on_linux} fast={fast_gemm} decode64={decode64} rows={rows} h_dim={h_dim} tiles={gemm_tiles}"
                                );
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(
            gemm_q6_route(true, true, false, 32, 1000, 200),
            VerifyRoute::Legacy24
        );
        assert_eq!(
            gemm_q6_route(true, true, false, 24, 2048, 200),
            VerifyRoute::Legacy24
        );
    }

    #[test]
    fn shexp_route_covers_rows_decode_cap_dims_and_linux() {
        for on_linux in [false, true] {
            for fast_shared in [false, true] {
                for decode64 in [false, true] {
                    for rows in ROWS {
                        for h_dim in H_DIMS {
                            let shape_ok = h_dim == 2048 && N_FF_SHARED == 512;
                            let expected = expected_verify32_route(
                                on_linux,
                                fast_shared,
                                shape_ok,
                                decode64,
                                rows,
                            );
                            assert_eq!(
                                shexp_route(
                                    on_linux,
                                    fast_shared,
                                    decode64,
                                    rows,
                                    h_dim,
                                    N_FF_SHARED,
                                ),
                                expected,
                                "linux={on_linux} fast={fast_shared} decode64={decode64} rows={rows} h_dim={h_dim}"
                            );
                        }
                    }
                }
            }
        }
        assert_eq!(
            shexp_route(true, true, false, 32, 2048, 1024),
            VerifyRoute::Legacy24
        );
        assert_eq!(
            shexp_route(true, true, false, 24, 2048, 512),
            VerifyRoute::Legacy24
        );
    }

    #[test]
    fn lm_head_route_covers_rows_decode_cap_vocab_dims_and_linux() {
        for on_linux in [false, true] {
            for fast_gemm in [false, true] {
                for decode64 in [false, true] {
                    for rows in ROWS {
                        for h_dim in H_DIMS {
                            for n_vocab in VOCABS {
                                let shape_ok = (h_dim & 127) == 0 && n_vocab >= 4096;
                                let expected = expected_verify32_route(
                                    on_linux,
                                    fast_gemm,
                                    shape_ok,
                                    decode64,
                                    rows,
                                );
                                assert_eq!(
                                    lm_head_route(
                                        on_linux,
                                        fast_gemm,
                                        decode64,
                                        rows,
                                        h_dim,
                                        n_vocab,
                                    ),
                                    expected,
                                    "linux={on_linux} fast={fast_gemm} decode64={decode64} rows={rows} h_dim={h_dim} vocab={n_vocab}"
                                );
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(
            lm_head_route(true, true, false, 32, 1000, 248_320),
            VerifyRoute::Legacy24
        );
        assert_eq!(
            lm_head_route(true, true, false, 24, 2048, 248_320),
            VerifyRoute::Legacy24
        );
    }

    #[test]
    fn bf16_gemm32_route_covers_rows_decode_cap_shapes_and_linux() {
        for on_linux in [false, true] {
            for enabled in [false, true] {
                for decode64 in [false, true] {
                    for rows in ROWS {
                        for (out_dim, in_dim) in [
                            (256usize, 2048usize),
                            (32, 2048),
                            (2048, 2048),
                            (2048, 4096),
                            (8192, 2048),
                            (2064, 2048),
                            (8208, 2048),
                            (24, 2048),
                            (256, 1984),
                        ] {
                            let shape_ok =
                                (32..=8192).contains(&out_dim) && in_dim > 0 && (in_dim & 63) == 0;
                            let expected =
                                expected_route(on_linux, enabled, shape_ok, decode64, rows);
                            assert_eq!(
                                bf16_gemm32_route(
                                    on_linux,
                                    enabled,
                                    decode64,
                                    rows,
                                    out_dim,
                                    in_dim,
                                ),
                                expected,
                                "linux={on_linux} enabled={enabled} decode64={decode64} rows={rows} out={out_dim} in={in_dim}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn q8_outproj32_route_covers_rows_decode_cap_shapes_and_linux() {
        for on_linux in [false, true] {
            for enabled in [false, true] {
                for decode64 in [false, true] {
                    for rows in ROWS {
                        for (out_dim, in_dim) in [
                            (2048usize, 2048usize),
                            (2048, 4096),
                            (512, 1024),
                            (4096, 2048),
                            (256, 2048),
                            (4112, 2048),
                            (2048, 3968),
                        ] {
                            let shape_ok = (512..=4096).contains(&out_dim)
                                && in_dim > 0
                                && (in_dim & 127) == 0;
                            let expected =
                                expected_route(on_linux, enabled, shape_ok, decode64, rows);
                            assert_eq!(
                                q8_outproj32_route(
                                    on_linux,
                                    enabled,
                                    decode64,
                                    rows,
                                    out_dim,
                                    in_dim,
                                ),
                                expected,
                                "linux={on_linux} enabled={enabled} decode64={decode64} rows={rows} out={out_dim} in={in_dim}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn non_linux_rejects_batch64_routes() {
        for rows in ROWS {
            assert_eq!(hc_route(false, true, rows), VerifyRoute::Legacy24);
            assert_eq!(
                gemm_q6_route(false, true, true, rows, 2048, 200),
                VerifyRoute::Legacy24
            );
            assert_eq!(
                shexp_route(false, true, true, rows, 2048, 512),
                VerifyRoute::Legacy24
            );
            assert_eq!(
                lm_head_route(false, true, true, rows, 2048, 248_320),
                VerifyRoute::Legacy24
            );
            assert_eq!(
                bf16_gemm32_route(false, true, true, rows, 256, 2048),
                VerifyRoute::Legacy24
            );
            assert_eq!(
                bf16_gemm32_route(false, true, true, rows, 8192, 2048),
                VerifyRoute::Legacy24
            );
            assert_eq!(
                q8_outproj32_route(false, true, true, rows, 2048, 2048),
                VerifyRoute::Legacy24
            );
        }
    }

    #[test]
    fn require_hc_q8_ptrs_errors_instead_of_panicking() {
        let down_val = 1u8;
        let up_val = 2u8;
        let down = &down_val as *const u8 as *const c_void;
        let up = &up_val as *const u8 as *const c_void;

        assert!(require_hc_q8_ptrs(None, None).is_err());

        let err = require_hc_q8_ptrs(Some(down), None).unwrap_err();
        assert!(err.to_string().contains("up_q8_soa"), "{err}");

        let err = require_hc_q8_ptrs(None, Some(up)).unwrap_err();
        assert!(err.to_string().contains("down_q8_soa"), "{err}");

        let (got_down, got_up) = require_hc_q8_ptrs(Some(down), Some(up)).expect("both matrices");
        assert_eq!(got_down, down);
        assert_eq!(got_up, up);
    }
}
