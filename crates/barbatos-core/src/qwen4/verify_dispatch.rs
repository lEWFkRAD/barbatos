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
use super::QWEN4_MAX_BATCH_DECODE;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum VerifyRoute {
    Legacy24,
    SinglePass32,
}

#[inline]
fn verify32_rows(rows: usize) -> bool {
    rows > QWEN4_MAX_BATCH_DECODE
}

/// HC multi-row projection: Linux BatchSpec rows above 24 use the single-pass kernel.
pub(super) fn hc_route(on_linux: bool, rows: usize) -> VerifyRoute {
    if on_linux && verify32_rows(rows) {
        VerifyRoute::SinglePass32
    } else {
        VerifyRoute::Legacy24
    }
}

/// Fused Q6 projection: Linux, enabled by `Paths`, aligned input, at least 200 tiles.
pub(super) fn gemm_q6_route(
    on_linux: bool,
    fast_gemm: bool,
    rows: usize,
    h_dim: usize,
    gemm_tiles: i32,
) -> VerifyRoute {
    if on_linux && fast_gemm && verify32_rows(rows) && (h_dim & 127) == 0 && gemm_tiles >= 200 {
        VerifyRoute::SinglePass32
    } else {
        VerifyRoute::Legacy24
    }
}

/// Shared expert: the verify32 kernel only supports width 2048 and FF width 512.
pub(super) fn shexp_route(
    on_linux: bool,
    fast_shared: bool,
    rows: usize,
    h_dim: usize,
    n_ff_shared: usize,
) -> VerifyRoute {
    if on_linux && fast_shared && verify32_rows(rows) && h_dim == 2048 && n_ff_shared == 512 {
        VerifyRoute::SinglePass32
    } else {
        VerifyRoute::Legacy24
    }
}

/// Verify LM head: Linux, enabled by `Paths`, vocab >= 4096, aligned input.
pub(super) fn lm_head_route(
    on_linux: bool,
    fast_gemm: bool,
    rows: usize,
    h_dim: usize,
    n_vocab: usize,
) -> VerifyRoute {
    if on_linux && fast_gemm && verify32_rows(rows) && (h_dim & 127) == 0 && n_vocab >= 4096 {
        VerifyRoute::SinglePass32
    } else {
        VerifyRoute::Legacy24
    }
}

/// BF16 dense projection (MoE router): opt-in Linux rows 25..=32, out_dim 32..=2048,
/// in_dim % 64 == 0. Default legacy dispatch is unchanged when the flag is off.
pub(super) fn bf16_gemm32_route(
    on_linux: bool,
    enabled: bool,
    rows: usize,
    out_dim: usize,
    in_dim: usize,
) -> VerifyRoute {
    if on_linux
        && enabled
        && (25..=32).contains(&rows)
        && (32..=2048).contains(&out_dim)
        && in_dim > 0
        && (in_dim & 63) == 0
    {
        VerifyRoute::SinglePass32
    } else {
        VerifyRoute::Legacy24
    }
}

/// Q8_0 preq attn_out projection: opt-in Linux rows 25..=32, out_dim 512..=4096,
/// in_dim % 128 == 0.
pub(super) fn q8_outproj32_route(
    on_linux: bool,
    enabled: bool,
    rows: usize,
    out_dim: usize,
    in_dim: usize,
) -> VerifyRoute {
    if on_linux
        && enabled
        && (25..=32).contains(&rows)
        && (512..=4096).contains(&out_dim)
        && in_dim > 0
        && (in_dim & 127) == 0
    {
        VerifyRoute::SinglePass32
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
    match hc_route(cfg!(target_os = "linux"), rows) {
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
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROWS: [usize; 6] = [1, 24, 26, 28, 30, 32];
    const H_DIMS: [usize; 2] = [1024, 2048];
    const VOCABS: [usize; 2] = [2048, 248_320];
    const GEMM_TILES: [i32; 2] = [199, 200];
    const N_FF_SHARED: usize = 512;

    fn route(single_pass: bool) -> VerifyRoute {
        if single_pass {
            VerifyRoute::SinglePass32
        } else {
            VerifyRoute::Legacy24
        }
    }

    #[test]
    fn hc_route_covers_rows_and_linux() {
        for on_linux in [false, true] {
            for rows in ROWS {
                let expected = on_linux && rows > QWEN4_MAX_BATCH_DECODE;
                assert_eq!(
                    hc_route(on_linux, rows),
                    route(expected),
                    "linux={on_linux} rows={rows}"
                );
            }
        }
    }

    #[test]
    fn gemm_q6_route_covers_rows_dims_tiles_and_linux() {
        for on_linux in [false, true] {
            for fast_gemm in [false, true] {
                for rows in ROWS {
                    for h_dim in H_DIMS {
                        for gemm_tiles in GEMM_TILES {
                            let expected = on_linux
                                && fast_gemm
                                && rows > QWEN4_MAX_BATCH_DECODE
                                && (h_dim & 127) == 0
                                && gemm_tiles >= 200;
                            assert_eq!(
                                gemm_q6_route(on_linux, fast_gemm, rows, h_dim, gemm_tiles),
                                route(expected),
                                "linux={on_linux} fast={fast_gemm} rows={rows} h_dim={h_dim} tiles={gemm_tiles}"
                            );
                        }
                    }
                }
            }
        }
        assert_eq!(
            gemm_q6_route(true, true, 32, 1000, 200),
            VerifyRoute::Legacy24
        );
        assert_eq!(
            gemm_q6_route(true, true, 24, 2048, 200),
            VerifyRoute::Legacy24
        );
    }

    #[test]
    fn shexp_route_covers_rows_dims_and_linux() {
        for on_linux in [false, true] {
            for fast_shared in [false, true] {
                for rows in ROWS {
                    for h_dim in H_DIMS {
                        let expected = on_linux
                            && fast_shared
                            && rows > QWEN4_MAX_BATCH_DECODE
                            && h_dim == 2048
                            && N_FF_SHARED == 512;
                        assert_eq!(
                            shexp_route(on_linux, fast_shared, rows, h_dim, N_FF_SHARED),
                            route(expected),
                            "linux={on_linux} fast={fast_shared} rows={rows} h_dim={h_dim}"
                        );
                    }
                }
            }
        }
        assert_eq!(
            shexp_route(true, true, 32, 2048, 1024),
            VerifyRoute::Legacy24
        );
        assert_eq!(
            shexp_route(true, true, 24, 2048, 512),
            VerifyRoute::Legacy24
        );
    }

    #[test]
    fn lm_head_route_covers_rows_vocab_dims_and_linux() {
        for on_linux in [false, true] {
            for fast_gemm in [false, true] {
                for rows in ROWS {
                    for h_dim in H_DIMS {
                        for n_vocab in VOCABS {
                            let expected = on_linux
                                && fast_gemm
                                && rows > QWEN4_MAX_BATCH_DECODE
                                && (h_dim & 127) == 0
                                && n_vocab >= 4096;
                            assert_eq!(
                                lm_head_route(on_linux, fast_gemm, rows, h_dim, n_vocab),
                                route(expected),
                                "linux={on_linux} fast={fast_gemm} rows={rows} h_dim={h_dim} vocab={n_vocab}"
                            );
                        }
                    }
                }
            }
        }
        assert_eq!(
            lm_head_route(true, true, 32, 1000, 248_320),
            VerifyRoute::Legacy24
        );
        assert_eq!(
            lm_head_route(true, true, 24, 2048, 248_320),
            VerifyRoute::Legacy24
        );
    }

    #[test]
    fn bf16_gemm32_route_covers_rows_shapes_and_opt_in() {
        for on_linux in [false, true] {
            for enabled in [false, true] {
                for rows in [1usize, 24, 25, 26, 28, 30, 31, 32, 33] {
                    let expected_rows = (25..=32).contains(&rows);
                    for (out_dim, in_dim) in [
                        (256usize, 2048usize),
                        (32, 2048),
                        (2048, 2048),
                        (2048, 4096),
                        (24, 2048),
                        (2064, 2048),
                        (256, 1984),
                    ] {
                        let shape_ok =
                            (32..=2048).contains(&out_dim) && in_dim > 0 && (in_dim & 63) == 0;
                        let expected = on_linux && enabled && expected_rows && shape_ok;
                        assert_eq!(
                            bf16_gemm32_route(on_linux, enabled, rows, out_dim, in_dim),
                            route(expected),
                            "linux={on_linux} enabled={enabled} rows={rows} out={out_dim} in={in_dim}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn q8_outproj32_route_covers_rows_shapes_and_opt_in() {
        for on_linux in [false, true] {
            for enabled in [false, true] {
                for rows in [1usize, 24, 25, 26, 28, 30, 31, 32, 33] {
                    let expected_rows = (25..=32).contains(&rows);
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
                        let expected = on_linux && enabled && expected_rows && shape_ok;
                        assert_eq!(
                            q8_outproj32_route(on_linux, enabled, rows, out_dim, in_dim),
                            route(expected),
                            "linux={on_linux} enabled={enabled} rows={rows} out={out_dim} in={in_dim}"
                        );
                    }
                }
            }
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
