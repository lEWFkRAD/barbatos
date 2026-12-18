#![cfg(target_os = "linux")]

mod common;

use barbatos_cuda_sys::*;
use common::{bytes_as_f32, bytes_as_i32, f32_as_bytes};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct QsaSlotDesc {
    k_cache: u64,
    v_cache: u64,
    idx_k_raw_cache: u64,
    idx_k_blk_cache: u64,
    max_ctx: i32,
    pad: i32,
    k_scl: u64,
    v_scl: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct SampleParamsGpu {
    inv_temp: f32,
    top_p: f32,
    min_p: f32,
    top_k: i32,
    seed: u64,
}

fn lcg_f32(seed: &mut u64) -> f32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (((*seed >> 40) as u32) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
}

fn u64_as_bytes(s: &[u64]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 8) }
}

fn i32_as_bytes(s: &[i32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
}

fn u16_as_bytes(s: &[u16]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 2) }
}

fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (14 - e);
        return sign | ((m + 1) >> 1) as u16;
    }
    let m = (mant + 0x0000_1000) >> 13;
    if m >= 0x0400 {
        return sign | (((e + 1) as u16) << 10);
    }
    sign | ((e as u16) << 10) | (m as u16)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn read_f32(buf: &DeviceBuf, len: usize, stream: &CudaStream) -> Vec<f32> {
    let mut raw = vec![0u8; len * 4];
    buf.copy_to_host_async(&mut raw, stream).unwrap();
    stream.sync().unwrap();
    bytes_as_f32(&raw)
}

fn read_i32(buf: &DeviceBuf, len: usize, stream: &CudaStream) -> Vec<i32> {
    let mut raw = vec![0u8; len * 4];
    buf.copy_to_host_async(&mut raw, stream).unwrap();
    stream.sync().unwrap();
    bytes_as_i32(&raw)
}

#[test]
fn cuda_ple_indirect_graph_replay_and_invalid_args() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();
    let mut seed = 0x1111_2222_3333_4444u64;

    let rows = 120usize;
    let c_dim = 2048usize; // compact, <4 MiB VRAM
    let h_init: Vec<f32> = (0..rows * c_dim)
        .map(|_| lcg_f32(&mut seed) * 0.5)
        .collect();
    let gated_raw: Vec<f32> = (0..rows * c_dim)
        .map(|_| lcg_f32(&mut seed) * 0.4)
        .collect();
    let gated_norm: Vec<f32> = (0..rows * c_dim)
        .map(|_| lcg_f32(&mut seed) * 0.4)
        .collect();
    let conv_w: Vec<u16> = (0..c_dim * 4)
        .map(|_| f32_to_f16_bits(lcg_f32(&mut seed) * 0.3))
        .collect();
    let hist_a_init: Vec<f32> = (0..c_dim * 9).map(|_| lcg_f32(&mut seed) * 0.2).collect();
    let hist_b_init: Vec<f32> = (0..c_dim * 9).map(|_| lcg_f32(&mut seed) * 0.2).collect();

    let mut d_h_ref = DeviceBuf::alloc(h_init.len() * 4).unwrap();
    let mut d_h_ind = DeviceBuf::alloc(h_init.len() * 4).unwrap();
    let mut d_raw = DeviceBuf::alloc(gated_raw.len() * 4).unwrap();
    let mut d_norm = DeviceBuf::alloc(gated_norm.len() * 4).unwrap();
    let mut d_w = DeviceBuf::alloc(conv_w.len() * 2).unwrap();
    let mut d_hist_a_ref = DeviceBuf::alloc(hist_a_init.len() * 4).unwrap();
    let mut d_hist_a_ind = DeviceBuf::alloc(hist_a_init.len() * 4).unwrap();
    let mut d_hist_b_ref = DeviceBuf::alloc(hist_b_init.len() * 4).unwrap();
    let mut d_hist_b_ind = DeviceBuf::alloc(hist_b_init.len() * 4).unwrap();
    let mut d_ptr = DeviceBuf::alloc(8).unwrap();

    d_raw
        .copy_from_host_async(f32_as_bytes(&gated_raw), &stream)
        .unwrap();
    d_norm
        .copy_from_host_async(f32_as_bytes(&gated_norm), &stream)
        .unwrap();
    d_w.copy_from_host_async(u16_as_bytes(&conv_w), &stream)
        .unwrap();
    d_h_ref
        .copy_from_host_async(f32_as_bytes(&h_init), &stream)
        .unwrap();
    d_h_ind
        .copy_from_host_async(f32_as_bytes(&h_init), &stream)
        .unwrap();
    d_hist_a_ref
        .copy_from_host_async(f32_as_bytes(&hist_a_init), &stream)
        .unwrap();
    d_hist_a_ind
        .copy_from_host_async(f32_as_bytes(&hist_a_init), &stream)
        .unwrap();
    d_hist_b_ref
        .copy_from_host_async(f32_as_bytes(&hist_b_init), &stream)
        .unwrap();
    d_hist_b_ind
        .copy_from_host_async(f32_as_bytes(&hist_b_init), &stream)
        .unwrap();

    // Capture CUDA Graph on Slot A, replay on Slot A, then swap ptr -> Slot B and replay SAME graph!
    let ptr_a = [d_hist_a_ind.as_ptr() as u64];
    d_ptr
        .copy_from_host_async(u64_as_bytes(&ptr_a), &stream)
        .unwrap();
    stream.sync().unwrap();
    CudaGraphExec::begin_capture(&stream).unwrap();
    check(unsafe {
        ffi::barbatos_qwen4_ple_dilated_conv_add_indirect_f32(
            d_h_ind.as_mut_ptr() as *mut f32,
            d_raw.as_ptr() as *const f32,
            d_norm.as_ptr() as *const f32,
            d_w.as_ptr() as *const u16,
            d_ptr.as_ptr() as *const u64,
            rows as i32,
            c_dim as i32,
            stream.raw(),
        )
    })
    .unwrap();
    let graph = CudaGraphExec::end_capture(&stream).unwrap();
    graph.launch(&stream).unwrap();

    check(unsafe {
        ffi::barbatos_qwen4_ple_dilated_conv_add_f32(
            d_h_ref.as_mut_ptr() as *mut f32,
            d_raw.as_ptr() as *const f32,
            d_norm.as_ptr() as *const f32,
            d_w.as_ptr() as *const u16,
            d_hist_a_ref.as_mut_ptr() as *mut f32,
            rows as i32,
            c_dim as i32,
            stream.raw(),
        )
    })
    .unwrap();
    assert_eq!(
        max_abs_diff(
            &read_f32(&d_h_ref, h_init.len(), &stream),
            &read_f32(&d_h_ind, h_init.len(), &stream),
        ),
        0.0
    );
    assert_eq!(
        max_abs_diff(
            &read_f32(&d_hist_a_ref, hist_a_init.len(), &stream),
            &read_f32(&d_hist_a_ind, hist_a_init.len(), &stream),
        ),
        0.0
    );

    // Now replay SAME graph against Slot B!
    d_h_ref
        .copy_from_host_async(f32_as_bytes(&h_init), &stream)
        .unwrap();
    d_h_ind
        .copy_from_host_async(f32_as_bytes(&h_init), &stream)
        .unwrap();
    let ptr_b = [d_hist_b_ind.as_ptr() as u64];
    d_ptr
        .copy_from_host_async(u64_as_bytes(&ptr_b), &stream)
        .unwrap();
    graph.launch(&stream).unwrap();
    check(unsafe {
        ffi::barbatos_qwen4_ple_dilated_conv_add_f32(
            d_h_ref.as_mut_ptr() as *mut f32,
            d_raw.as_ptr() as *const f32,
            d_norm.as_ptr() as *const f32,
            d_w.as_ptr() as *const u16,
            d_hist_b_ref.as_mut_ptr() as *mut f32,
            rows as i32,
            c_dim as i32,
            stream.raw(),
        )
    })
    .unwrap();
    assert_eq!(
        max_abs_diff(
            &read_f32(&d_h_ref, h_init.len(), &stream),
            &read_f32(&d_h_ind, h_init.len(), &stream),
        ),
        0.0
    );
    assert_eq!(
        max_abs_diff(
            &read_f32(&d_hist_b_ref, hist_b_init.len(), &stream),
            &read_f32(&d_hist_b_ind, hist_b_init.len(), &stream),
        ),
        0.0
    );

    // Invalid-arg checks
    unsafe {
        assert_ne!(
            ffi::barbatos_qwen4_ple_dilated_conv_add_indirect_f32(
                d_h_ind.as_mut_ptr() as *mut f32,
                d_raw.as_ptr() as *const f32,
                d_norm.as_ptr() as *const f32,
                d_w.as_ptr() as *const u16,
                std::ptr::null(),
                rows as i32,
                c_dim as i32,
                stream.raw(),
            ),
            0
        );
        assert_ne!(
            ffi::barbatos_qwen4_ple_dilated_conv_add_indirect_f32(
                d_h_ind.as_mut_ptr() as *mut f32,
                d_raw.as_ptr() as *const f32,
                d_norm.as_ptr() as *const f32,
                d_w.as_ptr() as *const u16,
                d_ptr.as_ptr() as *const u64,
                -1,
                c_dim as i32,
                stream.raw(),
            ),
            0
        );
    }
}

#[test]
fn cuda_gdn_indirect_fp32_and_fp16_graph_replay_and_invalid_args() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();
    let mut seed = 0xCAFE_BABE_9999_1234u64;

    let nk = 4usize;
    let nv = 8usize;
    let head_dim = 128usize;
    let conv_dim = (nk * 2 + nv) * head_dim; // 2048
    let v_dim = nv * head_dim; // 1024

    for &rows in &[12usize, 40usize, 120usize] {
        let qkv: Vec<f32> = (0..rows * conv_dim)
            .map(|_| lcg_f32(&mut seed) * 0.4)
            .collect();
        let conv_w: Vec<f32> = (0..conv_dim * 4)
            .map(|_| lcg_f32(&mut seed) * 0.2)
            .collect();
        let alpha: Vec<f32> = (0..rows * nv)
            .map(|_| lcg_f32(&mut seed) * 0.5 - 1.0)
            .collect();
        let beta: Vec<f32> = (0..rows * nv).map(|_| lcg_f32(&mut seed) * 0.6).collect();
        let ssm_a: Vec<f32> = (0..nv)
            .map(|_| -0.1 - 0.3 * lcg_f32(&mut seed).abs())
            .collect();
        let dt_bias: Vec<f32> = (0..nv).map(|_| lcg_f32(&mut seed) * 0.2).collect();

        let conv_a0: Vec<f32> = (0..conv_dim * 3)
            .map(|_| lcg_f32(&mut seed) * 0.3)
            .collect();
        let conv_b0: Vec<f32> = (0..conv_dim * 3)
            .map(|_| lcg_f32(&mut seed) * 0.3)
            .collect();
        let ssm_a0: Vec<f32> = (0..nv * head_dim * head_dim)
            .map(|_| lcg_f32(&mut seed) * 0.05)
            .collect();
        let ssm_b0: Vec<f32> = (0..nv * head_dim * head_dim)
            .map(|_| lcg_f32(&mut seed) * 0.05)
            .collect();

        let mut d_qkv = DeviceBuf::alloc(qkv.len() * 4).unwrap();
        let mut d_cw = DeviceBuf::alloc(conv_w.len() * 4).unwrap();
        let mut d_silu_ref = DeviceBuf::alloc(qkv.len() * 4).unwrap();
        let mut d_silu_ind = DeviceBuf::alloc(qkv.len() * 4).unwrap();
        let mut d_alpha = DeviceBuf::alloc(alpha.len() * 4).unwrap();
        let mut d_beta = DeviceBuf::alloc(beta.len() * 4).unwrap();
        let mut d_sa = DeviceBuf::alloc(ssm_a.len() * 4).unwrap();
        let mut d_dt = DeviceBuf::alloc(dt_bias.len() * 4).unwrap();
        let mut d_out_ref = DeviceBuf::alloc(rows * v_dim * 4).unwrap();
        let mut d_out_ind = DeviceBuf::alloc(rows * v_dim * 4).unwrap();

        let mut d_conv_a_ref = DeviceBuf::alloc(conv_a0.len() * 4).unwrap();
        let mut d_conv_a_ind = DeviceBuf::alloc(conv_a0.len() * 4).unwrap();
        let mut d_conv_b_ref = DeviceBuf::alloc(conv_b0.len() * 4).unwrap();
        let mut d_conv_b_ind = DeviceBuf::alloc(conv_b0.len() * 4).unwrap();

        // FP32 state buffers (Slot A & Slot B)
        let mut d_ssm_a_ref = DeviceBuf::alloc(ssm_a0.len() * 4).unwrap();
        let mut d_ssm_a_ind = DeviceBuf::alloc(ssm_a0.len() * 4).unwrap();
        let mut d_ssm_b_ref = DeviceBuf::alloc(ssm_b0.len() * 4).unwrap();
        let mut d_ssm_b_ind = DeviceBuf::alloc(ssm_b0.len() * 4).unwrap();
        let mut d_ptrs = DeviceBuf::alloc(16).unwrap();

        d_qkv
            .copy_from_host_async(f32_as_bytes(&qkv), &stream)
            .unwrap();
        d_cw.copy_from_host_async(f32_as_bytes(&conv_w), &stream)
            .unwrap();
        d_alpha
            .copy_from_host_async(f32_as_bytes(&alpha), &stream)
            .unwrap();
        d_beta
            .copy_from_host_async(f32_as_bytes(&beta), &stream)
            .unwrap();
        d_sa.copy_from_host_async(f32_as_bytes(&ssm_a), &stream)
            .unwrap();
        d_dt.copy_from_host_async(f32_as_bytes(&dt_bias), &stream)
            .unwrap();
        d_conv_a_ref
            .copy_from_host_async(f32_as_bytes(&conv_a0), &stream)
            .unwrap();
        d_conv_a_ind
            .copy_from_host_async(f32_as_bytes(&conv_a0), &stream)
            .unwrap();
        d_conv_b_ref
            .copy_from_host_async(f32_as_bytes(&conv_b0), &stream)
            .unwrap();
        d_conv_b_ind
            .copy_from_host_async(f32_as_bytes(&conv_b0), &stream)
            .unwrap();
        d_ssm_a_ref
            .copy_from_host_async(f32_as_bytes(&ssm_a0), &stream)
            .unwrap();
        d_ssm_a_ind
            .copy_from_host_async(f32_as_bytes(&ssm_a0), &stream)
            .unwrap();
        d_ssm_b_ref
            .copy_from_host_async(f32_as_bytes(&ssm_b0), &stream)
            .unwrap();
        d_ssm_b_ind
            .copy_from_host_async(f32_as_bytes(&ssm_b0), &stream)
            .unwrap();

        // Capture FP32 indirect GDN graph on Slot A -> replay on Slot A, then swap to Slot B!
        let ptrs_a = [d_conv_a_ind.as_ptr() as u64, d_ssm_a_ind.as_ptr() as u64];
        d_ptrs
            .copy_from_host_async(u64_as_bytes(&ptrs_a), &stream)
            .unwrap();
        stream.sync().unwrap();
        CudaGraphExec::begin_capture(&stream).unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_gdn_conv1d_silu_indirect_f32(
                d_qkv.as_ptr() as *const f32,
                d_cw.as_ptr() as *const f32,
                d_ptrs.as_ptr() as *const u64,
                d_silu_ind.as_mut_ptr() as *mut f32,
                rows as i32,
                conv_dim as i32,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_gdn_recurrence_indirect_f32(
                d_silu_ind.as_ptr() as *const f32,
                d_alpha.as_ptr() as *const f32,
                d_beta.as_ptr() as *const f32,
                d_sa.as_ptr() as *const f32,
                d_dt.as_ptr() as *const f32,
                (d_ptrs.as_ptr() as *const u64).add(1),
                d_out_ind.as_mut_ptr() as *mut f32,
                rows as i32,
                nk as i32,
                nv as i32,
                head_dim as i32,
                stream.raw(),
            )
        })
        .unwrap();
        let graph = CudaGraphExec::end_capture(&stream).unwrap();
        graph.launch(&stream).unwrap();

        check(unsafe {
            ffi::barbatos_qwen4_gdn_conv1d_silu_f32(
                d_qkv.as_ptr() as *const f32,
                d_cw.as_ptr() as *const f32,
                d_conv_a_ref.as_mut_ptr() as *mut f32,
                d_silu_ref.as_mut_ptr() as *mut f32,
                rows as i32,
                conv_dim as i32,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_gdn_recurrence_f32(
                d_silu_ref.as_ptr() as *const f32,
                d_alpha.as_ptr() as *const f32,
                d_beta.as_ptr() as *const f32,
                d_sa.as_ptr() as *const f32,
                d_dt.as_ptr() as *const f32,
                d_ssm_a_ref.as_mut_ptr() as *mut f32,
                d_out_ref.as_mut_ptr() as *mut f32,
                rows as i32,
                nk as i32,
                nv as i32,
                head_dim as i32,
                stream.raw(),
            )
        })
        .unwrap();
        assert_eq!(
            max_abs_diff(
                &read_f32(&d_out_ref, rows * v_dim, &stream),
                &read_f32(&d_out_ind, rows * v_dim, &stream),
            ),
            0.0,
            "FP32 GDN Slot A output mismatch (rows={rows})"
        );
        assert_eq!(
            max_abs_diff(
                &read_f32(&d_ssm_a_ref, ssm_a0.len(), &stream),
                &read_f32(&d_ssm_a_ind, ssm_a0.len(), &stream),
            ),
            0.0,
            "FP32 GDN Slot A state mismatch (rows={rows})"
        );

        // Replay SAME graph against Slot B!
        let ptrs_b = [d_conv_b_ind.as_ptr() as u64, d_ssm_b_ind.as_ptr() as u64];
        d_ptrs
            .copy_from_host_async(u64_as_bytes(&ptrs_b), &stream)
            .unwrap();
        graph.launch(&stream).unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_gdn_conv1d_silu_f32(
                d_qkv.as_ptr() as *const f32,
                d_cw.as_ptr() as *const f32,
                d_conv_b_ref.as_mut_ptr() as *mut f32,
                d_silu_ref.as_mut_ptr() as *mut f32,
                rows as i32,
                conv_dim as i32,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_gdn_recurrence_f32(
                d_silu_ref.as_ptr() as *const f32,
                d_alpha.as_ptr() as *const f32,
                d_beta.as_ptr() as *const f32,
                d_sa.as_ptr() as *const f32,
                d_dt.as_ptr() as *const f32,
                d_ssm_b_ref.as_mut_ptr() as *mut f32,
                d_out_ref.as_mut_ptr() as *mut f32,
                rows as i32,
                nk as i32,
                nv as i32,
                head_dim as i32,
                stream.raw(),
            )
        })
        .unwrap();
        assert_eq!(
            max_abs_diff(
                &read_f32(&d_out_ref, rows * v_dim, &stream),
                &read_f32(&d_out_ind, rows * v_dim, &stream),
            ),
            0.0,
            "FP32 GDN Slot B output mismatch (rows={rows})"
        );
        assert_eq!(
            max_abs_diff(
                &read_f32(&d_ssm_b_ref, ssm_b0.len(), &stream),
                &read_f32(&d_ssm_b_ind, ssm_b0.len(), &stream),
            ),
            0.0,
            "FP32 GDN Slot B state mismatch (rows={rows})"
        );

        // Also verify FP16-state indirect recurrence graph capture & replay (on Slot A -> Slot B)!
        let fp16_bytes = nv * head_dim * head_dim * 2 + nv * head_dim * (head_dim / 16) * 4;
        let mut d_fp16_a_ref = DeviceBuf::alloc(fp16_bytes).unwrap();
        let mut d_fp16_a_ind = DeviceBuf::alloc(fp16_bytes).unwrap();
        let mut d_fp16_b_ref = DeviceBuf::alloc(fp16_bytes).unwrap();
        let mut d_fp16_b_ind = DeviceBuf::alloc(fp16_bytes).unwrap();
        d_fp16_a_ref.zero_async(&stream).unwrap();
        d_fp16_a_ind.zero_async(&stream).unwrap();
        d_fp16_b_ref.zero_async(&stream).unwrap();
        d_fp16_b_ind.zero_async(&stream).unwrap();

        let ptr_fp16_a = [d_fp16_a_ind.as_ptr() as u64];
        d_ptrs
            .copy_from_host_async(u64_as_bytes(&ptr_fp16_a), &stream)
            .unwrap();
        stream.sync().unwrap();
        CudaGraphExec::begin_capture(&stream).unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_gdn_recurrence_fp16state_indirect_f32(
                d_silu_ref.as_ptr() as *const f32,
                d_alpha.as_ptr() as *const f32,
                d_beta.as_ptr() as *const f32,
                d_sa.as_ptr() as *const f32,
                d_dt.as_ptr() as *const f32,
                d_ptrs.as_ptr() as *const u64,
                d_out_ind.as_mut_ptr() as *mut f32,
                rows as i32,
                nk as i32,
                nv as i32,
                head_dim as i32,
                stream.raw(),
            )
        })
        .unwrap();
        let graph_fp16 = CudaGraphExec::end_capture(&stream).unwrap();
        graph_fp16.launch(&stream).unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_gdn_recurrence_fp16state_f32(
                d_silu_ref.as_ptr() as *const f32,
                d_alpha.as_ptr() as *const f32,
                d_beta.as_ptr() as *const f32,
                d_sa.as_ptr() as *const f32,
                d_dt.as_ptr() as *const f32,
                d_fp16_a_ref.as_mut_ptr() as *mut f32,
                d_out_ref.as_mut_ptr() as *mut f32,
                rows as i32,
                nk as i32,
                nv as i32,
                head_dim as i32,
                stream.raw(),
            )
        })
        .unwrap();
        assert_eq!(
            max_abs_diff(
                &read_f32(&d_out_ref, rows * v_dim, &stream),
                &read_f32(&d_out_ind, rows * v_dim, &stream),
            ),
            0.0,
            "FP16-state GDN Slot A output mismatch (rows={rows})"
        );

        let ptr_fp16_b = [d_fp16_b_ind.as_ptr() as u64];
        d_ptrs
            .copy_from_host_async(u64_as_bytes(&ptr_fp16_b), &stream)
            .unwrap();
        graph_fp16.launch(&stream).unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_gdn_recurrence_fp16state_f32(
                d_silu_ref.as_ptr() as *const f32,
                d_alpha.as_ptr() as *const f32,
                d_beta.as_ptr() as *const f32,
                d_sa.as_ptr() as *const f32,
                d_dt.as_ptr() as *const f32,
                d_fp16_b_ref.as_mut_ptr() as *mut f32,
                d_out_ref.as_mut_ptr() as *mut f32,
                rows as i32,
                nk as i32,
                nv as i32,
                head_dim as i32,
                stream.raw(),
            )
        })
        .unwrap();
        assert_eq!(
            max_abs_diff(
                &read_f32(&d_out_ref, rows * v_dim, &stream),
                &read_f32(&d_out_ind, rows * v_dim, &stream),
            ),
            0.0,
            "FP16-state GDN Slot B output mismatch (rows={rows})"
        );
    }

    // Invalid-arg checks
    unsafe {
        assert_ne!(
            ffi::barbatos_qwen4_gdn_conv1d_silu_indirect_f32(
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
                16,
                2048,
                stream.raw(),
            ),
            0
        );
        assert_ne!(
            ffi::barbatos_qwen4_gdn_recurrence_indirect_f32(
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
                16,
                4,
                8,
                64,
                stream.raw(),
            ),
            0
        );
        assert_ne!(
            ffi::barbatos_qwen4_gdn_recurrence_fp16state_indirect_f32(
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
                -1,
                4,
                8,
                128,
                stream.raw(),
            ),
            0
        );
    }
}

struct TestQsaSlot {
    k_cache: DeviceBuf,
    v_cache: DeviceBuf,
    k_scl: Option<DeviceBuf>,
    v_scl: Option<DeviceBuf>,
    idx_k_raw: DeviceBuf,
    idx_k_blk: DeviceBuf,
    max_ctx: usize,
}

impl TestQsaSlot {
    fn alloc(
        max_ctx: usize,
        n_head_kv: usize,
        head_dim: usize,
        nvfp4: bool,
        stream: &CudaStream,
    ) -> Self {
        let kv_bytes = if nvfp4 {
            max_ctx * n_head_kv * (head_dim / 2)
        } else {
            max_ctx * n_head_kv * head_dim
        };
        let mut k_cache = DeviceBuf::alloc(kv_bytes).unwrap();
        let mut v_cache = DeviceBuf::alloc(kv_bytes).unwrap();
        k_cache.zero_async(stream).unwrap();
        v_cache.zero_async(stream).unwrap();
        let (k_scl, v_scl) = if nvfp4 {
            // 2 bytes per 16-elem block (min + scale FP8 E4M3 -> 32 bytes per 256-dim head)
            let scl_bytes = max_ctx * n_head_kv * (head_dim / 16) * 2;
            let mut ks = DeviceBuf::alloc(scl_bytes).unwrap();
            let mut vs = DeviceBuf::alloc(scl_bytes).unwrap();
            ks.zero_async(stream).unwrap();
            vs.zero_async(stream).unwrap();
            (Some(ks), Some(vs))
        } else {
            (None, None)
        };
        let mut idx_k_raw = DeviceBuf::alloc(32 * 128 * 4).unwrap();
        let mut idx_k_blk = DeviceBuf::alloc((max_ctx / 4) * 128).unwrap();
        idx_k_raw.zero_async(stream).unwrap();
        idx_k_blk.zero_async(stream).unwrap();
        Self {
            k_cache,
            v_cache,
            k_scl,
            v_scl,
            idx_k_raw,
            idx_k_blk,
            max_ctx,
        }
    }

    fn desc(&self) -> QsaSlotDesc {
        QsaSlotDesc {
            k_cache: self.k_cache.as_ptr() as u64,
            v_cache: self.v_cache.as_ptr() as u64,
            idx_k_raw_cache: self.idx_k_raw.as_ptr() as u64,
            idx_k_blk_cache: self.idx_k_blk.as_ptr() as u64,
            max_ctx: self.max_ctx as i32,
            pad: 0,
            k_scl: self.k_scl.as_ref().map(|b| b.as_ptr() as u64).unwrap_or(0),
            v_scl: self.v_scl.as_ref().map(|b| b.as_ptr() as u64).unwrap_or(0),
        }
    }
}

fn run_qsa_slot_dpos_graph_parity(nvfp4: bool) {
    let stream = CudaStream::new().unwrap();
    let mut seed = if nvfp4 {
        0x7777_8888_AAAA_BBBBu64
    } else {
        0x1234_5678_9ABC_DEF0u64
    };

    let n_head = 16usize;
    let n_head_kv = 2usize;
    let head_dim = 256usize;
    let n_rot = 64i32;
    let rope_theta = 10_000_000.0f32;
    let eps = 1e-6f32;
    let budget = 2048usize;
    let max_ctx = 2560usize; // > budget (2048) so we test BOTH exact AND sparse 1-wave!
    let rows = 120usize; // bucketed piggyback size (M=128, B=8 -> P=120)

    let q_proj_dim = n_head * 2 * head_dim;
    let kv_dim = n_head_kv * head_dim;
    let q_dim = n_head * head_dim;
    let iq_dim = 4 * 128;
    let ik_dim = 128;

    let q_norm: Vec<f32> = (0..head_dim)
        .map(|_| 0.8 + 0.4 * lcg_f32(&mut seed))
        .collect();
    let k_norm: Vec<f32> = (0..head_dim)
        .map(|_| 0.8 + 0.4 * lcg_f32(&mut seed))
        .collect();
    let iq_norm: Vec<f32> = (0..128).map(|_| 0.8 + 0.4 * lcg_f32(&mut seed)).collect();
    let ik_norm: Vec<f32> = (0..128).map(|_| 0.8 + 0.4 * lcg_f32(&mut seed)).collect();

    let mut d_q_norm = DeviceBuf::alloc(q_norm.len() * 4).unwrap();
    let mut d_k_norm = DeviceBuf::alloc(k_norm.len() * 4).unwrap();
    let mut d_iq_norm = DeviceBuf::alloc(iq_norm.len() * 4).unwrap();
    let mut d_ik_norm = DeviceBuf::alloc(ik_norm.len() * 4).unwrap();
    d_q_norm
        .copy_from_host_async(f32_as_bytes(&q_norm), &stream)
        .unwrap();
    d_k_norm
        .copy_from_host_async(f32_as_bytes(&k_norm), &stream)
        .unwrap();
    d_iq_norm
        .copy_from_host_async(f32_as_bytes(&iq_norm), &stream)
        .unwrap();
    d_ik_norm
        .copy_from_host_async(f32_as_bytes(&ik_norm), &stream)
        .unwrap();

    // Workspace buffers
    let mut d_q_proj = DeviceBuf::alloc(rows * q_proj_dim * 4).unwrap();
    let mut d_k_proj = DeviceBuf::alloc(rows * kv_dim * 4).unwrap();
    let mut d_v_proj = DeviceBuf::alloc(rows * kv_dim * 4).unwrap();
    let mut d_iq_in = DeviceBuf::alloc(rows * iq_dim * 4).unwrap();
    let mut d_ik_in = DeviceBuf::alloc(rows * ik_dim * 4).unwrap();
    let mut d_q_out = DeviceBuf::alloc(rows * q_dim * 4).unwrap();
    let mut d_gate = DeviceBuf::alloc(rows * q_dim * 4).unwrap();
    let mut d_iq_out = DeviceBuf::alloc(rows * iq_dim * 4).unwrap();
    let mut d_out_ref = DeviceBuf::alloc(rows * q_dim * 4).unwrap();
    let mut d_out_grp = DeviceBuf::alloc(rows * q_dim * 4).unwrap();
    let mut d_split = DeviceBuf::alloc(12 * 1024 * 1024).unwrap();
    let mut d_slot = DeviceBuf::alloc(std::mem::size_of::<QsaSlotDesc>()).unwrap();
    let mut d_pos = DeviceBuf::alloc(4).unwrap();

    // Two slots (A & B) with ref + graphed twins (total KV VRAM ~20 MiB FP8 / ~12 MiB NVFP4!)
    let mut slot_a_ref = TestQsaSlot::alloc(max_ctx, n_head_kv, head_dim, nvfp4, &stream);
    let mut slot_a_grp = TestQsaSlot::alloc(max_ctx, n_head_kv, head_dim, nvfp4, &stream);
    let mut slot_b_ref = TestQsaSlot::alloc(max_ctx, n_head_kv, head_dim, nvfp4, &stream);
    let mut slot_b_grp = TestQsaSlot::alloc(max_ctx, n_head_kv, head_dim, nvfp4, &stream);

    // Seed both A and B with non-zero prefix KV + indexer blocks across [0..2304) so sparse regime has real keys!
    let seed_chunk = 128usize;
    let mut d_seed_k = DeviceBuf::alloc(seed_chunk * kv_dim * 4).unwrap();
    let mut d_seed_v = DeviceBuf::alloc(seed_chunk * kv_dim * 4).unwrap();
    let mut d_seed_iq = DeviceBuf::alloc(seed_chunk * iq_dim * 4).unwrap();
    let mut d_seed_ik = DeviceBuf::alloc(seed_chunk * ik_dim * 4).unwrap();
    let mut d_seed_iq_out = DeviceBuf::alloc(seed_chunk * iq_dim * 4).unwrap();
    let mut pos_seed = 0usize;
    while pos_seed < 2304 {
        let sk: Vec<f32> = (0..seed_chunk * kv_dim)
            .map(|_| lcg_f32(&mut seed) * 0.5)
            .collect();
        let sv: Vec<f32> = (0..seed_chunk * kv_dim)
            .map(|_| lcg_f32(&mut seed) * 0.5)
            .collect();
        let sik: Vec<f32> = (0..seed_chunk * ik_dim)
            .map(|idx| {
                let tok = pos_seed + (idx / ik_dim);
                0.15 + 0.0005 * (tok as f32) + 0.2 * lcg_f32(&mut seed)
            })
            .collect();
        d_seed_k
            .copy_from_host_async(f32_as_bytes(&sk), &stream)
            .unwrap();
        d_seed_v
            .copy_from_host_async(f32_as_bytes(&sv), &stream)
            .unwrap();
        d_seed_ik
            .copy_from_host_async(f32_as_bytes(&sik), &stream)
            .unwrap();
        d_seed_iq.zero_async(&stream).unwrap();
        for sl in [
            &mut slot_a_ref,
            &mut slot_a_grp,
            &mut slot_b_ref,
            &mut slot_b_grp,
        ] {
            if nvfp4 {
                check(unsafe {
                    ffi::barbatos_qwen4_qsa_kv_commit_nvfp4_f32(
                        d_seed_k.as_ptr() as *const f32,
                        d_seed_v.as_ptr() as *const f32,
                        d_k_norm.as_ptr() as *const f32,
                        sl.k_cache.as_mut_ptr() as *mut u8,
                        sl.v_cache.as_mut_ptr() as *mut u8,
                        sl.k_scl.as_mut().unwrap().as_mut_ptr() as *mut u8,
                        sl.v_scl.as_mut().unwrap().as_mut_ptr() as *mut u8,
                        seed_chunk as i32,
                        pos_seed as i32,
                        max_ctx as i32,
                        n_head_kv as i32,
                        head_dim as i32,
                        n_rot,
                        rope_theta,
                        eps,
                        stream.raw(),
                    )
                })
                .unwrap();
            } else {
                check(unsafe {
                    ffi::barbatos_qwen4_qsa_kv_commit_f32(
                        d_seed_k.as_ptr() as *const f32,
                        d_seed_v.as_ptr() as *const f32,
                        d_k_norm.as_ptr() as *const f32,
                        sl.k_cache.as_mut_ptr() as *mut u8,
                        sl.v_cache.as_mut_ptr() as *mut u8,
                        seed_chunk as i32,
                        pos_seed as i32,
                        max_ctx as i32,
                        n_head_kv as i32,
                        head_dim as i32,
                        n_rot,
                        rope_theta,
                        eps,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            check(unsafe {
                ffi::barbatos_qwen4_qsa_indexer_prep_f32(
                    d_seed_iq.as_ptr() as *const f32,
                    d_seed_ik.as_ptr() as *const f32,
                    d_iq_norm.as_ptr() as *const f32,
                    d_ik_norm.as_ptr() as *const f32,
                    d_seed_iq_out.as_mut_ptr() as *mut f32,
                    sl.idx_k_raw.as_mut_ptr() as *mut f32,
                    sl.idx_k_blk.as_mut_ptr() as *mut u8,
                    seed_chunk as i32,
                    pos_seed as i32,
                    max_ctx as i32,
                    n_rot,
                    rope_theta,
                    eps,
                    stream.raw(),
                )
            })
            .unwrap();
        }
        pos_seed += seed_chunk;
    }

    let upload_inputs = |seed: &mut u64,
                         d_qp: &mut DeviceBuf,
                         d_kp: &mut DeviceBuf,
                         d_vp: &mut DeviceBuf,
                         d_iqi: &mut DeviceBuf,
                         d_iki: &mut DeviceBuf| {
        let qp: Vec<f32> = (0..rows * q_proj_dim)
            .map(|_| lcg_f32(seed) * 0.4)
            .collect();
        let kp: Vec<f32> = (0..rows * kv_dim).map(|_| lcg_f32(seed) * 0.4).collect();
        let vp: Vec<f32> = (0..rows * kv_dim).map(|_| lcg_f32(seed) * 0.4).collect();
        let iqi: Vec<f32> = (0..rows * iq_dim)
            .map(|_| 0.35 + lcg_f32(seed) * 0.2)
            .collect();
        let iki: Vec<f32> = (0..rows * ik_dim)
            .map(|_| 0.35 + lcg_f32(seed) * 0.2)
            .collect();
        d_qp.copy_from_host_async(f32_as_bytes(&qp), &stream)
            .unwrap();
        d_kp.copy_from_host_async(f32_as_bytes(&kp), &stream)
            .unwrap();
        d_vp.copy_from_host_async(f32_as_bytes(&vp), &stream)
            .unwrap();
        d_iqi
            .copy_from_host_async(f32_as_bytes(&iqi), &stream)
            .unwrap();
        d_iki
            .copy_from_host_async(f32_as_bytes(&iki), &stream)
            .unwrap();
    };

    // Test BOTH regimes: regime 0 (exact: pos=0 -> pos=240 on Slot A, pos=128 on Slot B)
    // and regime 1 (sparse 1-wave: pos=2048 -> pos=2176 on Slot A, pos=2300 on Slot B)!
    for (regime, cases) in [
        (0i32, [(0usize, 0i32), (0usize, 240i32), (1usize, 128i32)]),
        (
            1i32,
            [(0usize, 2048i32), (0usize, 2176i32), (1usize, 2300i32)],
        ),
    ] {
        // Capture ONE CUDA Graph for this regime!
        let mut graph_opt: Option<CudaGraphExec> = None;
        for &(slot_idx, pos_start) in &cases {
            upload_inputs(
                &mut seed,
                &mut d_q_proj,
                &mut d_k_proj,
                &mut d_v_proj,
                &mut d_iq_in,
                &mut d_ik_in,
            );
            let desc = if slot_idx == 0 {
                slot_a_grp.desc()
            } else {
                slot_b_grp.desc()
            };
            let desc_bytes = unsafe {
                std::slice::from_raw_parts(
                    &desc as *const QsaSlotDesc as *const u8,
                    std::mem::size_of::<QsaSlotDesc>(),
                )
            };
            d_slot.copy_from_host_async(desc_bytes, &stream).unwrap();
            d_pos
                .copy_from_host_async(i32_as_bytes(&[pos_start]), &stream)
                .unwrap();

            if let Some(ref g) = graph_opt {
                g.launch(&stream).unwrap();
            } else {
                stream.sync().unwrap();
                CudaGraphExec::begin_capture(&stream).unwrap();
                check(unsafe {
                    ffi::barbatos_qwen4_qsa_q_prep_dpos_f32(
                        d_q_proj.as_ptr() as *const f32,
                        d_q_norm.as_ptr() as *const f32,
                        d_q_out.as_mut_ptr() as *mut f32,
                        d_gate.as_mut_ptr() as *mut f32,
                        rows as i32,
                        d_pos.as_ptr() as *const i32,
                        n_head as i32,
                        head_dim as i32,
                        n_rot,
                        rope_theta,
                        eps,
                        stream.raw(),
                    )
                })
                .unwrap();
                if nvfp4 {
                    check(unsafe {
                        ffi::barbatos_qwen4_qsa_kv_commit_slot_dpos_nvfp4_f32(
                            d_k_proj.as_ptr() as *const f32,
                            d_v_proj.as_ptr() as *const f32,
                            d_k_norm.as_ptr() as *const f32,
                            d_slot.as_ptr(),
                            d_pos.as_ptr() as *const i32,
                            rows as i32,
                            n_head_kv as i32,
                            head_dim as i32,
                            n_rot,
                            rope_theta,
                            eps,
                            stream.raw(),
                        )
                    })
                    .unwrap();
                } else {
                    check(unsafe {
                        ffi::barbatos_qwen4_qsa_kv_commit_slot_dpos_f32(
                            d_k_proj.as_ptr() as *const f32,
                            d_v_proj.as_ptr() as *const f32,
                            d_k_norm.as_ptr() as *const f32,
                            d_slot.as_ptr(),
                            d_pos.as_ptr() as *const i32,
                            rows as i32,
                            n_head_kv as i32,
                            head_dim as i32,
                            n_rot,
                            rope_theta,
                            eps,
                            stream.raw(),
                        )
                    })
                    .unwrap();
                }
                check(unsafe {
                    ffi::barbatos_qwen4_qsa_indexer_prep_slot_dpos_f32(
                        d_iq_in.as_ptr() as *const f32,
                        d_ik_in.as_ptr() as *const f32,
                        d_iq_norm.as_ptr() as *const f32,
                        d_ik_norm.as_ptr() as *const f32,
                        d_iq_out.as_mut_ptr() as *mut f32,
                        d_slot.as_ptr(),
                        d_pos.as_ptr() as *const i32,
                        rows as i32,
                        n_rot,
                        rope_theta,
                        eps,
                        stream.raw(),
                    )
                })
                .unwrap();
                if nvfp4 {
                    check(unsafe {
                        ffi::barbatos_qwen4_qsa_attn_gate_prefill_slot_dpos_nvfp4_f32(
                            d_q_out.as_ptr() as *const f32,
                            d_gate.as_ptr() as *const f32,
                            d_iq_out.as_ptr() as *const f32,
                            d_slot.as_ptr(),
                            d_pos.as_ptr() as *const i32,
                            d_out_grp.as_mut_ptr() as *mut f32,
                            d_split.as_mut_ptr(),
                            rows as i32,
                            regime,
                            n_head as i32,
                            n_head_kv as i32,
                            head_dim as i32,
                            budget as i32,
                            stream.raw(),
                        )
                    })
                    .unwrap();
                } else {
                    check(unsafe {
                        ffi::barbatos_qwen4_qsa_attn_gate_prefill_slot_dpos_f32(
                            d_q_out.as_ptr() as *const f32,
                            d_gate.as_ptr() as *const f32,
                            d_iq_out.as_ptr() as *const f32,
                            d_slot.as_ptr(),
                            d_pos.as_ptr() as *const i32,
                            d_out_grp.as_mut_ptr() as *mut f32,
                            d_split.as_mut_ptr(),
                            rows as i32,
                            regime,
                            n_head as i32,
                            n_head_kv as i32,
                            head_dim as i32,
                            budget as i32,
                            stream.raw(),
                        )
                    })
                    .unwrap();
                }
                let g = CudaGraphExec::end_capture(&stream).unwrap();
                g.launch(&stream).unwrap();
                graph_opt = Some(g);
            }
            let out_grp = read_f32(&d_out_grp, rows * q_dim, &stream);

            // Eager reference on twin slot
            let ref_sl = if slot_idx == 0 {
                &mut slot_a_ref
            } else {
                &mut slot_b_ref
            };
            check(unsafe {
                ffi::barbatos_qwen4_qsa_q_prep_f32(
                    d_q_proj.as_ptr() as *const f32,
                    d_q_norm.as_ptr() as *const f32,
                    d_q_out.as_mut_ptr() as *mut f32,
                    d_gate.as_mut_ptr() as *mut f32,
                    rows as i32,
                    pos_start,
                    n_head as i32,
                    head_dim as i32,
                    n_rot,
                    rope_theta,
                    eps,
                    stream.raw(),
                )
            })
            .unwrap();
            if nvfp4 {
                check(unsafe {
                    ffi::barbatos_qwen4_qsa_kv_commit_nvfp4_f32(
                        d_k_proj.as_ptr() as *const f32,
                        d_v_proj.as_ptr() as *const f32,
                        d_k_norm.as_ptr() as *const f32,
                        ref_sl.k_cache.as_mut_ptr() as *mut u8,
                        ref_sl.v_cache.as_mut_ptr() as *mut u8,
                        ref_sl.k_scl.as_mut().unwrap().as_mut_ptr() as *mut u8,
                        ref_sl.v_scl.as_mut().unwrap().as_mut_ptr() as *mut u8,
                        rows as i32,
                        pos_start,
                        max_ctx as i32,
                        n_head_kv as i32,
                        head_dim as i32,
                        n_rot,
                        rope_theta,
                        eps,
                        stream.raw(),
                    )
                })
                .unwrap();
            } else {
                check(unsafe {
                    ffi::barbatos_qwen4_qsa_kv_commit_f32(
                        d_k_proj.as_ptr() as *const f32,
                        d_v_proj.as_ptr() as *const f32,
                        d_k_norm.as_ptr() as *const f32,
                        ref_sl.k_cache.as_mut_ptr() as *mut u8,
                        ref_sl.v_cache.as_mut_ptr() as *mut u8,
                        rows as i32,
                        pos_start,
                        max_ctx as i32,
                        n_head_kv as i32,
                        head_dim as i32,
                        n_rot,
                        rope_theta,
                        eps,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            check(unsafe {
                ffi::barbatos_qwen4_qsa_indexer_prep_f32(
                    d_iq_in.as_ptr() as *const f32,
                    d_ik_in.as_ptr() as *const f32,
                    d_iq_norm.as_ptr() as *const f32,
                    d_ik_norm.as_ptr() as *const f32,
                    d_iq_out.as_mut_ptr() as *mut f32,
                    ref_sl.idx_k_raw.as_mut_ptr() as *mut f32,
                    ref_sl.idx_k_blk.as_mut_ptr() as *mut u8,
                    rows as i32,
                    pos_start,
                    max_ctx as i32,
                    n_rot,
                    rope_theta,
                    eps,
                    stream.raw(),
                )
            })
            .unwrap();
            if nvfp4 {
                check(unsafe {
                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_nvfp4_f32(
                        d_q_out.as_ptr() as *const f32,
                        d_gate.as_ptr() as *const f32,
                        ref_sl.k_cache.as_ptr() as *const u8,
                        ref_sl.v_cache.as_ptr() as *const u8,
                        ref_sl.k_scl.as_ref().unwrap().as_ptr() as *const u8,
                        ref_sl.v_scl.as_ref().unwrap().as_ptr() as *const u8,
                        d_iq_out.as_ptr() as *const f32,
                        ref_sl.idx_k_blk.as_ptr() as *const u8,
                        d_out_ref.as_mut_ptr() as *mut f32,
                        d_split.as_mut_ptr(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        rows as i32,
                        pos_start,
                        n_head as i32,
                        n_head_kv as i32,
                        head_dim as i32,
                        budget as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            } else {
                check(unsafe {
                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_f32(
                        d_q_out.as_ptr() as *const f32,
                        d_gate.as_ptr() as *const f32,
                        ref_sl.k_cache.as_ptr() as *const u8,
                        ref_sl.v_cache.as_ptr() as *const u8,
                        d_iq_out.as_ptr() as *const f32,
                        ref_sl.idx_k_blk.as_ptr() as *const u8,
                        d_out_ref.as_mut_ptr() as *mut f32,
                        d_split.as_mut_ptr(),
                        rows as i32,
                        pos_start,
                        n_head as i32,
                        n_head_kv as i32,
                        head_dim as i32,
                        budget as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            let out_ref = read_f32(&d_out_ref, rows * q_dim, &stream);
            let diff = max_abs_diff(&out_ref, &out_grp);
            let tol = 0.0f32;
            assert!(
                diff <= tol,
                "QSA slot_dpos graph parity failed (nvfp4={nvfp4}, regime={regime}, slot={slot_idx}, pos={pos_start}): max_abs_diff={diff} > {tol}"
            );
        }
    }
}

#[test]
fn cuda_qsa_prefill_slot_dpos_exact_and_sparse_fp8_nvfp4_graph_replay() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    run_qsa_slot_dpos_graph_parity(false);
    run_qsa_slot_dpos_graph_parity(true);
}

#[test]
fn cuda_qsa_prefill_slot_dpos_invalid_args() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();
    let dummy = DeviceBuf::alloc(4096).unwrap();
    let mut out = DeviceBuf::alloc(4096).unwrap();
    let mut split = DeviceBuf::alloc(4096).unwrap();
    unsafe {
        // Invalid regime (2)
        assert_ne!(
            ffi::barbatos_qwen4_qsa_attn_gate_prefill_slot_dpos_f32(
                dummy.as_ptr() as *const f32,
                dummy.as_ptr() as *const f32,
                dummy.as_ptr() as *const f32,
                dummy.as_ptr(),
                dummy.as_ptr() as *const i32,
                out.as_mut_ptr() as *mut f32,
                split.as_mut_ptr(),
                120,
                2,
                16,
                2,
                256,
                2048,
                stream.raw(),
            ),
            0
        );
        // Invalid rows (<= 8)
        assert_ne!(
            ffi::barbatos_qwen4_qsa_attn_gate_prefill_slot_dpos_f32(
                dummy.as_ptr() as *const f32,
                dummy.as_ptr() as *const f32,
                dummy.as_ptr() as *const f32,
                dummy.as_ptr(),
                dummy.as_ptr() as *const i32,
                out.as_mut_ptr() as *mut f32,
                split.as_mut_ptr(),
                8,
                0,
                16,
                2,
                256,
                2048,
                stream.raw(),
            ),
            0
        );
        // Null slot_dev
        assert_ne!(
            ffi::barbatos_qwen4_qsa_kv_commit_slot_dpos_f32(
                dummy.as_ptr() as *const f32,
                dummy.as_ptr() as *const f32,
                dummy.as_ptr() as *const f32,
                std::ptr::null(),
                dummy.as_ptr() as *const i32,
                16,
                2,
                256,
                64,
                10_000_000.0,
                1e-6,
                stream.raw(),
            ),
            0
        );
        // Null pos_dev
        assert_ne!(
            ffi::barbatos_qwen4_qsa_indexer_prep_slot_dpos_f32(
                dummy.as_ptr() as *const f32,
                dummy.as_ptr() as *const f32,
                dummy.as_ptr() as *const f32,
                dummy.as_ptr() as *const f32,
                out.as_mut_ptr() as *mut f32,
                dummy.as_ptr(),
                std::ptr::null(),
                16,
                64,
                10_000_000.0,
                1e-6,
                stream.raw(),
            ),
            0
        );
    }
}

#[test]
fn cuda_folded_on_device_accept_and_commits_graph_replay() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();
    let mut seed = 0x55AA_33CC_77EE_1122u64;

    let b_len = 4usize;
    let k_steps = 3usize;
    let n_lin = 2usize;
    let nk = 4usize;
    let nv = 8usize;
    let head_dim = 128usize;
    let conv_dim = (nk * 2 + nv) * head_dim; // 2048
    let conv_step_elems = conv_dim * 3;
    let log_row_elems = (nk + nv) * head_dim + 2 * nv;
    let max_snaps = 3usize; // QWEN4_BATCH_SPEC_MAX_K - 1
    let ple_step_elems = 512 * 9;

    // Two disjoint slot sets (A & B) to verify slot-agnostic CUDA graph replay!
    let alloc_set = || {
        let mut ssms = Vec::new();
        let mut convs = Vec::new();
        for _ in 0..n_lin * b_len {
            let mut s = DeviceBuf::alloc(nv * head_dim * head_dim * 4).unwrap();
            let mut c = DeviceBuf::alloc(conv_step_elems * 4).unwrap();
            s.zero_async(&stream).unwrap();
            c.zero_async(&stream).unwrap();
            ssms.push(s);
            convs.push(c);
        }
        let mut ples = Vec::new();
        for _ in 0..b_len {
            let mut p = DeviceBuf::alloc(ple_step_elems * 4).unwrap();
            p.zero_async(&stream).unwrap();
            ples.push(p);
        }
        (ssms, convs, ples)
    };
    let (ssms_a_ref, convs_a_ref, ples_a_ref) = alloc_set();
    let (ssms_a_grp, convs_a_grp, ples_a_grp) = alloc_set();
    let (ssms_b_ref, convs_b_ref, ples_b_ref) = alloc_set();
    let (ssms_b_grp, convs_b_grp, ples_b_grp) = alloc_set();

    let gdn_log_h: Vec<f32> = (0..n_lin * b_len * k_steps * log_row_elems)
        .map(|_| lcg_f32(&mut seed) * 0.2)
        .collect();
    let gdn_conv_snaps_h: Vec<f32> = (0..n_lin * b_len * (k_steps - 1) * conv_step_elems)
        .map(|_| lcg_f32(&mut seed) * 0.3)
        .collect();
    let ple_snaps_h: Vec<f32> = (0..b_len * max_snaps * ple_step_elems)
        .map(|_| lcg_f32(&mut seed) * 0.3)
        .collect();

    let mut d_gdn_log = DeviceBuf::alloc(gdn_log_h.len() * 4).unwrap();
    let mut d_gdn_conv_snaps = DeviceBuf::alloc(gdn_conv_snaps_h.len() * 4).unwrap();
    let mut d_ple_snaps = DeviceBuf::alloc(ple_snaps_h.len() * 4).unwrap();
    d_gdn_log
        .copy_from_host_async(f32_as_bytes(&gdn_log_h), &stream)
        .unwrap();
    d_gdn_conv_snaps
        .copy_from_host_async(f32_as_bytes(&gdn_conv_snaps_h), &stream)
        .unwrap();
    d_ple_snaps
        .copy_from_host_async(f32_as_bytes(&ple_snaps_h), &stream)
        .unwrap();

    let mut d_tok_ids = DeviceBuf::alloc(b_len * k_steps * 4).unwrap();
    let mut d_argmax = DeviceBuf::alloc(b_len * k_steps * 4).unwrap();
    let mut d_keep_ref = DeviceBuf::alloc(b_len * 4).unwrap();
    let mut d_keep_grp = DeviceBuf::alloc(b_len * 4).unwrap();
    let mut d_gdn_ptrs_ref = DeviceBuf::alloc(n_lin * b_len * 2 * 8).unwrap();
    let mut d_gdn_ptrs_grp = DeviceBuf::alloc(n_lin * b_len * 2 * 8).unwrap();
    let mut d_ple_ptrs_ref = DeviceBuf::alloc(b_len * 8).unwrap();
    let mut d_ple_ptrs_grp = DeviceBuf::alloc(b_len * 8).unwrap();

    let stage_ptrs = |ssms: &[DeviceBuf],
                      convs: &[DeviceBuf],
                      ples: &[DeviceBuf],
                      d_gdn: &mut DeviceBuf,
                      d_ple: &mut DeviceBuf| {
        let mut gdn_u = Vec::with_capacity(n_lin * b_len * 2);
        for b in convs {
            gdn_u.push(b.as_ptr() as u64);
        }
        for b in ssms {
            gdn_u.push(b.as_ptr() as u64);
        }
        let ple_u: Vec<u64> = ples.iter().map(|b| b.as_ptr() as u64).collect();
        d_gdn
            .copy_from_host_async(u64_as_bytes(&gdn_u), &stream)
            .unwrap();
        d_ple
            .copy_from_host_async(u64_as_bytes(&ple_u), &stream)
            .unwrap();
    };

    // Case 1 (Slot Set A): keep_lens = [3, 1, 2, 3]
    let toks_a: Vec<i32> = vec![
        10, 20, 30, // lane 0: drafts 20,30 match argmax 20,30 -> keep=3
        10, 99, 88, // lane 1: draft 99 != argmax 40 -> keep=1
        10, 50, 77, // lane 2: draft 50==50, draft 77!=60 -> keep=2
        10, 11, 12, // lane 3: drafts 11,12 match -> keep=3
    ];
    let argmax_a: Vec<i32> = vec![
        20, 30, 31, // lane 0
        40, 41, 42, // lane 1
        50, 60, 61, // lane 2
        11, 12, 13, // lane 3
    ];
    d_tok_ids
        .copy_from_host_async(i32_as_bytes(&toks_a), &stream)
        .unwrap();
    d_argmax
        .copy_from_host_async(i32_as_bytes(&argmax_a), &stream)
        .unwrap();
    stage_ptrs(
        &ssms_a_grp,
        &convs_a_grp,
        &ples_a_grp,
        &mut d_gdn_ptrs_grp,
        &mut d_ple_ptrs_grp,
    );
    stage_ptrs(
        &ssms_a_ref,
        &convs_a_ref,
        &ples_a_ref,
        &mut d_gdn_ptrs_ref,
        &mut d_ple_ptrs_ref,
    );

    // Capture the 4-kernel on-device accept + GDN/PLE commit tail into ONE CUDA Graph!
    stream.sync().unwrap();
    CudaGraphExec::begin_capture(&stream).unwrap();
    check(unsafe {
        ffi::barbatos_qwen4_spec_accept_batch_i32(
            d_tok_ids.as_ptr() as *const i32,
            d_argmax.as_ptr() as *const i32,
            d_keep_grp.as_mut_ptr() as *mut i32,
            b_len as i32,
            k_steps as i32,
            stream.raw(),
        )
    })
    .unwrap();
    check(unsafe {
        ffi::barbatos_qwen4_gdn_commit_batch_all_f32(
            (d_gdn_ptrs_grp.as_ptr() as *const u64).add(n_lin * b_len),
            d_gdn_log.as_ptr() as *const f32,
            d_keep_grp.as_ptr() as *const i32,
            n_lin as i32,
            b_len as i32,
            k_steps as i32,
            nk as i32,
            nv as i32,
            stream.raw(),
        )
    })
    .unwrap();
    check(unsafe {
        ffi::barbatos_qwen4_gdn_conv_commit_batch_all_f32(
            d_gdn_ptrs_grp.as_ptr() as *const u64,
            d_gdn_conv_snaps.as_ptr() as *const f32,
            d_keep_grp.as_ptr() as *const i32,
            n_lin as i32,
            b_len as i32,
            k_steps as i32,
            conv_step_elems as i32,
            stream.raw(),
        )
    })
    .unwrap();
    check(unsafe {
        ffi::barbatos_qwen4_ple_conv_commit_batch_f32(
            d_ple_ptrs_grp.as_ptr() as *const u64,
            d_ple_snaps.as_ptr() as *const f32,
            d_keep_grp.as_ptr() as *const i32,
            b_len as i32,
            k_steps as i32,
            max_snaps as i32,
            ple_step_elems as i32,
            stream.raw(),
        )
    })
    .unwrap();
    let commit_graph = CudaGraphExec::end_capture(&stream).unwrap();
    commit_graph.launch(&stream).unwrap();

    // Eager reference for Slot Set A
    check(unsafe {
        ffi::barbatos_qwen4_spec_accept_batch_i32(
            d_tok_ids.as_ptr() as *const i32,
            d_argmax.as_ptr() as *const i32,
            d_keep_ref.as_mut_ptr() as *mut i32,
            b_len as i32,
            k_steps as i32,
            stream.raw(),
        )
    })
    .unwrap();
    check(unsafe {
        ffi::barbatos_qwen4_gdn_commit_batch_all_f32(
            (d_gdn_ptrs_ref.as_ptr() as *const u64).add(n_lin * b_len),
            d_gdn_log.as_ptr() as *const f32,
            d_keep_ref.as_ptr() as *const i32,
            n_lin as i32,
            b_len as i32,
            k_steps as i32,
            nk as i32,
            nv as i32,
            stream.raw(),
        )
    })
    .unwrap();
    check(unsafe {
        ffi::barbatos_qwen4_gdn_conv_commit_batch_all_f32(
            d_gdn_ptrs_ref.as_ptr() as *const u64,
            d_gdn_conv_snaps.as_ptr() as *const f32,
            d_keep_ref.as_ptr() as *const i32,
            n_lin as i32,
            b_len as i32,
            k_steps as i32,
            conv_step_elems as i32,
            stream.raw(),
        )
    })
    .unwrap();
    check(unsafe {
        ffi::barbatos_qwen4_ple_conv_commit_batch_f32(
            d_ple_ptrs_ref.as_ptr() as *const u64,
            d_ple_snaps.as_ptr() as *const f32,
            d_keep_ref.as_ptr() as *const i32,
            b_len as i32,
            k_steps as i32,
            max_snaps as i32,
            ple_step_elems as i32,
            stream.raw(),
        )
    })
    .unwrap();

    assert_eq!(read_i32(&d_keep_grp, b_len, &stream), vec![3, 1, 2, 3]);
    assert_eq!(
        read_i32(&d_keep_grp, b_len, &stream),
        read_i32(&d_keep_ref, b_len, &stream)
    );
    for i in 0..n_lin * b_len {
        assert_eq!(
            max_abs_diff(
                &read_f32(&ssms_a_ref[i], nv * head_dim * head_dim, &stream),
                &read_f32(&ssms_a_grp[i], nv * head_dim * head_dim, &stream),
            ),
            0.0
        );
        assert_eq!(
            max_abs_diff(
                &read_f32(&convs_a_ref[i], conv_step_elems, &stream),
                &read_f32(&convs_a_grp[i], conv_step_elems, &stream),
            ),
            0.0
        );
    }
    for i in 0..b_len {
        assert_eq!(
            max_abs_diff(
                &read_f32(&ples_a_ref[i], ple_step_elems, &stream),
                &read_f32(&ples_a_grp[i], ple_step_elems, &stream),
            ),
            0.0
        );
    }

    // Case 2: Replay SAME graph with DIFFERENT keep_lens [1, 3, 1, 2] AND DIFFERENT Slot Set B!
    let toks_b: Vec<i32> = vec![
        1, 2, 3, // lane 0: 2 != 9 -> keep=1
        1, 20, 30, // lane 1: 20==20, 30==30 -> keep=3
        1, 7, 8, // lane 2: 7 != 6 -> keep=1
        1, 40, 50, // lane 3: 40==40, 50!=51 -> keep=2
    ];
    let argmax_b: Vec<i32> = vec![
        9, 9, 9, // lane 0
        20, 30, 31, // lane 1
        6, 6, 6, // lane 2
        40, 51, 52, // lane 3
    ];
    d_tok_ids
        .copy_from_host_async(i32_as_bytes(&toks_b), &stream)
        .unwrap();
    d_argmax
        .copy_from_host_async(i32_as_bytes(&argmax_b), &stream)
        .unwrap();
    stage_ptrs(
        &ssms_b_grp,
        &convs_b_grp,
        &ples_b_grp,
        &mut d_gdn_ptrs_grp,
        &mut d_ple_ptrs_grp,
    );
    stage_ptrs(
        &ssms_b_ref,
        &convs_b_ref,
        &ples_b_ref,
        &mut d_gdn_ptrs_ref,
        &mut d_ple_ptrs_ref,
    );
    commit_graph.launch(&stream).unwrap();

    check(unsafe {
        ffi::barbatos_qwen4_spec_accept_batch_i32(
            d_tok_ids.as_ptr() as *const i32,
            d_argmax.as_ptr() as *const i32,
            d_keep_ref.as_mut_ptr() as *mut i32,
            b_len as i32,
            k_steps as i32,
            stream.raw(),
        )
    })
    .unwrap();
    check(unsafe {
        ffi::barbatos_qwen4_gdn_commit_batch_all_f32(
            (d_gdn_ptrs_ref.as_ptr() as *const u64).add(n_lin * b_len),
            d_gdn_log.as_ptr() as *const f32,
            d_keep_ref.as_ptr() as *const i32,
            n_lin as i32,
            b_len as i32,
            k_steps as i32,
            nk as i32,
            nv as i32,
            stream.raw(),
        )
    })
    .unwrap();
    check(unsafe {
        ffi::barbatos_qwen4_gdn_conv_commit_batch_all_f32(
            d_gdn_ptrs_ref.as_ptr() as *const u64,
            d_gdn_conv_snaps.as_ptr() as *const f32,
            d_keep_ref.as_ptr() as *const i32,
            n_lin as i32,
            b_len as i32,
            k_steps as i32,
            conv_step_elems as i32,
            stream.raw(),
        )
    })
    .unwrap();
    check(unsafe {
        ffi::barbatos_qwen4_ple_conv_commit_batch_f32(
            d_ple_ptrs_ref.as_ptr() as *const u64,
            d_ple_snaps.as_ptr() as *const f32,
            d_keep_ref.as_ptr() as *const i32,
            b_len as i32,
            k_steps as i32,
            max_snaps as i32,
            ple_step_elems as i32,
            stream.raw(),
        )
    })
    .unwrap();
    assert_eq!(read_i32(&d_keep_grp, b_len, &stream), vec![1, 3, 1, 2]);
    for i in 0..n_lin * b_len {
        assert_eq!(
            max_abs_diff(
                &read_f32(&ssms_b_ref[i], nv * head_dim * head_dim, &stream),
                &read_f32(&ssms_b_grp[i], nv * head_dim * head_dim, &stream),
            ),
            0.0
        );
        assert_eq!(
            max_abs_diff(
                &read_f32(&convs_b_ref[i], conv_step_elems, &stream),
                &read_f32(&convs_b_grp[i], conv_step_elems, &stream),
            ),
            0.0
        );
    }
    for i in 0..b_len {
        assert_eq!(
            max_abs_diff(
                &read_f32(&ples_b_ref[i], ple_step_elems, &stream),
                &read_f32(&ples_b_grp[i], ple_step_elems, &stream),
            ),
            0.0
        );
    }

    // Also verify rejection-verify (`barbatos_spec_reject_verify_f32`) + commits capture & replay!
    let vocab = 128usize;
    let total_rows = b_len * k_steps;
    let total_drafts = b_len * (k_steps - 1);
    let logits_h: Vec<f32> = (0..total_rows * vocab)
        .map(|i| if i % vocab == 5 { 10.0 } else { -2.0 })
        .collect();
    let draft_ids_h: Vec<i32> = vec![5; total_drafts];
    let mut q_ids_h = vec![-1i32; total_drafts * 16];
    let mut q_probs_h = vec![0.0f32; total_drafts * 16];
    for d in 0..total_drafts {
        q_ids_h[d * 16] = 5;
        q_probs_h[d * 16] = 1.0;
    }
    let sp_h = vec![
        SampleParamsGpu {
            inv_temp: 1.0,
            top_p: 1.0,
            min_p: 0.0,
            top_k: 0,
            seed: 42,
        };
        total_rows
    ];
    let mut d_vlogits = DeviceBuf::alloc(logits_h.len() * 4).unwrap();
    let mut d_dids = DeviceBuf::alloc(draft_ids_h.len() * 4).unwrap();
    let mut d_qids = DeviceBuf::alloc(q_ids_h.len() * 4).unwrap();
    let mut d_qprobs = DeviceBuf::alloc(q_probs_h.len() * 4).unwrap();
    let mut d_sp = DeviceBuf::alloc(total_rows * std::mem::size_of::<SampleParamsGpu>()).unwrap();
    let mut d_out_toks_grp = DeviceBuf::alloc(total_rows * 4).unwrap();
    let mut d_out_toks_ref = DeviceBuf::alloc(total_rows * 4).unwrap();
    d_vlogits
        .copy_from_host_async(f32_as_bytes(&logits_h), &stream)
        .unwrap();
    d_dids
        .copy_from_host_async(i32_as_bytes(&draft_ids_h), &stream)
        .unwrap();
    d_qids
        .copy_from_host_async(i32_as_bytes(&q_ids_h), &stream)
        .unwrap();
    d_qprobs
        .copy_from_host_async(f32_as_bytes(&q_probs_h), &stream)
        .unwrap();
    d_sp.copy_from_host_async(
        unsafe {
            std::slice::from_raw_parts(
                sp_h.as_ptr() as *const u8,
                total_rows * std::mem::size_of::<SampleParamsGpu>(),
            )
        },
        &stream,
    )
    .unwrap();

    stream.sync().unwrap();
    CudaGraphExec::begin_capture(&stream).unwrap();
    check(unsafe {
        ffi::barbatos_spec_reject_verify_f32(
            d_vlogits.as_ptr() as *const f32,
            d_dids.as_ptr() as *const i32,
            d_qids.as_ptr() as *const i32,
            d_qprobs.as_ptr() as *const f32,
            std::ptr::null(),
            d_sp.as_ptr(),
            b_len as i32,
            k_steps as i32,
            vocab as i32,
            d_out_toks_grp.as_mut_ptr() as *mut i32,
            d_keep_grp.as_mut_ptr() as *mut i32,
            stream.raw(),
        )
    })
    .unwrap();
    check(unsafe {
        ffi::barbatos_qwen4_gdn_commit_batch_all_f32(
            (d_gdn_ptrs_grp.as_ptr() as *const u64).add(n_lin * b_len),
            d_gdn_log.as_ptr() as *const f32,
            d_keep_grp.as_ptr() as *const i32,
            n_lin as i32,
            b_len as i32,
            k_steps as i32,
            nk as i32,
            nv as i32,
            stream.raw(),
        )
    })
    .unwrap();
    let reject_graph = CudaGraphExec::end_capture(&stream).unwrap();
    reject_graph.launch(&stream).unwrap();
    check(unsafe {
        ffi::barbatos_spec_reject_verify_f32(
            d_vlogits.as_ptr() as *const f32,
            d_dids.as_ptr() as *const i32,
            d_qids.as_ptr() as *const i32,
            d_qprobs.as_ptr() as *const f32,
            std::ptr::null(),
            d_sp.as_ptr(),
            b_len as i32,
            k_steps as i32,
            vocab as i32,
            d_out_toks_ref.as_mut_ptr() as *mut i32,
            d_keep_ref.as_mut_ptr() as *mut i32,
            stream.raw(),
        )
    })
    .unwrap();
    assert_eq!(
        read_i32(&d_keep_grp, b_len, &stream),
        read_i32(&d_keep_ref, b_len, &stream)
    );
    assert_eq!(
        read_i32(&d_out_toks_grp, total_rows, &stream),
        read_i32(&d_out_toks_ref, total_rows, &stream)
    );
}

#[test]
fn cuda_dflash2_commit_taps_fixed_stride_graph_replay() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();
    let mut seed = 0xDEAD_BEEF_1357_2468u64;

    let n_layers = 5usize;
    let ring_stride = 24usize; // QDF2_MAX_COMMIT_LANES
    let total_rows = 4usize;
    let cap = 64usize;
    let kv_heads = 2usize;
    let head_dim = 128usize;
    let kv_dim = kv_heads * head_dim; // 256
    let eps = 1e-6f32;
    let rope_theta = 10_000_000.0f32;

    let kb_h: Vec<f32> = (0..n_layers * total_rows * kv_dim)
        .map(|_| lcg_f32(&mut seed) * 0.5)
        .collect();
    let vb_h: Vec<f32> = (0..n_layers * total_rows * kv_dim)
        .map(|_| lcg_f32(&mut seed) * 0.5)
        .collect();
    let mut d_kb = DeviceBuf::alloc(kb_h.len() * 4).unwrap();
    let mut d_vb = DeviceBuf::alloc(vb_h.len() * 4).unwrap();
    d_kb.copy_from_host_async(f32_as_bytes(&kb_h), &stream)
        .unwrap();
    d_vb.copy_from_host_async(f32_as_bytes(&vb_h), &stream)
        .unwrap();

    let mut k_norms = Vec::new();
    let mut k_norm_ptrs_h = Vec::new();
    for _ in 0..n_layers {
        let kn: Vec<f32> = (0..head_dim)
            .map(|_| 0.8 + 0.3 * lcg_f32(&mut seed))
            .collect();
        let mut d_kn = DeviceBuf::alloc(head_dim * 4).unwrap();
        d_kn.copy_from_host_async(f32_as_bytes(&kn), &stream)
            .unwrap();
        k_norm_ptrs_h.push(d_kn.as_ptr() as u64);
        k_norms.push(d_kn);
    }
    let mut d_k_norm_ptrs = DeviceBuf::alloc(n_layers * 8).unwrap();
    d_k_norm_ptrs
        .copy_from_host_async(u64_as_bytes(&k_norm_ptrs_h), &stream)
        .unwrap();

    let ring_bytes = cap * kv_dim * 2;
    let alloc_rings = |n_lanes: usize| -> (Vec<DeviceBuf>, Vec<DeviceBuf>) {
        let mut ks = Vec::new();
        let mut vs = Vec::new();
        for _ in 0..n_layers * n_lanes {
            let mut k = DeviceBuf::alloc(ring_bytes).unwrap();
            let mut v = DeviceBuf::alloc(ring_bytes).unwrap();
            k.zero_async(&stream).unwrap();
            v.zero_async(&stream).unwrap();
            ks.push(k);
            vs.push(v);
        }
        (ks, vs)
    };
    let (k_a_grp, v_a_grp) = alloc_rings(2);
    let (k_a_ref, v_a_ref) = alloc_rings(2);
    let (k_b_grp, v_b_grp) = alloc_rings(4);
    let (k_b_ref, v_b_ref) = alloc_rings(4);

    let mut d_meta = DeviceBuf::alloc(total_rows * 3 * 4).unwrap();
    let mut d_k_rings_grp = DeviceBuf::alloc(n_layers * ring_stride * 8).unwrap();
    let mut d_v_rings_grp = DeviceBuf::alloc(n_layers * ring_stride * 8).unwrap();
    let mut d_k_rings_ref = DeviceBuf::alloc(n_layers * ring_stride * 8).unwrap();
    let mut d_v_rings_ref = DeviceBuf::alloc(n_layers * ring_stride * 8).unwrap();

    // Capture ONE graph with fixed ring_stride = 24 for batch = 2 (total_rows = 4)!
    let meta_a: Vec<i32> = vec![
        0, 5, 0, // row 0 -> pos 5, lane 0
        1, 6, 0, // row 1 -> pos 6, lane 0
        2, 12, 1, // row 2 -> pos 12, lane 1
        3, 13, 1, // row 3 -> pos 13, lane 1
    ];
    d_meta
        .copy_from_host_async(i32_as_bytes(&meta_a), &stream)
        .unwrap();
    let mut kr_a = vec![0u64; n_layers * ring_stride];
    let mut vr_a = vec![0u64; n_layers * ring_stride];
    let mut kr_a_ref = vec![0u64; n_layers * 2];
    let mut vr_a_ref = vec![0u64; n_layers * 2];
    for l in 0..n_layers {
        for bi in 0..ring_stride {
            let src = bi.min(1);
            kr_a[l * ring_stride + bi] = k_a_grp[l * 2 + src].as_ptr() as u64;
            vr_a[l * ring_stride + bi] = v_a_grp[l * 2 + src].as_ptr() as u64;
        }
        for bi in 0..2 {
            kr_a_ref[l * 2 + bi] = k_a_ref[l * 2 + bi].as_ptr() as u64;
            vr_a_ref[l * 2 + bi] = v_a_ref[l * 2 + bi].as_ptr() as u64;
        }
    }
    d_k_rings_grp
        .copy_from_host_async(u64_as_bytes(&kr_a), &stream)
        .unwrap();
    d_v_rings_grp
        .copy_from_host_async(u64_as_bytes(&vr_a), &stream)
        .unwrap();
    d_k_rings_ref
        .copy_from_host_async(u64_as_bytes(&kr_a_ref), &stream)
        .unwrap();
    d_v_rings_ref
        .copy_from_host_async(u64_as_bytes(&vr_a_ref), &stream)
        .unwrap();

    stream.sync().unwrap();
    CudaGraphExec::begin_capture(&stream).unwrap();
    check(unsafe {
        ffi::barbatos_qdf2_kv_commit_all_layers_batch(
            d_kb.as_ptr() as *const f32,
            d_vb.as_ptr() as *const f32,
            d_k_norm_ptrs.as_ptr() as *const u64,
            eps,
            rope_theta,
            d_meta.as_ptr() as *const i32,
            d_k_rings_grp.as_ptr() as *const u64,
            d_v_rings_grp.as_ptr() as *const u64,
            n_layers as i32,
            ring_stride as i32,
            total_rows as i32,
            cap as i32,
            stream.raw(),
        )
    })
    .unwrap();
    let commit_taps_graph = CudaGraphExec::end_capture(&stream).unwrap();
    commit_taps_graph.launch(&stream).unwrap();

    check(unsafe {
        ffi::barbatos_qdf2_kv_commit_all_layers_batch(
            d_kb.as_ptr() as *const f32,
            d_vb.as_ptr() as *const f32,
            d_k_norm_ptrs.as_ptr() as *const u64,
            eps,
            rope_theta,
            d_meta.as_ptr() as *const i32,
            d_k_rings_ref.as_ptr() as *const u64,
            d_v_rings_ref.as_ptr() as *const u64,
            n_layers as i32,
            2,
            total_rows as i32,
            cap as i32,
            stream.raw(),
        )
    })
    .unwrap();

    let assert_rings_eq = |a: &[DeviceBuf], b: &[DeviceBuf]| {
        assert_eq!(a.len(), b.len());
        let mut ra = vec![0u8; ring_bytes];
        let mut rb = vec![0u8; ring_bytes];
        for i in 0..a.len() {
            a[i].copy_to_host_async(&mut ra, &stream).unwrap();
            b[i].copy_to_host_async(&mut rb, &stream).unwrap();
            stream.sync().unwrap();
            assert_eq!(ra, rb, "ring buffer {i} mismatch");
        }
    };
    assert_rings_eq(&k_a_ref, &k_a_grp);
    assert_rings_eq(&v_a_ref, &v_a_grp);

    // Replay the EXACT SAME CUDA Graph for batch = 4 (total_rows = 4, Slot Set B)!
    let meta_b: Vec<i32> = vec![
        0, 1, 0, // lane 0
        1, 9, 1, // lane 1
        2, 17, 2, // lane 2
        3, 33, 3, // lane 3
    ];
    d_meta
        .copy_from_host_async(i32_as_bytes(&meta_b), &stream)
        .unwrap();
    let mut kr_b = vec![0u64; n_layers * ring_stride];
    let mut vr_b = vec![0u64; n_layers * ring_stride];
    let mut kr_b_ref = vec![0u64; n_layers * 4];
    let mut vr_b_ref = vec![0u64; n_layers * 4];
    for l in 0..n_layers {
        for bi in 0..ring_stride {
            let src = bi.min(3);
            kr_b[l * ring_stride + bi] = k_b_grp[l * 4 + src].as_ptr() as u64;
            vr_b[l * ring_stride + bi] = v_b_grp[l * 4 + src].as_ptr() as u64;
        }
        for bi in 0..4 {
            kr_b_ref[l * 4 + bi] = k_b_ref[l * 4 + bi].as_ptr() as u64;
            vr_b_ref[l * 4 + bi] = v_b_ref[l * 4 + bi].as_ptr() as u64;
        }
    }
    d_k_rings_grp
        .copy_from_host_async(u64_as_bytes(&kr_b), &stream)
        .unwrap();
    d_v_rings_grp
        .copy_from_host_async(u64_as_bytes(&vr_b), &stream)
        .unwrap();
    d_k_rings_ref
        .copy_from_host_async(u64_as_bytes(&kr_b_ref), &stream)
        .unwrap();
    d_v_rings_ref
        .copy_from_host_async(u64_as_bytes(&vr_b_ref), &stream)
        .unwrap();

    commit_taps_graph.launch(&stream).unwrap();
    check(unsafe {
        ffi::barbatos_qdf2_kv_commit_all_layers_batch(
            d_kb.as_ptr() as *const f32,
            d_vb.as_ptr() as *const f32,
            d_k_norm_ptrs.as_ptr() as *const u64,
            eps,
            rope_theta,
            d_meta.as_ptr() as *const i32,
            d_k_rings_ref.as_ptr() as *const u64,
            d_v_rings_ref.as_ptr() as *const u64,
            n_layers as i32,
            4,
            total_rows as i32,
            cap as i32,
            stream.raw(),
        )
    })
    .unwrap();
    assert_rings_eq(&k_b_ref, &k_b_grp);
    assert_rings_eq(&v_b_ref, &v_b_grp);
    let _ = k_norms;
}
