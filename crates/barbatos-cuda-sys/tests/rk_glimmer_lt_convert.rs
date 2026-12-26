//! Weight conversion through the host entry points, which the kernel-level parity test bypasses.
#![cfg(feature = "rust-kernels")]
use barbatos_cuda_sys::ffi::glimmer_cublaslt as cpp;
use barbatos_cuda_sys::rk::{self, glimmer_cublaslt as rust};
use barbatos_cuda_sys::{check, init_device, CudaStream, DeviceBuf};

fn upload(s: &CudaStream, bytes: &[u8]) -> DeviceBuf {
    let mut b = DeviceBuf::alloc(bytes.len()).unwrap();
    b.copy_from_host_async(bytes, s).unwrap();
    s.sync().unwrap();
    b
}

fn download(s: &CudaStream, b: &DeviceBuf) -> Vec<u8> {
    let mut v = vec![0; b.bytes()];
    b.copy_to_host_async(&mut v, s).unwrap();
    s.sync().unwrap();
    v
}

/// The last shape is the real LM head, whose grid is larger than 65535 blocks.
///
/// Row counts that are not a multiple of 128 leave padding in the scale layout. The buffers start
/// dirty, so padding that is not cleared shows up.
#[test]
#[ignore = "requires Blackwell GPU"]
fn convert_weight_matches_and_clears_padding() {
    init_device(0).unwrap();
    rk::preload().unwrap();
    let s = CudaStream::new().unwrap();
    for (out_dim, in_dim) in [
        (128i32, 6656i32),
        (192, 6656),
        (1, 64),
        (130, 4096),
        (202_048, 6656),
    ] {
        let n = out_dim as usize * in_dim as usize / 64 * 36;
        let w = upload(
            &s,
            &(0..n)
                .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
                .collect::<Vec<_>>(),
        );
        // SAFETY: size queries take only scalars.
        let (nc, ns) = unsafe {
            (
                cpp::barbatos_glimmer_lt_weight_codes_bytes(out_dim, in_dim),
                cpp::barbatos_glimmer_lt_weight_scales_bytes(out_dim, in_dim),
            )
        };
        let run = |ported: bool| {
            let (codes, scales) = (upload(&s, &vec![0xa5; nc]), upload(&s, &vec![0xa5; ns]));
            let (c, sc) = (
                codes.as_ptr().cast_mut().cast(),
                scales.as_ptr().cast_mut().cast(),
            );
            // SAFETY: the buffers have the sizes the C ABI reports for this shape.
            let rc = unsafe {
                if ported {
                    rust::barbatos_glimmer_lt_convert_weight(
                        w.as_ptr(),
                        c,
                        sc,
                        out_dim,
                        in_dim,
                        s.raw(),
                    )
                } else {
                    cpp::barbatos_glimmer_lt_convert_weight(
                        w.as_ptr(),
                        c,
                        sc,
                        out_dim,
                        in_dim,
                        s.raw(),
                    )
                }
            };
            check(rc).unwrap();
            (download(&s, &codes), download(&s, &scales))
        };
        let (a, b) = (run(false), run(true));
        let row = in_dim as usize / 2;
        let bad_rows: Vec<usize> = (0..out_dim as usize)
            .filter(|&i| a.0[i * row..][..row] != b.0[i * row..][..row])
            .collect();
        assert!(
            bad_rows.is_empty(),
            "{out_dim}x{in_dim}: {} rows differ, first {}",
            bad_rows.len(),
            bad_rows[0]
        );
        let bad = a.1.iter().zip(&b.1).filter(|(x, y)| x != y).count();
        assert_eq!(
            bad, 0,
            "{out_dim}x{in_dim}: {bad} of {ns} scale bytes differ"
        );
    }
}
