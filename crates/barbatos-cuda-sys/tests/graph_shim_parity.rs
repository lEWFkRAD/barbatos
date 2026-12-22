//! Parity gate for the pure-Rust CUDA graph shim (`crate::graph_rust`)
//! against the C shim (`ffi::barbatos_graph_*`).
//!
//! Captures the same deterministic kernel (bf16 -> f32 conversion) through
//! each path, replays it 3 times, and requires bit-exact equality with the
//! eager result and with each other.
use std::ffi::c_void;

use barbatos_cuda_sys::ffi;
use barbatos_cuda_sys::graph_rust;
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

#[test]
#[ignore = "requires GPU"]
fn rust_graph_shim_matches_c_shim() {
    init_device(0).unwrap();
    let s = CudaStream::new().unwrap();
    let n: i64 = 1 << 16;
    // Varied bf16 bit patterns (finite values only matter for equality;
    // conversion is a pure bit transform either way).
    let input: Vec<u8> = (0..n as u32)
        .flat_map(|i| (0x3c00u32.wrapping_add(i.wrapping_mul(7) % 0x400) as u16).to_le_bytes())
        .collect();
    let input_buf = upload(&s, &input);

    let convert = |out: &DeviceBuf, s: &CudaStream| unsafe {
        check(ffi::barbatos_glimmer_bf16_to_f32(
            input_buf.as_ptr() as *const u16,
            out.as_ptr() as *mut f32,
            n,
            s.raw(),
        ))
        .unwrap();
    };

    // Eager reference.
    let eager_out = upload(&s, &vec![0xa5; n as usize * 4]);
    convert(&eager_out, &s);
    s.sync().unwrap();
    let eager = download(&s, &eager_out);

    // Capture + 3 replays through one shim path. `rust_path` selects the
    // pure-Rust runtime calls over the C shim.
    let run_graph = |rust_path: bool| -> Vec<u8> {
        let out = upload(&s, &vec![0xa5; n as usize * 4]);
        unsafe {
            if rust_path {
                graph_rust::begin_capture(s.raw()).unwrap();
            } else {
                check(ffi::barbatos_graph_begin_capture(s.raw())).unwrap();
            }
            convert(&out, &s);
            let exec: *mut c_void = if rust_path {
                graph_rust::end_capture(s.raw()).unwrap()
            } else {
                let mut raw: *mut c_void = std::ptr::null_mut();
                check(ffi::barbatos_graph_end_capture(s.raw(), &mut raw)).unwrap();
                raw
            };
            assert!(!exec.is_null());
            for _ in 0..3 {
                if rust_path {
                    graph_rust::launch(exec, s.raw()).unwrap();
                } else {
                    check(ffi::barbatos_graph_launch(exec, s.raw())).unwrap();
                }
            }
            s.sync().unwrap();
            if rust_path {
                graph_rust::destroy(exec).unwrap();
            } else {
                check(ffi::barbatos_graph_destroy(exec)).unwrap();
            }
        }
        download(&s, &out)
    };

    let via_c = run_graph(false);
    let via_rust = run_graph(true);
    assert_eq!(via_c, eager, "C-shim graph replay differs from eager");
    assert_eq!(via_rust, eager, "Rust-shim graph replay differs from eager");
    assert_eq!(via_rust, via_c, "Rust-shim and C-shim graph replays differ");
}
