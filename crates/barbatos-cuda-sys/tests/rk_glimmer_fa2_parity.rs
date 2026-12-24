#![cfg(feature = "rust-kernels")]
use barbatos_cuda_sys::ffi::glimmer_fa2 as cpp;
use barbatos_cuda_sys::rk::{self, glimmer_fa2 as rust};
use barbatos_cuda_sys::{check, init_device, CudaStream, DeviceBuf};

fn up<T: Copy>(s: &CudaStream, v: &[T]) -> DeviceBuf {
    let n = std::mem::size_of_val(v);
    let mut b = DeviceBuf::alloc(n.max(16)).unwrap();
    // SAFETY: plain numeric data.
    let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), n) };
    b.copy_from_host_async(bytes, s).unwrap();
    s.sync().unwrap();
    b
}

struct Rng(u64);
impl Rng {
    fn u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f32 {
        (self.u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn normal(&mut self) -> f32 {
        let r = (-2.0 * (self.unit() + 1e-7).ln()).sqrt();
        r * (std::f32::consts::TAU * self.unit()).cos()
    }
    fn normals(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.normal() * scale).collect()
    }
    fn bf16s(&mut self, n: usize, scale: f32) -> Vec<u16> {
        (0..n)
            .map(|_| ((self.normal() * scale).to_bits() >> 16) as u16)
            .collect()
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[allow(dead_code)]
pub enum Api {
    Packed,
    Slot,
    Split,
    Verify,
}

pub fn setup() -> CudaStream {
    init_device(0).unwrap();
    rk::preload().unwrap();
    // SAFETY: device is initialized; prewarm has no pointer arguments.
    unsafe {
        for rc in [
            cpp::barbatos_glimmer_fa2_prewarm(),
            cpp::barbatos_glimmer_fa2_prewarm(),
            rust::barbatos_glimmer_fa2_prewarm(),
        ] {
            check(rc).unwrap();
        }
    }
    CudaStream::new().unwrap()
}

#[allow(clippy::too_many_arguments)]
pub fn case(
    s: &CudaStream,
    api: Api,
    len: i32,
    start: i32,
    swa: i32,
    nv: i32,
    splits: i32,
    run: impl FnOnce(&str, &DeviceBuf, &DeviceBuf, &dyn Fn(bool) -> i32),
) {
    let runs = if matches!(api, Api::Packed | Api::Verify) {
        2
    } else {
        1
    };
    let rows = runs * len;
    let cap = if swa != 0 { 2560 } else { start + len };
    let name = format!("{api:?} {runs}x{len} pos={start} swa={swa} nvfp4={nv} splits={splits}");
    // SAFETY: size queries take only scalar arguments.
    let size = unsafe {
        let n = cpp::barbatos_glimmer_fa2_splitk_scratch_bytes(rows, 32, splits);
        assert_eq!(
            n,
            cpp::barbatos_glimmer_fa2_splitk_scratch_bytes(rows, 32, splits)
        );
        assert_eq!(
            n,
            rust::barbatos_glimmer_fa2_splitk_scratch_bytes(rows, 32, splits)
        );
        n
    };
    let n = rows as usize * 32 * 128;
    assert!(size + 12 * n + 4 * cap as usize * 512 + 4096 < 1_000_000_000);
    let mut rng = Rng(42);
    let q = up(s, &rng.normals(n, 0.7));
    let gate = up(s, &rng.normals(n, 1.0));
    let mut cache = || {
        let heads = cap as usize * 2;
        if nv == 0 {
            return up(s, &rng.bf16s(heads * 128, 0.5));
        }
        let mut data = vec![0u8; heads * 72];
        for head in data.as_chunks_mut::<72>().0 {
            for scale in &mut head[..8] {
                *scale = 0x20 + (rng.u64() as u8 & 7);
            }
            for code in &mut head[8..] {
                *code = rng.u64() as u8;
            }
        }
        up(s, &data)
    };
    let (k, v, k2, v2) = (cache(), cache(), cache(), cache());
    let kt = up(s, &[k.as_ptr() as u64, k2.as_ptr() as u64]);
    let vt = up(s, &[v.as_ptr() as u64, v2.as_ptr() as u64]);
    let ids = up(s, &(0..rows).map(|i| i / len).collect::<Vec<_>>());
    let pos = up(
        s,
        &(0..rows)
            .map(|i| start.saturating_sub(97 * (i / len)).max(0) + i % len)
            .collect::<Vec<_>>(),
    );
    let out = up(s, &vec![0xffu8; n * 4]);
    let scratch = up(s, &vec![0xa5u8; size]);
    let launch = |ported: bool| {
        macro_rules! dispatch {($f:ident,$($a:expr),*)=>{{
// SAFETY: contiguous device buffers and both slot tables live through synchronized replay.
unsafe {if ported {rust::$f($($a),*)}else{cpp::$f($($a),*)}}
}}}
        let dst = out.as_ptr().cast_mut().cast();
        let tmp = scratch.as_ptr().cast_mut().cast();
        let scale = 1.0 / 128f32.sqrt();
        match api {
            Api::Packed => dispatch!(
                barbatos_glimmer_fa2_prefill_gate_f32,
                q.as_ptr().cast(),
                gate.as_ptr().cast(),
                ids.as_ptr().cast(),
                pos.as_ptr().cast(),
                kt.as_ptr().cast(),
                vt.as_ptr().cast(),
                dst,
                rows,
                32,
                2,
                128,
                scale,
                swa,
                2048,
                cap,
                nv,
                s.raw()
            ),
            Api::Slot => dispatch!(
                barbatos_glimmer_fa2_prefill_slot_gate_f32,
                q.as_ptr().cast(),
                gate.as_ptr().cast(),
                0,
                start,
                k.as_ptr().cast(),
                v.as_ptr().cast(),
                dst,
                rows,
                32,
                2,
                128,
                scale,
                swa,
                2048,
                cap,
                nv,
                s.raw()
            ),
            Api::Split => dispatch!(
                barbatos_glimmer_fa2_prefill_slot_splitk_gate_f32,
                q.as_ptr().cast(),
                gate.as_ptr().cast(),
                0,
                start,
                k.as_ptr().cast(),
                v.as_ptr().cast(),
                dst,
                rows,
                32,
                2,
                128,
                scale,
                swa,
                2048,
                cap,
                nv,
                tmp,
                splits,
                s.raw()
            ),
            Api::Verify => dispatch!(
                barbatos_glimmer_fa2_verify_splitk_gate_f32,
                q.as_ptr().cast(),
                gate.as_ptr().cast(),
                ids.as_ptr().cast(),
                pos.as_ptr().cast(),
                kt.as_ptr().cast(),
                vt.as_ptr().cast(),
                dst,
                runs,
                len,
                32,
                2,
                128,
                scale,
                swa,
                2048,
                cap,
                nv,
                tmp,
                splits,
                s.raw()
            ),
        }
    };
    run(&name, &out, &scratch, &launch);
}

#[allow(dead_code)]
pub fn snapshot(s: &CudaStream, b: &DeviceBuf) -> Vec<u8> {
    let mut data = vec![0; b.bytes()];
    b.copy_to_host_async(&mut data, s).unwrap();
    s.sync().unwrap();
    data
}

#[test]
#[ignore = "requires Blackwell GPU"]
fn fa2_parity() {
    use Api::*;
    let s = setup();
    for swa in [0, 1] {
        for nv in [0, 1] {
            for api in [Packed, Slot, Split, Verify] {
                for (len, start, splits) in [
                    (1, 0, 1),
                    (1, 4097, 16),
                    (7, 2558, 1),
                    (13, 2558, 16),
                    (5, 32, 8),
                ] {
                    let splits = if matches!(api, Packed | Slot) {
                        1
                    } else {
                        splits
                    };
                    let mut reference = None;
                    for pass in 0..3 {
                        // Recreate all buffers from the same seed so stale writes cannot mask differences.
                        case(
                            &s,
                            api,
                            len,
                            start,
                            swa,
                            nv,
                            splits,
                            |name, out, tmp, launch| {
                                check(launch(pass == 2))
                                    .unwrap_or_else(|e| panic!("{name} pass {pass}: {e}"));
                                let data = [snapshot(&s, out), snapshot(&s, tmp)];
                                if let Some(expected) = reference.as_ref() {
                                    for (i, (a, b)) in data.iter().zip(expected).enumerate() {
                                        if let Some(j) = a.iter().zip(b).position(|(x, y)| x != y) {
                                            panic!(
                                                "{name} {} {} byte {j}",
                                                if pass == 1 {
                                                    "C++ nondeterminism"
                                                } else {
                                                    "Rust mismatch"
                                                },
                                                ["output", "scratch"][i]
                                            );
                                        }
                                    }
                                } else {
                                    reference = Some(data);
                                }
                            },
                        );
                    }
                }
            }
        }
    }
}
