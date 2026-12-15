#![cfg(target_os = "linux")]
mod common;

use barbatos_cuda_sys::ffi::{
    barbatos_qwen4_qsa_prep_all_packed_f32, barbatos_qwen4_qsa_prep_all_packed_nvfp4_f32,
};
use barbatos_cuda_sys::*;
use common::f32_as_bytes;
use std::ffi::c_void;

// Modest dimensions keep the whole harness under ~15 MiB of VRAM.
const NH: usize = 4;
const NHKV: usize = 2;
const HD: usize = 256;
const NROT: usize = 64;
const MAX_CTX: usize = 64;
const ROPE_THETA: f32 = 1_000_000.0;
const EPS: f32 = 1e-6;
const MAX_ROWS: usize = 24;
const N_LANES: usize = 16;

const Q_ROW: usize = NH * 2 * HD;
const KV_ROW: usize = NHKV * HD;
const IDXQ_ROW: usize = 512;
const IDXK_ROW: usize = 128;
const Q_OUT_ROW: usize = NH * HD;
const IDXQ_OUT_ROW: usize = 512;
const RAW_BYTES: usize = 32 * 128 * 4;
const BLK_BYTES: usize = (MAX_CTX / 4) * 128;
const TAIL_BYTES: usize = 256;
const POISON: u8 = 0xff;
const CUDA_ERROR_INVALID_VALUE: i32 = 1;

// Frozen QsaBatchSlot ABI: four u64 cache pointers, max_ctx + pad, NVFP4 scales.
// Offsets: k 0, v 8, raw 16, blk 24, max_ctx 32, pad 36, k_scl 40, v_scl 48;
// size 56 bytes.
#[repr(C)]
#[derive(Clone, Copy)]
struct QsaBatchSlot {
    k_cache: u64,
    v_cache: u64,
    idx_k_raw_cache: u64,
    idx_k_blk_cache: u64,
    max_ctx: i32,
    _pad: i32,
    k_scl: u64,
    v_scl: u64,
}

const _: () = assert!(std::mem::size_of::<QsaBatchSlot>() == 56);

#[derive(Clone, Copy)]
struct PackArgs {
    q_proj: *const f32,
    k_proj: *const f32,
    v_proj: *const f32,
    q_norm: *const f32,
    k_norm: *const f32,
    idx_q_in: *const f32,
    idx_k_in: *const f32,
    idx_q_norm: *const f32,
    idx_k_norm: *const f32,
    q_out: *mut f32,
    gate_out: *mut f32,
    idx_q_out: *mut f32,
    slots_dev: *const c_void,
    pos_dev: *const i32,
    row_start_len: *const i32,
    total_rows: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    n_rot: i32,
    rope_theta: f32,
    eps: f32,
}

impl PackArgs {
    unsafe fn call(&self, nvfp4: bool, stream: &CudaStream) -> i32 {
        let s = stream.raw();
        if nvfp4 {
            barbatos_qwen4_qsa_prep_all_packed_nvfp4_f32(
                self.q_proj,
                self.k_proj,
                self.v_proj,
                self.q_norm,
                self.k_norm,
                self.idx_q_in,
                self.idx_k_in,
                self.idx_q_norm,
                self.idx_k_norm,
                self.q_out,
                self.gate_out,
                self.idx_q_out,
                self.slots_dev,
                self.pos_dev,
                self.row_start_len,
                self.total_rows,
                self.n_head,
                self.n_head_kv,
                self.head_dim,
                self.n_rot,
                self.rope_theta,
                self.eps,
                s,
            )
        } else {
            barbatos_qwen4_qsa_prep_all_packed_f32(
                self.q_proj,
                self.k_proj,
                self.v_proj,
                self.q_norm,
                self.k_norm,
                self.idx_q_in,
                self.idx_k_in,
                self.idx_q_norm,
                self.idx_k_norm,
                self.q_out,
                self.gate_out,
                self.idx_q_out,
                self.slots_dev,
                self.pos_dev,
                self.row_start_len,
                self.total_rows,
                self.n_head,
                self.n_head_kv,
                self.head_dim,
                self.n_rot,
                self.rope_theta,
                self.eps,
                s,
            )
        }
    }
}

struct Case {
    name: &'static str,
    row_len: Vec<i32>,
    pos: Vec<i32>,
    lane_of_row: Vec<usize>,
    anchor_rows: Vec<usize>,
}

impl Case {
    fn new(name: &'static str, depths: &[usize], starts: &[i32]) -> Self {
        assert_eq!(depths.len(), starts.len(), "{name}: depths/starts");
        let mut row_len = Vec::new();
        let mut pos = Vec::new();
        let mut lane_of_row = Vec::new();
        let mut anchor_rows = Vec::new();
        for (b, (&d, &start)) in depths.iter().zip(starts).enumerate() {
            // `d` is the number of drafts, so the lane owns d + 1 rows.
            let len = d + 1;
            anchor_rows.push(row_len.len());
            for j in 0..len {
                row_len.push(if j == 0 { len as i32 } else { 0 });
                pos.push(start + j as i32);
                lane_of_row.push(b);
            }
        }
        Self {
            name,
            row_len,
            pos,
            lane_of_row,
            anchor_rows,
        }
    }

    fn total_rows(&self) -> usize {
        self.row_len.len()
    }

    fn n_lanes(&self) -> usize {
        self.anchor_rows.len()
    }
}

struct Snapshot {
    q_out: Vec<u8>,
    gate_out: Vec<u8>,
    idx_q_out: Vec<u8>,
    k_cache: Vec<u8>,
    v_cache: Vec<u8>,
    k_scl: Vec<u8>,
    v_scl: Vec<u8>,
    raw: Vec<u8>,
    blk: Vec<u8>,
}

fn seed_from_tag(tag: &str) -> u64 {
    let mut s: u64 = 0xcbf2_9ce4_8422_2325;
    for b in tag.bytes() {
        s ^= b as u64;
        s = s.wrapping_mul(0x0000_0100_0000_01b3);
    }
    s
}

fn derived(seed: u64, i: u64) -> u64 {
    seed ^ i.wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

fn gen_f32(mut state: u64, n: usize) -> Vec<f32> {
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((state >> 40) as u32) as f32 / (1u32 << 24) as f32 - 0.5) * 1.2
        })
        .collect()
}

fn i32_as_bytes(s: &[i32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
}

fn read_bytes(buf: &DeviceBuf, len: usize, stream: &CudaStream) -> Vec<u8> {
    let mut v = vec![0u8; len];
    buf.copy_to_host_async(&mut v, stream).unwrap();
    stream.sync().unwrap();
    v
}

fn check_tail(label: &str, buf: &DeviceBuf, used: usize, stream: &CudaStream) {
    let mut all = vec![0u8; buf.bytes()];
    buf.copy_to_host_async(&mut all, stream).unwrap();
    stream.sync().unwrap();
    if let Some(pos) = all[used..].iter().position(|&b| b != POISON) {
        let at = used + pos;
        panic!(
            "{label}: trailing canary corrupted at offset {at} (0x{:02x})",
            all[at]
        );
    }
}

fn assert_bytes_eq(label: &str, field: &str, a: &[u8], b: &[u8]) {
    assert_eq!(a.len(), b.len(), "{label}: {field} length");
    if let Some(i) = a.iter().zip(b).position(|(x, y)| x != y) {
        panic!(
            "{label}: {field} mismatch at byte {i}: {:#04x} vs {:#04x}",
            a[i], b[i]
        );
    }
}

fn assert_snapshots_eq(label: &str, a: &Snapshot, b: &Snapshot) {
    assert_bytes_eq(label, "q_out", &a.q_out, &b.q_out);
    assert_bytes_eq(label, "gate_out", &a.gate_out, &b.gate_out);
    assert_bytes_eq(label, "idx_q_out", &a.idx_q_out, &b.idx_q_out);
    assert_bytes_eq(label, "k_cache", &a.k_cache, &b.k_cache);
    assert_bytes_eq(label, "v_cache", &a.v_cache, &b.v_cache);
    assert_bytes_eq(label, "k_scl", &a.k_scl, &b.k_scl);
    assert_bytes_eq(label, "v_scl", &a.v_scl, &b.v_scl);
    assert_bytes_eq(label, "idx_k_raw_cache", &a.raw, &b.raw);
    assert_bytes_eq(label, "idx_k_blk_cache", &a.blk, &b.blk);
}

struct ModeHarness {
    nvfp4: bool,
    kv_bytes: usize,
    scl_bytes: usize,
    d_q_proj: DeviceBuf,
    d_k_proj: DeviceBuf,
    d_v_proj: DeviceBuf,
    d_q_norm: DeviceBuf,
    d_k_norm: DeviceBuf,
    d_idx_q_in: DeviceBuf,
    d_idx_k_in: DeviceBuf,
    d_idx_q_norm: DeviceBuf,
    d_idx_k_norm: DeviceBuf,
    d_pos: DeviceBuf,
    d_row_len: DeviceBuf,
    d_slots: DeviceBuf,
    d_q_out: DeviceBuf,
    d_gate_out: DeviceBuf,
    d_idx_q_out: DeviceBuf,
    d_q_ref: DeviceBuf,
    d_gate_ref: DeviceBuf,
    d_idxq_ref: DeviceBuf,
    d_k: DeviceBuf,
    d_v: DeviceBuf,
    d_ks: DeviceBuf,
    d_vs: DeviceBuf,
    d_raw: DeviceBuf,
    d_blk: DeviceBuf,
    r_k: DeviceBuf,
    r_v: DeviceBuf,
    r_ks: DeviceBuf,
    r_vs: DeviceBuf,
    r_raw: DeviceBuf,
    r_blk: DeviceBuf,
}

impl ModeHarness {
    fn new(stream: &CudaStream, nvfp4: bool) -> Self {
        let kv_bytes = if nvfp4 {
            MAX_CTX * NHKV * (HD / 2)
        } else {
            MAX_CTX * NHKV * HD
        };
        let scl_bytes = if nvfp4 {
            MAX_CTX * NHKV * ((HD / 16) * 2)
        } else {
            0
        };
        let cache_k = N_LANES * kv_bytes;
        let cache_scl = (N_LANES * scl_bytes).max(1);
        let cache_raw = N_LANES * RAW_BYTES;
        let cache_blk = N_LANES * BLK_BYTES;
        let q_out_bytes = MAX_ROWS * Q_OUT_ROW * 4 + TAIL_BYTES;
        let idxq_out_bytes = MAX_ROWS * IDXQ_OUT_ROW * 4 + TAIL_BYTES;
        let mut inner = vec![
            DeviceBuf::alloc(MAX_ROWS * Q_ROW * 4).unwrap(),
            DeviceBuf::alloc(MAX_ROWS * KV_ROW * 4).unwrap(),
            DeviceBuf::alloc(MAX_ROWS * KV_ROW * 4).unwrap(),
            DeviceBuf::alloc(HD * 4).unwrap(),
            DeviceBuf::alloc(HD * 4).unwrap(),
            DeviceBuf::alloc(MAX_ROWS * IDXQ_ROW * 4).unwrap(),
            DeviceBuf::alloc(MAX_ROWS * IDXK_ROW * 4).unwrap(),
            DeviceBuf::alloc(128 * 4).unwrap(),
            DeviceBuf::alloc(128 * 4).unwrap(),
        ];
        let d_q_proj = inner.remove(0);
        let d_k_proj = inner.remove(0);
        let d_v_proj = inner.remove(0);
        let d_q_norm = inner.remove(0);
        let d_k_norm = inner.remove(0);
        let d_idx_q_in = inner.remove(0);
        let d_idx_k_in = inner.remove(0);
        let d_idx_q_norm = inner.remove(0);
        let d_idx_k_norm = inner.remove(0);
        let mut h = Self {
            nvfp4,
            kv_bytes,
            scl_bytes,
            d_q_proj,
            d_k_proj,
            d_v_proj,
            d_q_norm,
            d_k_norm,
            d_idx_q_in,
            d_idx_k_in,
            d_idx_q_norm,
            d_idx_k_norm,
            d_pos: DeviceBuf::alloc(MAX_ROWS * 4).unwrap(),
            d_row_len: DeviceBuf::alloc(MAX_ROWS * 4).unwrap(),
            d_slots: DeviceBuf::alloc(MAX_ROWS * std::mem::size_of::<QsaBatchSlot>()).unwrap(),
            d_q_out: DeviceBuf::alloc(q_out_bytes).unwrap(),
            d_gate_out: DeviceBuf::alloc(q_out_bytes).unwrap(),
            d_idx_q_out: DeviceBuf::alloc(idxq_out_bytes).unwrap(),
            d_q_ref: DeviceBuf::alloc(q_out_bytes).unwrap(),
            d_gate_ref: DeviceBuf::alloc(q_out_bytes).unwrap(),
            d_idxq_ref: DeviceBuf::alloc(idxq_out_bytes).unwrap(),
            d_k: DeviceBuf::alloc(cache_k).unwrap(),
            d_v: DeviceBuf::alloc(cache_k).unwrap(),
            d_ks: DeviceBuf::alloc(cache_scl).unwrap(),
            d_vs: DeviceBuf::alloc(cache_scl).unwrap(),
            d_raw: DeviceBuf::alloc(cache_raw).unwrap(),
            d_blk: DeviceBuf::alloc(cache_blk).unwrap(),
            r_k: DeviceBuf::alloc(cache_k).unwrap(),
            r_v: DeviceBuf::alloc(cache_k).unwrap(),
            r_ks: DeviceBuf::alloc(cache_scl).unwrap(),
            r_vs: DeviceBuf::alloc(cache_scl).unwrap(),
            r_raw: DeviceBuf::alloc(cache_raw).unwrap(),
            r_blk: DeviceBuf::alloc(cache_blk).unwrap(),
        };
        h.reset_packed_caches(stream);
        h.reset_ref_caches(stream);
        h
    }

    fn load_case(&mut self, case: &Case, stream: &CudaStream) {
        let rows = case.total_rows();
        assert!(rows >= 1 && rows <= MAX_ROWS, "case rows out of bounds");
        assert!(case.n_lanes() <= N_LANES, "case lanes out of bounds");
        let seed = seed_from_tag(case.name);
        let q_proj = gen_f32(derived(seed, 1), rows * Q_ROW);
        let k_proj = gen_f32(derived(seed, 2), rows * KV_ROW);
        let v_proj = gen_f32(derived(seed, 3), rows * KV_ROW);
        let q_norm = gen_f32(derived(seed, 4), HD);
        let k_norm = gen_f32(derived(seed, 5), HD);
        let idx_q_in = gen_f32(derived(seed, 6), rows * IDXQ_ROW);
        let idx_k_in = gen_f32(derived(seed, 7), rows * IDXK_ROW);
        let idx_q_norm = gen_f32(derived(seed, 8), 128);
        let idx_k_norm = gen_f32(derived(seed, 9), 128);

        self.d_q_proj
            .copy_from_host_async(f32_as_bytes(&q_proj), stream)
            .unwrap();
        self.d_k_proj
            .copy_from_host_async(f32_as_bytes(&k_proj), stream)
            .unwrap();
        self.d_v_proj
            .copy_from_host_async(f32_as_bytes(&v_proj), stream)
            .unwrap();
        self.d_q_norm
            .copy_from_host_async(f32_as_bytes(&q_norm), stream)
            .unwrap();
        self.d_k_norm
            .copy_from_host_async(f32_as_bytes(&k_norm), stream)
            .unwrap();
        self.d_idx_q_in
            .copy_from_host_async(f32_as_bytes(&idx_q_in), stream)
            .unwrap();
        self.d_idx_k_in
            .copy_from_host_async(f32_as_bytes(&idx_k_in), stream)
            .unwrap();
        self.d_idx_q_norm
            .copy_from_host_async(f32_as_bytes(&idx_q_norm), stream)
            .unwrap();
        self.d_idx_k_norm
            .copy_from_host_async(f32_as_bytes(&idx_k_norm), stream)
            .unwrap();
        self.d_pos
            .copy_from_host_async(i32_as_bytes(&case.pos), stream)
            .unwrap();
        self.d_row_len
            .copy_from_host_async(i32_as_bytes(&case.row_len), stream)
            .unwrap();

        let mut slots = Vec::with_capacity(rows);
        for r in 0..rows {
            let lane = case.lane_of_row[r];
            let k_scl = if self.nvfp4 {
                self.d_ks.device_addr() + (lane * self.scl_bytes) as u64
            } else {
                0
            };
            let v_scl = if self.nvfp4 {
                self.d_vs.device_addr() + (lane * self.scl_bytes) as u64
            } else {
                0
            };
            slots.push(QsaBatchSlot {
                k_cache: self.d_k.device_addr() + (lane * self.kv_bytes) as u64,
                v_cache: self.d_v.device_addr() + (lane * self.kv_bytes) as u64,
                idx_k_raw_cache: self.d_raw.device_addr() + (lane * RAW_BYTES) as u64,
                idx_k_blk_cache: self.d_blk.device_addr() + (lane * BLK_BYTES) as u64,
                max_ctx: MAX_CTX as i32,
                _pad: 0,
                k_scl,
                v_scl,
            });
        }
        let slot_bytes = unsafe {
            std::slice::from_raw_parts(
                slots.as_ptr() as *const u8,
                slots.len() * std::mem::size_of::<QsaBatchSlot>(),
            )
        };
        self.d_slots
            .copy_from_host_async(slot_bytes, stream)
            .unwrap();
        stream.sync().unwrap();
    }

    fn reset_packed_caches(&mut self, stream: &CudaStream) {
        for buf in [
            &mut self.d_k,
            &mut self.d_v,
            &mut self.d_ks,
            &mut self.d_vs,
            &mut self.d_raw,
            &mut self.d_blk,
        ] {
            buf.zero_async(stream).unwrap();
        }
        stream.sync().unwrap();
    }

    fn reset_ref_caches(&mut self, stream: &CudaStream) {
        for buf in [
            &mut self.r_k,
            &mut self.r_v,
            &mut self.r_ks,
            &mut self.r_vs,
            &mut self.r_raw,
            &mut self.r_blk,
        ] {
            buf.zero_async(stream).unwrap();
        }
        stream.sync().unwrap();
    }

    fn poison_packed_outputs(&mut self, stream: &CudaStream) {
        let p = vec![POISON; self.d_q_out.bytes()];
        self.d_q_out.copy_from_host_async(&p, stream).unwrap();
        let p = vec![POISON; self.d_gate_out.bytes()];
        self.d_gate_out.copy_from_host_async(&p, stream).unwrap();
        let p = vec![POISON; self.d_idx_q_out.bytes()];
        self.d_idx_q_out.copy_from_host_async(&p, stream).unwrap();
        stream.sync().unwrap();
    }

    fn poison_ref_outputs(&mut self, stream: &CudaStream) {
        let p = vec![POISON; self.d_q_ref.bytes()];
        self.d_q_ref.copy_from_host_async(&p, stream).unwrap();
        let p = vec![POISON; self.d_gate_ref.bytes()];
        self.d_gate_ref.copy_from_host_async(&p, stream).unwrap();
        let p = vec![POISON; self.d_idxq_ref.bytes()];
        self.d_idxq_ref.copy_from_host_async(&p, stream).unwrap();
        stream.sync().unwrap();
    }

    fn args(&mut self, case: &Case) -> PackArgs {
        let q_proj = self.d_q_proj.as_ptr() as *const f32;
        let k_proj = self.d_k_proj.as_ptr() as *const f32;
        let v_proj = self.d_v_proj.as_ptr() as *const f32;
        let q_norm = self.d_q_norm.as_ptr() as *const f32;
        let k_norm = self.d_k_norm.as_ptr() as *const f32;
        let idx_q_in = self.d_idx_q_in.as_ptr() as *const f32;
        let idx_k_in = self.d_idx_k_in.as_ptr() as *const f32;
        let idx_q_norm = self.d_idx_q_norm.as_ptr() as *const f32;
        let idx_k_norm = self.d_idx_k_norm.as_ptr() as *const f32;
        let q_out = self.d_q_out.as_mut_ptr() as *mut f32;
        let gate_out = self.d_gate_out.as_mut_ptr() as *mut f32;
        let idx_q_out = self.d_idx_q_out.as_mut_ptr() as *mut f32;
        let slots_dev = self.d_slots.as_ptr();
        let pos_dev = self.d_pos.as_ptr() as *const i32;
        let row_start_len = self.d_row_len.as_ptr() as *const i32;
        PackArgs {
            q_proj,
            k_proj,
            v_proj,
            q_norm,
            k_norm,
            idx_q_in,
            idx_k_in,
            idx_q_norm,
            idx_k_norm,
            q_out,
            gate_out,
            idx_q_out,
            slots_dev,
            pos_dev,
            row_start_len,
            total_rows: case.total_rows() as i32,
            n_head: NH as i32,
            n_head_kv: NHKV as i32,
            head_dim: HD as i32,
            n_rot: NROT as i32,
            rope_theta: ROPE_THETA,
            eps: EPS,
        }
    }

    fn call_packed(&mut self, case: &Case, stream: &CudaStream) -> i32 {
        let args = self.args(case);
        unsafe { args.call(self.nvfp4, stream) }
    }

    fn run_ref(&mut self, case: &Case, stream: &CudaStream) {
        let nvfp4 = self.nvfp4;
        let kv_bytes = self.kv_bytes;
        let scl_bytes = self.scl_bytes;
        let qp = self.d_q_proj.as_ptr() as *const f32;
        let kp = self.d_k_proj.as_ptr() as *const f32;
        let vp = self.d_v_proj.as_ptr() as *const f32;
        let qn = self.d_q_norm.as_ptr() as *const f32;
        let kn = self.d_k_norm.as_ptr() as *const f32;
        let iqi = self.d_idx_q_in.as_ptr() as *const f32;
        let iki = self.d_idx_k_in.as_ptr() as *const f32;
        let iqn = self.d_idx_q_norm.as_ptr() as *const f32;
        let ikn = self.d_idx_k_norm.as_ptr() as *const f32;
        let q_out = self.d_q_ref.as_mut_ptr() as *mut f32;
        let gate_out = self.d_gate_ref.as_mut_ptr() as *mut f32;
        let idx_q_out = self.d_idxq_ref.as_mut_ptr() as *mut f32;
        let k_base = self.r_k.as_mut_ptr() as *mut u8;
        let v_base = self.r_v.as_mut_ptr() as *mut u8;
        let ks_base = self.r_ks.as_mut_ptr() as *mut u8;
        let vs_base = self.r_vs.as_mut_ptr() as *mut u8;
        let raw_base = self.r_raw.as_mut_ptr() as *mut u8;
        let blk_base = self.r_blk.as_mut_ptr() as *mut u8;

        for b in 0..case.n_lanes() {
            let anchor = case.anchor_rows[b];
            let len = case.row_len[anchor] as usize;
            for st in 0..len {
                let r = anchor + st;
                let pos = case.pos[r];
                let rc = unsafe {
                    let kc = k_base.add(b * kv_bytes);
                    let vc = v_base.add(b * kv_bytes);
                    let raw = raw_base.add(b * RAW_BYTES) as *mut f32;
                    let blk = blk_base.add(b * BLK_BYTES);
                    if nvfp4 {
                        let ks = ks_base.add(b * scl_bytes);
                        let vs = vs_base.add(b * scl_bytes);
                        ffi::barbatos_qwen4_qsa_prep_all_1row_nvfp4_f32(
                            qp.add(r * Q_ROW),
                            kp.add(r * KV_ROW),
                            vp.add(r * KV_ROW),
                            qn,
                            kn,
                            iqi.add(r * IDXQ_ROW),
                            iki.add(r * IDXK_ROW),
                            iqn,
                            ikn,
                            q_out.add(r * Q_OUT_ROW),
                            gate_out.add(r * Q_OUT_ROW),
                            kc,
                            vc,
                            ks,
                            vs,
                            idx_q_out.add(r * IDXQ_OUT_ROW),
                            raw,
                            blk,
                            pos,
                            std::ptr::null(),
                            MAX_CTX as i32,
                            NH as i32,
                            NHKV as i32,
                            HD as i32,
                            NROT as i32,
                            ROPE_THETA,
                            EPS,
                            stream.raw(),
                        )
                    } else {
                        ffi::barbatos_qwen4_qsa_prep_all_1row_f32(
                            qp.add(r * Q_ROW),
                            kp.add(r * KV_ROW),
                            vp.add(r * KV_ROW),
                            qn,
                            kn,
                            iqi.add(r * IDXQ_ROW),
                            iki.add(r * IDXK_ROW),
                            iqn,
                            ikn,
                            q_out.add(r * Q_OUT_ROW),
                            gate_out.add(r * Q_OUT_ROW),
                            kc,
                            vc,
                            idx_q_out.add(r * IDXQ_OUT_ROW),
                            raw,
                            blk,
                            pos,
                            std::ptr::null(),
                            MAX_CTX as i32,
                            NH as i32,
                            NHKV as i32,
                            HD as i32,
                            NROT as i32,
                            ROPE_THETA,
                            EPS,
                            stream.raw(),
                        )
                    }
                };
                check(rc).unwrap();
            }
        }
    }

    fn snapshot(&self, case: &Case, stream: &CudaStream, packed: bool) -> Snapshot {
        let rows = case.total_rows();
        let lanes = case.n_lanes();
        let (q_buf, g_buf, iq_buf, k_buf, v_buf, ks_buf, vs_buf, raw_buf, blk_buf) = if packed {
            (
                &self.d_q_out,
                &self.d_gate_out,
                &self.d_idx_q_out,
                &self.d_k,
                &self.d_v,
                &self.d_ks,
                &self.d_vs,
                &self.d_raw,
                &self.d_blk,
            )
        } else {
            (
                &self.d_q_ref,
                &self.d_gate_ref,
                &self.d_idxq_ref,
                &self.r_k,
                &self.r_v,
                &self.r_ks,
                &self.r_vs,
                &self.r_raw,
                &self.r_blk,
            )
        };
        Snapshot {
            q_out: read_bytes(q_buf, rows * Q_OUT_ROW * 4, stream),
            gate_out: read_bytes(g_buf, rows * Q_OUT_ROW * 4, stream),
            idx_q_out: read_bytes(iq_buf, rows * IDXQ_OUT_ROW * 4, stream),
            k_cache: read_bytes(k_buf, lanes * self.kv_bytes, stream),
            v_cache: read_bytes(v_buf, lanes * self.kv_bytes, stream),
            k_scl: read_bytes(ks_buf, lanes * self.scl_bytes, stream),
            v_scl: read_bytes(vs_buf, lanes * self.scl_bytes, stream),
            raw: read_bytes(raw_buf, lanes * RAW_BYTES, stream),
            blk: read_bytes(blk_buf, lanes * BLK_BYTES, stream),
        }
    }

    fn check_packed_tails(&self, case: &Case, stream: &CudaStream) {
        let rows = case.total_rows();
        check_tail("packed q_out", &self.d_q_out, rows * Q_OUT_ROW * 4, stream);
        check_tail(
            "packed gate_out",
            &self.d_gate_out,
            rows * Q_OUT_ROW * 4,
            stream,
        );
        check_tail(
            "packed idx_q_out",
            &self.d_idx_q_out,
            rows * IDXQ_OUT_ROW * 4,
            stream,
        );
    }

    fn check_ref_tails(&self, case: &Case, stream: &CudaStream) {
        let rows = case.total_rows();
        check_tail("ref q_out", &self.d_q_ref, rows * Q_OUT_ROW * 4, stream);
        check_tail(
            "ref gate_out",
            &self.d_gate_ref,
            rows * Q_OUT_ROW * 4,
            stream,
        );
        check_tail(
            "ref idx_q_out",
            &self.d_idxq_ref,
            rows * IDXQ_OUT_ROW * 4,
            stream,
        );
    }
}

fn run_case(h: &mut ModeHarness, case: &Case, stream: &CudaStream) {
    h.load_case(case, stream);

    h.reset_packed_caches(stream);
    h.poison_packed_outputs(stream);
    let rc = h.call_packed(case, stream);
    assert_eq!(rc, 0, "{} packed eager rc={rc}", case.name);
    stream.sync().unwrap();
    let eager = h.snapshot(case, stream, true);
    h.check_packed_tails(case, stream);

    h.reset_ref_caches(stream);
    h.poison_ref_outputs(stream);
    h.run_ref(case, stream);
    stream.sync().unwrap();
    let reference = h.snapshot(case, stream, false);
    h.check_ref_tails(case, stream);
    assert_snapshots_eq(
        &format!("{} eager vs reference", case.name),
        &eager,
        &reference,
    );

    stream.sync().unwrap();
    let guard = StreamCaptureGuard::begin(stream).unwrap();
    let rc = h.call_packed(case, stream);
    assert_eq!(rc, 0, "{} capture rc={rc}", case.name);
    let graph = guard.finish().unwrap();

    h.reset_packed_caches(stream);
    h.poison_packed_outputs(stream);
    graph.launch(stream).unwrap();
    stream.sync().unwrap();
    let replay = h.snapshot(case, stream, true);
    h.check_packed_tails(case, stream);
    assert_snapshots_eq(&format!("{} replay vs eager", case.name), &replay, &eager);
}

fn check_invalid_args(h: &mut ModeHarness, case: &Case, stream: &CudaStream) {
    let base = h.args(case);
    let nvfp4 = h.nvfp4;
    let reject = |label: &str, args: PackArgs| {
        let rc = unsafe { args.call(nvfp4, stream) };
        assert_eq!(
            rc, CUDA_ERROR_INVALID_VALUE,
            "{label} must reject with cudaErrorInvalidValue, got {rc}"
        );
    };
    reject(
        "total_rows=0",
        PackArgs {
            total_rows: 0,
            ..base
        },
    );
    reject(
        "total_rows=25",
        PackArgs {
            total_rows: 25,
            ..base
        },
    );
    reject(
        "head_dim=128",
        PackArgs {
            head_dim: 128,
            ..base
        },
    );
    reject(
        "null row_start_len",
        PackArgs {
            row_start_len: std::ptr::null(),
            ..base
        },
    );
    reject(
        "null slots_dev",
        PackArgs {
            slots_dev: std::ptr::null(),
            ..base
        },
    );
    reject(
        "null pos_dev",
        PackArgs {
            pos_dev: std::ptr::null(),
            ..base
        },
    );
    reject(
        "null q_proj",
        PackArgs {
            q_proj: std::ptr::null(),
            ..base
        },
    );
    reject(
        "null gate_out",
        PackArgs {
            gate_out: std::ptr::null_mut(),
            ..base
        },
    );
}

fn swapped_graph_proof(h: &mut ModeHarness, alt: &Case, front: &Case, stream: &CudaStream) {
    assert_eq!(alt.total_rows(), 24);
    assert_eq!(front.total_rows(), 24);
    assert!(h.nvfp4, "swapped graph proof targets NVFP4");

    // Capture the alt16p8 placement as one graph node.
    h.load_case(alt, stream);
    stream.sync().unwrap();
    let guard = StreamCaptureGuard::begin(stream).unwrap();
    let rc = h.call_packed(alt, stream);
    assert_eq!(rc, 0, "swapped_graph capture rc={rc}");
    let graph = guard.finish().unwrap();

    // Upload front16p8 placement into the SAME slots/pos/row_start_len/inputs.
    h.load_case(front, stream);
    stream.sync().unwrap();

    h.reset_packed_caches(stream);
    h.poison_packed_outputs(stream);
    let rc = h.call_packed(front, stream);
    assert_eq!(rc, 0, "swapped_graph eager front rc={rc}");
    stream.sync().unwrap();
    let eager = h.snapshot(front, stream, true);
    h.check_packed_tails(front, stream);

    h.reset_ref_caches(stream);
    h.poison_ref_outputs(stream);
    h.run_ref(front, stream);
    stream.sync().unwrap();
    let reference = h.snapshot(front, stream, false);
    h.check_ref_tails(front, stream);
    assert_snapshots_eq("swapped_graph eager front vs reference", &eager, &reference);

    // Replay the alt-captured graph on the swapped front placement.
    h.reset_packed_caches(stream);
    h.poison_packed_outputs(stream);
    graph.launch(stream).unwrap();
    stream.sync().unwrap();
    let swapped = h.snapshot(front, stream, true);
    h.check_packed_tails(front, stream);
    assert_snapshots_eq("swapped_graph replay vs eager", &swapped, &eager);
}

fn alt16p8_case() -> Case {
    let depths: Vec<usize> = (0..16).map(|i| i & 1).collect();
    let singles = [3, 7, 11, 15, 19, 23, 27, 35];
    let pairs = [2, 6, 10, 14, 18, 22, 26, 34];
    let mut starts = Vec::new();
    for i in 0..8 {
        starts.push(singles[i]);
        starts.push(pairs[i]);
    }
    Case::new("alt16p8", &depths, &starts)
}

fn front16p8_case() -> Case {
    let mut depths: Vec<usize> = vec![1; 8];
    depths.extend(vec![0; 8]);
    let pairs = [2, 6, 10, 14, 18, 22, 26, 34];
    let singles = [3, 7, 11, 15, 19, 23, 27, 35];
    let mut starts = Vec::new();
    starts.extend_from_slice(&pairs);
    starts.extend_from_slice(&singles);
    Case::new("front16p8", &depths, &starts)
}

fn mixed24_case() -> Case {
    let depths = [0, 1, 2, 3, 0, 1, 2, 3, 0, 0, 0, 0];
    let starts = [3, 2, 6, 0, 7, 14, 18, 12, 11, 15, 19, 23];
    Case::new("mixed24", &depths, &starts)
}

fn plain16_case() -> Case {
    let depths = [0usize; 16];
    let starts = [3, 7, 11, 15, 19, 23, 27, 35, 2, 6, 10, 14, 18, 22, 26, 30];
    Case::new("plain16", &depths, &starts)
}

#[test]
#[ignore = "requires CUDA, no model or server"]
fn wide_verify_packed_qsa_parity() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    let alt16p8 = alt16p8_case();
    let front16p8 = front16p8_case();
    let mixed24 = mixed24_case();
    let plain16 = plain16_case();

    assert_eq!(alt16p8.total_rows(), 24);
    assert_eq!(front16p8.total_rows(), 24);
    assert_eq!(mixed24.total_rows(), 24);
    assert_eq!(plain16.total_rows(), 16);

    let mut h_fp8 = ModeHarness::new(&stream, false);
    let mut h_nvfp4 = ModeHarness::new(&stream, true);

    for case in [&alt16p8, &front16p8, &mixed24, &plain16] {
        run_case(&mut h_fp8, case, &stream);
        run_case(&mut h_nvfp4, case, &stream);
        println!("PASS packed_qsa case={} eager+replay", case.name);
    }

    check_invalid_args(&mut h_fp8, &alt16p8, &stream);
    check_invalid_args(&mut h_nvfp4, &alt16p8, &stream);

    swapped_graph_proof(&mut h_nvfp4, &alt16p8, &front16p8, &stream);
    println!("PASS packed_qsa case=swapped_graph eager+replay");
}
