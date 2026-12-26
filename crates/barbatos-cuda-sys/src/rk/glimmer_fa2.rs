//! FA2 host dispatch. See `crate::ffi::glimmer_fa2` for pointer contracts.
#![allow(clippy::too_many_arguments, clippy::missing_safety_doc)]
use super::{launch, Kernel};
use std::{ffi::c_void, ptr::null_mut, sync::OnceLock};
const ERR: i32 = -1;
const SMEM: usize = 69632;
extern "C" {
    fn cuFuncSetAttribute(f: *mut c_void, attr: i32, value: i32) -> i32;
    fn cudaMemcpyAsync(
        dst: *mut c_void,
        src: *const c_void,
        len: usize,
        kind: i32,
        stream: *mut c_void,
    ) -> i32;
    fn cudaStreamSynchronize(stream: *mut c_void) -> i32;
}
// Index bits: NVFP4, SWA, split (high to low).
static PREFILL: [Kernel; 8] = [
    Kernel::serial("rk_fa2_prefill_000"),
    Kernel::serial("rk_fa2_prefill_001"),
    Kernel::serial("rk_fa2_prefill_010"),
    Kernel::serial("rk_fa2_prefill_011"),
    Kernel::serial("rk_fa2_prefill_100"),
    Kernel::serial("rk_fa2_prefill_101"),
    Kernel::serial("rk_fa2_prefill_110"),
    Kernel::serial("rk_fa2_prefill_111"),
];
static VERIFY: [Kernel; 8] = [
    Kernel::new("rk_fa2_verify_000"),
    Kernel::new("rk_fa2_verify_001"),
    Kernel::new("rk_fa2_verify_010"),
    Kernel::new("rk_fa2_verify_011"),
    Kernel::new("rk_fa2_verify_100"),
    Kernel::new("rk_fa2_verify_101"),
    Kernel::new("rk_fa2_verify_110"),
    Kernel::new("rk_fa2_verify_111"),
];
static MERGE: Kernel = Kernel::new("rk_fa2_merge_gate");
static CONFIG: [OnceLock<Result<(), i32>>; 16] = [const { OnceLock::new() }; 16];
fn prepare(i: usize) -> Result<&'static Kernel, i32> {
    let k = if i < 8 { &PREFILL[i] } else { &VERIFY[i - 8] };
    (*CONFIG[i].get_or_init(|| {
        let f = k.resolve()?;
        // CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
        match unsafe { cuFuncSetAttribute(f.0, 8, SMEM as i32) } {
            0 => Ok(()),
            e => Err(e),
        }
    }))?;
    Ok(k)
}
pub(super) fn preload() -> Result<usize, (&'static str, i32)> {
    for (i, k) in PREFILL.iter().chain(&VERIFY).enumerate() {
        prepare(i).map_err(|e| (k.name, e))?;
    }
    MERGE.resolve().map_err(|e| (MERGE.name, e))?;
    Ok(CONFIG.len() + 1)
}
fn valid(
    q: *const f32,
    g: *const f32,
    o: *mut f32,
    h: i32,
    kv: i32,
    d: i32,
    swa: i32,
    w: i32,
    cap: i32,
) -> bool {
    !q.is_null()
        && !g.is_null()
        && !o.is_null()
        && kv > 0
        && kv.checked_mul(16) == Some(h)
        && d == 128
        && (swa == 0 || (w > 0 && cap > 0))
}
fn splits(blocks: u64, heads: i32, max: i32) -> i32 {
    // The 188 CTA target already bounds the count below the 1024 hard cap.
    max.min(188u64.div_ceil(blocks * heads as u64) as i32)
}
fn merge(
    rc: i32,
    partial: *mut c_void,
    gate: *const f32,
    out: *mut f32,
    rows: u32,
    heads: i32,
    n: i32,
    stream: *mut c_void,
) -> i32 {
    if rc != 0 || n == 1 {
        return rc;
    }
    unsafe {
        launch!(
            MERGE,
            [rows, heads as u32, 1],
            128,
            0,
            stream,
            partial,
            gate,
            out,
            heads,
            n
        )
    }
}
pub unsafe fn barbatos_glimmer_fa2_prefill_slot_gate_f32(
    q_f32: *const f32,
    gate_f32: *const f32,
    slot_id: i32,
    pos_start: i32,
    k_slot_ptr: *const c_void,
    v_slot_ptr: *const c_void,
    out_f32: *mut f32,
    q_len: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    attn_scale: f32,
    is_swa: i32,
    sliding_window: i32,
    kv_cap: i32,
    kv_nvfp4: i32,
    stream: *mut c_void,
) -> i32 {
    unsafe {
        barbatos_glimmer_fa2_prefill_slot_splitk_gate_f32(
            q_f32,
            gate_f32,
            slot_id,
            pos_start,
            k_slot_ptr,
            v_slot_ptr,
            out_f32,
            q_len,
            n_head,
            n_head_kv,
            head_dim,
            attn_scale,
            is_swa,
            sliding_window,
            kv_cap,
            kv_nvfp4,
            null_mut(),
            1,
            stream,
        )
    }
}
pub unsafe fn barbatos_glimmer_fa2_prefill_slot_splitk_gate_f32(
    q_f32: *const f32,
    gate_f32: *const f32,
    slot_id: i32,
    pos_start: i32,
    k_slot_ptr: *const c_void,
    v_slot_ptr: *const c_void,
    out_f32: *mut f32,
    q_len: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    attn_scale: f32,
    is_swa: i32,
    sliding_window: i32,
    kv_cap: i32,
    kv_nvfp4: i32,
    partial_scratch: *mut c_void,
    max_splits: i32,
    stream: *mut c_void,
) -> i32 {
    let _ = slot_id;
    if !valid(
        q_f32,
        gate_f32,
        out_f32,
        n_head,
        n_head_kv,
        head_dim,
        is_swa,
        sliding_window,
        kv_cap,
    ) || (q_f32 as usize | gate_f32 as usize | out_f32 as usize) & 7 != 0
        || q_len < 0
        || max_splits <= 0
        || !matches!(kv_nvfp4, 0 | 1)
    {
        return ERR;
    }
    if q_len == 0 {
        return 0;
    }
    if k_slot_ptr.is_null()
        || v_slot_ptr.is_null()
        || (k_slot_ptr as usize | v_slot_ptr as usize) & 15 != 0
    {
        return ERR;
    }
    let blocks = (q_len as u64).div_ceil(8);
    let mut n = splits(blocks, n_head_kv, max_splits);
    // Every query block must have a KV tile for each split.
    if n > 1 {
        for q0 in (0..i64::from(q_len)).step_by(8) {
            let start = if is_swa != 0 {
                (pos_start as i64 + q0 - sliding_window as i64 + 1).max(0)
            } else {
                0
            };
            let len = pos_start as i64 + (q0 + 8).min(q_len as i64) - start;
            n = n.min(((len + 63) / 64).max(1) as i32);
        }
    }
    let split_idx = if n > 1 { -1i32 } else { 0 };
    let partial = if n == 1 {
        null_mut()
    } else if partial_scratch.is_null() || partial_scratch as usize & 15 != 0 {
        return ERR;
    } else {
        partial_scratch
    };
    let index = 4 * (kv_nvfp4 != 0) as usize + 2 * (is_swa != 0) as usize + (n > 1) as usize;
    let kernel = match prepare(index) {
        Ok(k) => k,
        Err(e) => return e,
    };
    let rc = unsafe {
        launch!(
            kernel,
            [blocks as u32, n_head_kv as u32, n as u32],
            256,
            SMEM,
            stream,
            q_f32,
            gate_f32,
            k_slot_ptr,
            v_slot_ptr,
            out_f32,
            partial,
            q_len,
            n_head,
            n_head_kv,
            attn_scale,
            pos_start,
            sliding_window,
            kv_cap,
            n,
            split_idx
        )
    };
    merge(
        rc,
        partial,
        gate_f32,
        out_f32,
        q_len as u32,
        n_head,
        n,
        stream,
    )
}
pub unsafe fn barbatos_glimmer_fa2_verify_splitk_gate_f32(
    q_f32: *const f32,
    gate_f32: *const f32,
    slot_ids: *const i32,
    positions: *const i32,
    slot_k_ptrs: *const u64,
    slot_v_ptrs: *const u64,
    out_f32: *mut f32,
    n_runs: i32,
    run_len: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    attn_scale: f32,
    is_swa: i32,
    sliding_window: i32,
    kv_cap: i32,
    kv_nvfp4: i32,
    partial_scratch: *mut c_void,
    max_splits: i32,
    stream: *mut c_void,
) -> i32 {
    if !valid(
        q_f32,
        gate_f32,
        out_f32,
        n_head,
        n_head_kv,
        head_dim,
        is_swa,
        sliding_window,
        kv_cap,
    ) || (q_f32 as usize | gate_f32 as usize | out_f32 as usize) & 7 != 0
        || slot_ids.is_null()
        || positions.is_null()
        || slot_k_ptrs.is_null()
        || slot_v_ptrs.is_null()
        || n_runs < 0
        || run_len < 0
        || max_splits <= 0
    {
        return ERR;
    }
    if n_runs == 0 || run_len == 0 {
        return 0;
    }
    let per_run = (run_len as u32).div_ceil(8) as i32;
    let blocks = n_runs as u64 * per_run as u64;
    let mut n = splits(blocks, n_head_kv, max_splits);
    if is_swa != 0 {
        n = n
            .min(32)
            .min((sliding_window as u32 + run_len as u32 - 1).div_ceil(64) as i32);
    }
    let partial = if n == 1 {
        null_mut()
    } else if partial_scratch.is_null() || partial_scratch as usize & 15 != 0 {
        return ERR;
    } else {
        partial_scratch
    };
    let index = 4 * (kv_nvfp4 != 0) as usize + 2 * (is_swa != 0) as usize + (n > 1) as usize;
    let kernel = match prepare(8 + index) {
        Ok(k) => k,
        Err(e) => return e,
    };
    let rc = unsafe {
        launch!(
            kernel,
            [blocks as u32, n_head_kv as u32, n as u32],
            256,
            SMEM,
            stream,
            q_f32,
            gate_f32,
            slot_ids,
            positions,
            slot_k_ptrs,
            slot_v_ptrs,
            out_f32,
            partial,
            run_len,
            per_run,
            n_head,
            n_head_kv,
            attn_scale,
            sliding_window,
            kv_cap,
            n
        )
    };
    merge(
        rc,
        partial,
        gate_f32,
        out_f32,
        (n_runs as u32).wrapping_mul(run_len as u32),
        n_head,
        n,
        stream,
    )
}
pub unsafe fn barbatos_glimmer_fa2_prewarm() -> i32 {
    for i in 8..16 {
        if let Err(e) = prepare(i) {
            return e;
        }
    }
    0
}
pub unsafe fn barbatos_glimmer_fa2_splitk_scratch_bytes(
    q_len: i32,
    n_head: i32,
    max_splits: i32,
) -> usize {
    if q_len <= 0 || n_head <= 0 || max_splits <= 0 {
        return 0;
    }
    (q_len as usize)
        .wrapping_mul(n_head as usize)
        .wrapping_mul(max_splits as usize)
        .wrapping_mul(136 * 4)
        .wrapping_add(255)
        & !255
}

// The multi-slot convenience API synchronizes before grouping consecutive rows.
unsafe fn download<T: Copy>(
    a: *const T,
    b: *const T,
    x: &mut [T],
    y: &mut [T],
    stream: *mut c_void,
) -> i32 {
    for (src, dst) in [(a, x), (b, y)] {
        let rc = unsafe {
            cudaMemcpyAsync(
                dst.as_mut_ptr().cast(),
                src.cast(),
                std::mem::size_of_val(dst),
                2,
                stream,
            )
        };
        if rc != 0 {
            unsafe { cudaStreamSynchronize(stream) };
            return rc;
        }
    }
    unsafe { cudaStreamSynchronize(stream) }
}
pub unsafe fn barbatos_glimmer_fa2_prefill_gate_f32(
    q_f32: *const f32,
    gate_f32: *const f32,
    slot_ids: *const i32,
    positions: *const i32,
    k_ptrs: *const *const c_void,
    v_ptrs: *const *const c_void,
    out_f32: *mut f32,
    rows: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    attn_scale: f32,
    is_swa: i32,
    sliding_window: i32,
    kv_cap: i32,
    kv_nvfp4: i32,
    stream: *mut c_void,
) -> i32 {
    if !valid(
        q_f32,
        gate_f32,
        out_f32,
        n_head,
        n_head_kv,
        head_dim,
        is_swa,
        sliding_window,
        kv_cap,
    ) || slot_ids.is_null()
        || positions.is_null()
        || k_ptrs.is_null()
        || v_ptrs.is_null()
        || rows < 0
        || !matches!(kv_nvfp4, 0 | 1)
    {
        return ERR;
    }
    if rows == 0 {
        return 0;
    }
    let mut slots = vec![0; rows as usize];
    let mut pos = slots.clone();
    let rc = unsafe { download(slot_ids, positions, &mut slots, &mut pos, stream) };
    if rc != 0 {
        return rc;
    }
    if slots.iter().any(|&s| s < 0) {
        return ERR;
    }
    let mut k = vec![std::ptr::null(); slots.iter().copied().max().unwrap_or(0) as usize + 1];
    let mut v = k.clone();
    let rc = unsafe { download(k_ptrs, v_ptrs, &mut k, &mut v, stream) };
    if rc != 0 {
        return rc;
    }
    let mut r = 0;
    while r < slots.len() {
        let slot = slots[r] as usize;
        let mut end = r + 1;
        while end < slots.len()
            && slots[end] == slots[r]
            && pos[end - 1].checked_add(1) == Some(pos[end])
        {
            end += 1;
        }
        let offset = r.wrapping_mul(n_head as usize * 128);
        let rc = unsafe {
            barbatos_glimmer_fa2_prefill_slot_gate_f32(
                q_f32.wrapping_add(offset),
                gate_f32.wrapping_add(offset),
                slots[r],
                pos[r],
                k[slot],
                v[slot],
                out_f32.wrapping_add(offset),
                (end - r) as i32,
                n_head,
                n_head_kv,
                head_dim,
                attn_scale,
                is_swa,
                sliding_window,
                kv_cap,
                kv_nvfp4,
                stream,
            )
        };
        if rc != 0 {
            return rc;
        }
        r = end;
    }
    0
}
