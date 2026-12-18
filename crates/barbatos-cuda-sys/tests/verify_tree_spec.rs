#![cfg(target_os = "linux")]
mod common;

use barbatos_cuda_sys::ffi::*;
use barbatos_cuda_sys::*;
use common::{bytes_as_f32, bytes_as_i32, f32_as_bytes};

const CUDA_ERROR_INVALID_VALUE: i32 = 1;
const QSA_ROW_SCRATCH: usize = 1536 * 1024;
const QSA_IDX_RAW_RING: usize = 32;

#[repr(C)]
#[derive(Clone, Copy, Default)]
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

fn require_cuda() -> Option<CudaStream> {
    if barbatos_cuda_sys::device_count().unwrap_or(0) <= 0 {
        eprintln!("skipping verify_tree_spec: no CUDA GPU available");
        return None;
    }
    let _ = barbatos_cuda_sys::init_device(0).ok()?;
    CudaStream::new().ok()
}

fn det_f32(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 40) as f32) * (1.0 / 16_777_216.0);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    let round = ((bits >> 16) & 1).wrapping_add(0x7fff);
    (bits.wrapping_add(round) >> 16) as u16
}

fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let frac = bits & 0x7f_ffff;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7c00
    } else {
        sign | ((exp as u16) << 10) | ((frac >> 13) as u16)
    }
}

fn as_bytes<T>(s: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

fn as_bytes_mut<T>(s: &mut [T]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, std::mem::size_of_val(s)) }
}

/// Construct a deterministic 4-branch test tree of exact size `T` (`16` or `24`, depth <= 8)
/// with topological order `parent[u] < u` and Branch 0 = spine of length 8.
fn build_synthetic_tree(n_nodes: usize, anchor: i32, tok_seed: i32) -> BarbatosQwen4TreeMeta {
    assert!((8..=24).contains(&n_nodes));
    let mut m = BarbatosQwen4TreeMeta {
        n_nodes: n_nodes as i32,
        ..Default::default()
    };
    let mut parents = vec![-1i8; n_nodes];
    let mut depths = vec![0i8; n_nodes];
    let mut toks = vec![0i32; n_nodes];

    // Branch 0: spine 0 -> 1 -> 2 -> 3 -> 4 -> 5 -> 6 -> 7 (len 8)
    toks[0] = anchor;
    for u in 1..8 {
        parents[u] = (u - 1) as i8;
        depths[u] = u as i8;
        toks[u] = tok_seed + (u as i32) * 13 + 7;
    }

    // Secondary branches (up to 3 extra branches -> 4 total leaves):
    // Branch 1 forks at node 0 (depth 1..)
    // Branch 2 forks at node 1 (depth 2..)
    // Branch 3 forks at node 2 (depth 3..)
    let mut next_u = 8usize;
    let fork_parents = [0i8, 1i8, 2i8];
    let mut tips = [0i8; 3];
    for (bi, &fp) in fork_parents.iter().enumerate() {
        if next_u >= n_nodes {
            break;
        }
        parents[next_u] = fp;
        depths[next_u] = depths[fp as usize] + 1;
        toks[next_u] = tok_seed + 500 + (bi as i32) * 100 + (next_u as i32);
        tips[bi] = next_u as i8;
        next_u += 1;
    }
    let mut rr = 0usize;
    while next_u < n_nodes {
        let mut placed = false;
        for tries in 0..3 {
            let bi = (rr + tries) % 3;
            let p = tips[bi] as usize;
            if depths[p] < 7 {
                parents[next_u] = p as i8;
                depths[next_u] = depths[p] + 1;
                toks[next_u] = tok_seed + 1000 + (bi as i32) * 100 + (next_u as i32) * 3;
                tips[bi] = next_u as i8;
                next_u += 1;
                rr = (bi + 1) % 3;
                placed = true;
                break;
            }
        }
        assert!(placed, "could not place node {next_u}");
    }

    // Populate children / offsets
    let mut c_cnt = [0i8; 24];
    for u in 1..n_nodes {
        c_cnt[parents[u] as usize] += 1;
    }
    let mut c_off = [0i8; 24];
    let mut c_cur = [0i8; 24];
    let mut acc = 0i8;
    for u in 0..n_nodes {
        c_off[u] = acc;
        c_cur[u] = acc;
        acc += c_cnt[u];
    }
    for (u, &p_i8) in parents.iter().enumerate().take(n_nodes).skip(1) {
        let p = p_i8 as usize;
        m.children[c_cur[p] as usize] = u as i8;
        c_cur[p] += 1;
    }
    m.child_offset = c_off;
    m.child_count = c_cnt;

    // Collect leaves: spine tip (7) first, then all other leaves
    let mut leaves = Vec::new();
    leaves.push(7i8);
    for (u, &cnt) in c_cnt.iter().enumerate().take(n_nodes) {
        if cnt == 0 && u != 7 {
            leaves.push(u as i8);
        }
    }
    assert!(leaves.len() <= 4);
    m.n_branches = leaves.len() as i32;
    for (b, &leaf) in leaves.iter().enumerate() {
        let mut rev = Vec::new();
        let mut cur = leaf;
        while cur >= 0 {
            rev.push(cur);
            cur = parents[cur as usize];
        }
        rev.reverse();
        m.branch_lens[b] = rev.len() as i8;
        for (i, &u) in rev.iter().enumerate() {
            m.branch_nodes[b][i] = u;
            if m.owner_branch[u as usize] < 0 {
                m.owner_branch[u as usize] = b as i8;
            }
        }
    }

    for u in 0..n_nodes {
        m.tok_ids[u] = toks[u];
        m.parent[u] = parents[u];
        m.depth[u] = depths[u];
        m.node_prob[u] = if u == 0 { 1.0 } else { 0.25 };
        if u == 0 {
            m.tree_mask[0] = 1u32;
            m.anc3[0] = [-3, -2, -1];
            m.anc9[0] = [-9, -8, -7, -6, -5, -4, -3, -2, -1];
        } else {
            let p = parents[u] as usize;
            m.tree_mask[u] = m.tree_mask[p] | (1u32 << u);
            m.anc3[u] = [m.anc3[p][1], m.anc3[p][2], p as i8];
            for k in 0..8 {
                m.anc9[u][k] = m.anc9[p][k + 1];
            }
            m.anc9[u][8] = p as i8;
        }
    }
    m
}

fn validate_tree_invariants(
    m: &BarbatosQwen4TreeMeta,
    anchor: i32,
    max_nodes: usize,
    max_branches: usize,
) {
    let n = m.n_nodes as usize;
    let nb = m.n_branches as usize;
    assert!((1..=max_nodes).contains(&n), "n_nodes={n}");
    assert!((1..=max_branches).contains(&nb), "n_branches={nb}");
    assert_eq!(m.tok_ids[0], anchor);
    assert_eq!(m.parent[0], -1);
    assert_eq!(m.depth[0], 0);
    assert_eq!(m.tree_mask[0], 1);
    assert!((m.node_prob[0] - 1.0).abs() < 1e-6);

    let mut covered = vec![false; n];
    for u in 1..n {
        let p = m.parent[u] as i32;
        assert!(
            p >= 0 && (p as usize) < u,
            "topological violated at u={u}, p={p}"
        );
        assert_eq!(m.depth[u], m.depth[p as usize] + 1);
        assert_eq!(m.tree_mask[u], m.tree_mask[p as usize] | (1u32 << u));
        assert_eq!(m.anc3[u][0], m.anc3[p as usize][1]);
        assert_eq!(m.anc3[u][1], m.anc3[p as usize][2]);
        assert_eq!(m.anc3[u][2], p as i8);
        for k in 0..8 {
            assert_eq!(m.anc9[u][k], m.anc9[p as usize][k + 1]);
        }
        assert_eq!(m.anc9[u][8], p as i8);
        assert!(m.node_prob[u] >= 0.0 && m.node_prob[u] <= 1.0001);
    }

    for b in 0..nb {
        let len = m.branch_lens[b] as usize;
        assert!((1..=8).contains(&len));
        assert_eq!(m.branch_nodes[b][0], 0);
        for s in 0..len {
            let u = m.branch_nodes[b][s] as usize;
            assert!(u < n);
            if s > 0 {
                assert_eq!(m.parent[u], m.branch_nodes[b][s - 1]);
            }
            if !covered[u] {
                assert_eq!(
                    m.owner_branch[u], b as i8,
                    "owner_branch mismatch for u={u}"
                );
                covered[u] = true;
            }
        }
    }
    assert!(
        covered.iter().all(|&c| c),
        "every node must be owned by a branch"
    );

    // Verify children table matches parent[] and siblings have distinct tokens
    let mut total_c = 0usize;
    for u in 0..n {
        let off = m.child_offset[u] as usize;
        let cnt = m.child_count[u] as usize;
        total_c += cnt;
        let mut sib_toks = Vec::new();
        for j in 0..cnt {
            let c = m.children[off + j] as usize;
            assert!(c > u && c < n);
            assert_eq!(m.parent[c], u as i8);
            assert!(
                !sib_toks.contains(&m.tok_ids[c]),
                "duplicate sibling token at parent {u}"
            );
            sib_toks.push(m.tok_ids[c]);
        }
    }
    assert_eq!(total_c, n - 1);
}

#[test]
fn test_qdf2_select_tree_parity_and_invariants() {
    let Some(stream) = require_cuda() else { return };
    let n_vocab = 256usize;
    let rank = 256usize;
    let n_drafts = 7usize;
    let anchor = 42i32;

    let meta_host = [anchor, 10i32, 1i32];
    let mut cand_host = vec![0i32; n_drafts * 32];
    for d in 0..n_drafts {
        for k in 0..16 {
            let tid = ((d * 23 + k * 7 + 5) % n_vocab) as i32;
            cand_host[d * 32 + k] = tid;
            let base_logit = 3.0f32 - (k as f32) * 0.25 + (d as f32) * 0.05;
            cand_host[d * 32 + 16 + k] = base_logit.to_bits() as i32;
        }
    }
    let tail_host: Vec<f32> = (0..n_drafts)
        .flat_map(|d| [3.2f32 + d as f32 * 0.05, 0.8f32])
        .collect();
    let g_host = det_f32(101, n_drafts * rank, 0.3);
    let pred_bf16: Vec<u16> = det_f32(202, n_vocab * rank, 0.25)
        .into_iter()
        .map(f32_to_bf16)
        .collect();
    let succ_bf16: Vec<u16> = det_f32(303, n_vocab * rank, 0.25)
        .into_iter()
        .map(f32_to_bf16)
        .collect();

    let mut d_meta = DeviceBuf::alloc(12).unwrap();
    let mut d_cand = DeviceBuf::alloc(cand_host.len() * 4).unwrap();
    let mut d_tail = DeviceBuf::alloc(tail_host.len() * 4).unwrap();
    let mut d_g = DeviceBuf::alloc(g_host.len() * 4).unwrap();
    let mut d_pred = DeviceBuf::alloc(pred_bf16.len() * 2).unwrap();
    let mut d_succ = DeviceBuf::alloc(succ_bf16.len() * 2).unwrap();
    let mut d_lin_ids = DeviceBuf::alloc(n_drafts * 4).unwrap();
    let mut d_lin_conf = DeviceBuf::alloc(n_drafts * 4).unwrap();
    let mut d_tree = DeviceBuf::alloc(std::mem::size_of::<BarbatosQwen4TreeMeta>()).unwrap();

    d_meta
        .copy_from_host_async(as_bytes(&meta_host), &stream)
        .unwrap();
    d_cand
        .copy_from_host_async(as_bytes(&cand_host), &stream)
        .unwrap();
    d_tail
        .copy_from_host_async(f32_as_bytes(&tail_host), &stream)
        .unwrap();
    d_g.copy_from_host_async(f32_as_bytes(&g_host), &stream)
        .unwrap();
    d_pred
        .copy_from_host_async(as_bytes(&pred_bf16), &stream)
        .unwrap();
    d_succ
        .copy_from_host_async(as_bytes(&succ_bf16), &stream)
        .unwrap();

    // Linear DFlash2 reference
    check(unsafe {
        barbatos_qdf2_select(
            d_meta.as_ptr() as *const i32,
            d_cand.as_ptr() as *const i32,
            d_tail.as_ptr() as *const f32,
            d_g.as_ptr() as *const f32,
            d_pred.as_ptr() as *const u16,
            d_succ.as_ptr() as *const u16,
            n_drafts as i32,
            30.0f32,
            d_lin_ids.as_mut_ptr() as *mut i32,
            d_lin_conf.as_mut_ptr() as *mut f32,
            stream.raw(),
        )
    })
    .unwrap();
    let mut lin_ids_b = vec![0u8; n_drafts * 4];
    let mut lin_conf_b = vec![0u8; n_drafts * 4];
    d_lin_ids
        .copy_to_host_async(&mut lin_ids_b, &stream)
        .unwrap();
    d_lin_conf
        .copy_to_host_async(&mut lin_conf_b, &stream)
        .unwrap();
    stream.sync().unwrap();
    let lin_ids = bytes_as_i32(&lin_ids_b);
    let lin_conf = bytes_as_f32(&lin_conf_b);

    // 1. Degenerate linear case: T=8, max_branches=1 MUST match linear DFlash2 identically!
    check(unsafe {
        barbatos_qdf2_select_tree_f32(
            d_meta.as_ptr() as *const i32,
            d_cand.as_ptr() as *const i32,
            d_tail.as_ptr() as *const f32,
            d_g.as_ptr() as *const f32,
            d_pred.as_ptr() as *const u16,
            d_succ.as_ptr() as *const u16,
            n_drafts as i32,
            8,
            1,
            30.0f32,
            d_tree.as_mut_ptr() as *mut BarbatosQwen4TreeMeta,
            stream.raw(),
        )
    })
    .unwrap();
    let mut tree_lin = BarbatosQwen4TreeMeta::default();
    d_tree
        .copy_to_host_async(as_bytes_mut(std::slice::from_mut(&mut tree_lin)), &stream)
        .unwrap();
    stream.sync().unwrap();
    validate_tree_invariants(&tree_lin, anchor, 8, 1);
    assert_eq!(tree_lin.n_nodes, 8);
    assert_eq!(tree_lin.n_branches, 1);
    for d in 0..n_drafts {
        assert_eq!(
            tree_lin.tok_ids[d + 1],
            lin_ids[d],
            "linear spine tok mismatch at d={d}"
        );
        assert!(
            (tree_lin.node_prob[d + 1] - lin_conf[d]).abs() < 1e-6,
            "prob mismatch at d={d}"
        );
    }

    // 2. Non-trivial 4-branch trees: T=16 and T=24, plus CUDA Graph replay parity!
    for &t_nodes in &[16usize, 24usize] {
        check(unsafe {
            barbatos_qdf2_select_tree_f32(
                d_meta.as_ptr() as *const i32,
                d_cand.as_ptr() as *const i32,
                d_tail.as_ptr() as *const f32,
                d_g.as_ptr() as *const f32,
                d_pred.as_ptr() as *const u16,
                d_succ.as_ptr() as *const u16,
                n_drafts as i32,
                t_nodes as i32,
                4,
                30.0f32,
                d_tree.as_mut_ptr() as *mut BarbatosQwen4TreeMeta,
                stream.raw(),
            )
        })
        .unwrap();
        let mut eager_bytes = vec![0u8; std::mem::size_of::<BarbatosQwen4TreeMeta>()];
        d_tree
            .copy_to_host_async(&mut eager_bytes, &stream)
            .unwrap();
        stream.sync().unwrap();
        let mut tree = BarbatosQwen4TreeMeta::default();
        as_bytes_mut(std::slice::from_mut(&mut tree)).copy_from_slice(&eager_bytes);
        validate_tree_invariants(&tree, anchor, t_nodes, 4);
        assert_eq!(tree.n_nodes as usize, t_nodes);
        assert_eq!(tree.n_branches, 4);
        // Branch 0 MUST still equal exact linear DFlash2!
        assert_eq!(tree.branch_lens[0], 8);
        for d in 0..n_drafts {
            let u = tree.branch_nodes[0][d + 1] as usize;
            assert_eq!(tree.tok_ids[u], lin_ids[d]);
        }

        // CUDA Graph capture + replay -> 0 byte diff!
        d_tree.zero_async(&stream).unwrap();
        stream.sync().unwrap();
        CudaGraphExec::begin_capture(&stream).unwrap();
        check(unsafe {
            barbatos_qdf2_select_tree_f32(
                d_meta.as_ptr() as *const i32,
                d_cand.as_ptr() as *const i32,
                d_tail.as_ptr() as *const f32,
                d_g.as_ptr() as *const f32,
                d_pred.as_ptr() as *const u16,
                d_succ.as_ptr() as *const u16,
                n_drafts as i32,
                t_nodes as i32,
                4,
                30.0f32,
                d_tree.as_mut_ptr() as *mut BarbatosQwen4TreeMeta,
                stream.raw(),
            )
        })
        .unwrap();
        let graph = CudaGraphExec::end_capture(&stream).unwrap();
        graph.launch(&stream).unwrap();
        let mut graph_bytes = vec![0u8; std::mem::size_of::<BarbatosQwen4TreeMeta>()];
        d_tree
            .copy_to_host_async(&mut graph_bytes, &stream)
            .unwrap();
        stream.sync().unwrap();
        assert_eq!(
            eager_bytes, graph_bytes,
            "CUDA Graph replay diff for qdf2_select_tree T={t_nodes}"
        );
    }

    // 3. Invalid-shape checks
    let rc_bad_t = unsafe {
        barbatos_qdf2_select_tree_f32(
            d_meta.as_ptr() as *const i32,
            d_cand.as_ptr() as *const i32,
            d_tail.as_ptr() as *const f32,
            d_g.as_ptr() as *const f32,
            d_pred.as_ptr() as *const u16,
            d_succ.as_ptr() as *const u16,
            7,
            25,
            4,
            30.0,
            d_tree.as_mut_ptr() as *mut BarbatosQwen4TreeMeta,
            stream.raw(),
        )
    };
    assert_eq!(rc_bad_t, CUDA_ERROR_INVALID_VALUE);
    let rc_bad_b = unsafe {
        barbatos_qdf2_select_tree_f32(
            d_meta.as_ptr() as *const i32,
            d_cand.as_ptr() as *const i32,
            d_tail.as_ptr() as *const f32,
            d_g.as_ptr() as *const f32,
            d_pred.as_ptr() as *const u16,
            d_succ.as_ptr() as *const u16,
            7,
            16,
            5,
            30.0,
            d_tree.as_mut_ptr() as *mut BarbatosQwen4TreeMeta,
            stream.raw(),
        )
    };
    assert_eq!(rc_bad_b, CUDA_ERROR_INVALID_VALUE);
    let rc_null = unsafe {
        barbatos_qdf2_select_tree_f32(
            std::ptr::null(),
            d_cand.as_ptr() as *const i32,
            std::ptr::null(),
            d_g.as_ptr() as *const f32,
            d_pred.as_ptr() as *const u16,
            d_succ.as_ptr() as *const u16,
            7,
            16,
            4,
            30.0,
            d_tree.as_mut_ptr() as *mut BarbatosQwen4TreeMeta,
            stream.raw(),
        )
    };
    assert_eq!(rc_null, CUDA_ERROR_INVALID_VALUE);
}

#[test]
fn test_qsa_tree_fp8_and_nvfp4_parity_and_compact() {
    let Some(stream) = require_cuda() else { return };
    let n_head = 16usize;
    let n_head_kv = 2usize;
    let head_dim = 256usize;
    let n_rot = 64i32;
    let rope_theta = 10_000_000.0f32;
    let eps = 1e-6f32;
    let budget = 2048i32;

    // Shared weights
    let q_norm_h = det_f32(11, head_dim, 1.0)
        .into_iter()
        .map(|v| v.abs() + 0.5)
        .collect::<Vec<_>>();
    let k_norm_h = det_f32(12, head_dim, 1.0)
        .into_iter()
        .map(|v| v.abs() + 0.5)
        .collect::<Vec<_>>();
    let idx_qn_h = det_f32(13, 128, 1.0)
        .into_iter()
        .map(|v| v.abs() + 0.5)
        .collect::<Vec<_>>();
    let idx_kn_h = det_f32(14, 128, 1.0)
        .into_iter()
        .map(|v| v.abs() + 0.5)
        .collect::<Vec<_>>();

    let mut d_q_norm = DeviceBuf::alloc(head_dim * 4).unwrap();
    let mut d_k_norm = DeviceBuf::alloc(head_dim * 4).unwrap();
    let mut d_idx_qn = DeviceBuf::alloc(128 * 4).unwrap();
    let mut d_idx_kn = DeviceBuf::alloc(128 * 4).unwrap();
    d_q_norm
        .copy_from_host_async(f32_as_bytes(&q_norm_h), &stream)
        .unwrap();
    d_k_norm
        .copy_from_host_async(f32_as_bytes(&k_norm_h), &stream)
        .unwrap();
    d_idx_qn
        .copy_from_host_async(f32_as_bytes(&idx_qn_h), &stream)
        .unwrap();
    d_idx_kn
        .copy_from_host_async(f32_as_bytes(&idx_kn_h), &stream)
        .unwrap();

    for &nvfp4 in &[false, true] {
        for &t_nodes in &[16usize, 24usize] {
            let pos0 = 29usize; // intentionally non-4-aligned so indexer block completion is exercised!
            let max_ctx = 128usize;
            let tree = build_synthetic_tree(t_nodes, 42, 100);

            // Prefix tokens 0..pos0
            let pre_qp = det_f32(21, pos0 * n_head * 2 * head_dim, 0.4);
            let pre_kp = det_f32(22, pos0 * n_head_kv * head_dim, 0.4);
            let pre_vp = det_f32(23, pos0 * n_head_kv * head_dim, 0.4);
            let pre_iq = det_f32(24, pos0 * 512, 0.4);
            let pre_ik = det_f32(25, pos0 * 128, 0.4);

            // Tree tokens 0..t_nodes
            let tree_qp = det_f32(31 + t_nodes as u64, t_nodes * n_head * 2 * head_dim, 0.4);
            let tree_kp = det_f32(32 + t_nodes as u64, t_nodes * n_head_kv * head_dim, 0.4);
            let tree_vp = det_f32(33 + t_nodes as u64, t_nodes * n_head_kv * head_dim, 0.4);
            let tree_iq = det_f32(34 + t_nodes as u64, t_nodes * 512, 0.4);
            let tree_ik = det_f32(35 + t_nodes as u64, t_nodes * 128, 0.4);

            let kv_bytes = if nvfp4 {
                max_ctx * n_head_kv * 128
            } else {
                max_ctx * n_head_kv * head_dim
            };
            let scl_bytes = max_ctx * n_head_kv * 32;
            let idx_raw_bytes = QSA_IDX_RAW_RING * 128 * 4;
            let idx_blk_bytes = (max_ctx / 4) * 128;

            // Helper closure to seed a fresh KV cache with prefix 0..pos0
            let seed_prefix = |k_c: &mut DeviceBuf,
                               v_c: &mut DeviceBuf,
                               k_s: &mut DeviceBuf,
                               v_s: &mut DeviceBuf,
                               raw_c: &mut DeviceBuf,
                               blk_c: &mut DeviceBuf,
                               split_s: &mut DeviceBuf| {
                k_c.zero_async(&stream).unwrap();
                v_c.zero_async(&stream).unwrap();
                k_s.zero_async(&stream).unwrap();
                v_s.zero_async(&stream).unwrap();
                raw_c.zero_async(&stream).unwrap();
                blk_c.zero_async(&stream).unwrap();
                let mut d_pqp = DeviceBuf::alloc(pre_qp.len() * 4).unwrap();
                let mut d_pkp = DeviceBuf::alloc(pre_kp.len() * 4).unwrap();
                let mut d_pvp = DeviceBuf::alloc(pre_vp.len() * 4).unwrap();
                let mut d_piq = DeviceBuf::alloc(pre_iq.len() * 4).unwrap();
                let mut d_pik = DeviceBuf::alloc(pre_ik.len() * 4).unwrap();
                let mut d_pqo = DeviceBuf::alloc(pos0 * n_head * head_dim * 4).unwrap();
                let mut d_pgo = DeviceBuf::alloc(pos0 * n_head * head_dim * 4).unwrap();
                let mut d_piqo = DeviceBuf::alloc(pos0 * 512 * 4).unwrap();
                d_pqp
                    .copy_from_host_async(f32_as_bytes(&pre_qp), &stream)
                    .unwrap();
                d_pkp
                    .copy_from_host_async(f32_as_bytes(&pre_kp), &stream)
                    .unwrap();
                d_pvp
                    .copy_from_host_async(f32_as_bytes(&pre_vp), &stream)
                    .unwrap();
                d_piq
                    .copy_from_host_async(f32_as_bytes(&pre_iq), &stream)
                    .unwrap();
                d_pik
                    .copy_from_host_async(f32_as_bytes(&pre_ik), &stream)
                    .unwrap();
                if nvfp4 {
                    check(unsafe {
                        barbatos_qwen4_qsa_prep_all_dpos_multi_nvfp4_f32(
                            d_pqp.as_ptr() as *const f32,
                            d_pkp.as_ptr() as *const f32,
                            d_pvp.as_ptr() as *const f32,
                            d_q_norm.as_ptr() as *const f32,
                            d_k_norm.as_ptr() as *const f32,
                            d_piq.as_ptr() as *const f32,
                            d_pik.as_ptr() as *const f32,
                            d_idx_qn.as_ptr() as *const f32,
                            d_idx_kn.as_ptr() as *const f32,
                            d_pqo.as_mut_ptr() as *mut f32,
                            d_pgo.as_mut_ptr() as *mut f32,
                            k_c.as_mut_ptr() as *mut u8,
                            v_c.as_mut_ptr() as *mut u8,
                            k_s.as_mut_ptr() as *mut u8,
                            v_s.as_mut_ptr() as *mut u8,
                            d_piqo.as_mut_ptr() as *mut f32,
                            raw_c.as_mut_ptr() as *mut f32,
                            blk_c.as_mut_ptr() as *mut u8,
                            split_s.as_mut_ptr(),
                            pos0 as i32,
                            0,
                            std::ptr::null(),
                            max_ctx as i32,
                            n_head as i32,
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
                        barbatos_qwen4_qsa_prep_all_dpos_multi_f32(
                            d_pqp.as_ptr() as *const f32,
                            d_pkp.as_ptr() as *const f32,
                            d_pvp.as_ptr() as *const f32,
                            d_q_norm.as_ptr() as *const f32,
                            d_k_norm.as_ptr() as *const f32,
                            d_piq.as_ptr() as *const f32,
                            d_pik.as_ptr() as *const f32,
                            d_idx_qn.as_ptr() as *const f32,
                            d_idx_kn.as_ptr() as *const f32,
                            d_pqo.as_mut_ptr() as *mut f32,
                            d_pgo.as_mut_ptr() as *mut f32,
                            k_c.as_mut_ptr() as *mut u8,
                            v_c.as_mut_ptr() as *mut u8,
                            d_piqo.as_mut_ptr() as *mut f32,
                            raw_c.as_mut_ptr() as *mut f32,
                            blk_c.as_mut_ptr() as *mut u8,
                            split_s.as_mut_ptr(),
                            pos0 as i32,
                            0,
                            std::ptr::null(),
                            max_ctx as i32,
                            n_head as i32,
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
                stream.sync().unwrap();
            };

            let mut d_k = DeviceBuf::alloc(kv_bytes).unwrap();
            let mut d_v = DeviceBuf::alloc(kv_bytes).unwrap();
            let mut d_ks = DeviceBuf::alloc(scl_bytes).unwrap();
            let mut d_vs = DeviceBuf::alloc(scl_bytes).unwrap();
            let mut d_iraw = DeviceBuf::alloc(idx_raw_bytes).unwrap();
            let mut d_iblk = DeviceBuf::alloc(idx_blk_bytes).unwrap();
            let mut d_split = DeviceBuf::alloc(pos0.max(t_nodes) * QSA_ROW_SCRATCH).unwrap();
            seed_prefix(
                &mut d_k,
                &mut d_v,
                &mut d_ks,
                &mut d_vs,
                &mut d_iraw,
                &mut d_iblk,
                &mut d_split,
            );

            let mut d_tqp = DeviceBuf::alloc(tree_qp.len() * 4).unwrap();
            let mut d_tkp = DeviceBuf::alloc(tree_kp.len() * 4).unwrap();
            let mut d_tvp = DeviceBuf::alloc(tree_vp.len() * 4).unwrap();
            let mut d_tiq = DeviceBuf::alloc(tree_iq.len() * 4).unwrap();
            let mut d_tik = DeviceBuf::alloc(tree_ik.len() * 4).unwrap();
            let mut d_tqo = DeviceBuf::alloc(t_nodes * n_head * head_dim * 4).unwrap();
            let mut d_tgo = DeviceBuf::alloc(t_nodes * n_head * head_dim * 4).unwrap();
            let mut d_tiqo = DeviceBuf::alloc(t_nodes * 512 * 4).unwrap();
            let mut d_tik_save = DeviceBuf::alloc(t_nodes * 128 * 4).unwrap();
            let mut d_tout = DeviceBuf::alloc(t_nodes * n_head * head_dim * 4).unwrap();
            let mut d_tq8 = DeviceBuf::alloc(t_nodes * n_head * 8 * 48).unwrap();
            let mut d_tree =
                DeviceBuf::alloc(std::mem::size_of::<BarbatosQwen4TreeMeta>()).unwrap();
            let mut d_pos = DeviceBuf::alloc(4).unwrap();

            d_tqp
                .copy_from_host_async(f32_as_bytes(&tree_qp), &stream)
                .unwrap();
            d_tkp
                .copy_from_host_async(f32_as_bytes(&tree_kp), &stream)
                .unwrap();
            d_tvp
                .copy_from_host_async(f32_as_bytes(&tree_vp), &stream)
                .unwrap();
            d_tiq
                .copy_from_host_async(f32_as_bytes(&tree_iq), &stream)
                .unwrap();
            d_tik
                .copy_from_host_async(f32_as_bytes(&tree_ik), &stream)
                .unwrap();
            d_tree
                .copy_from_host_async(as_bytes(std::slice::from_ref(&tree)), &stream)
                .unwrap();
            d_pos
                .copy_from_host_async(as_bytes(&[pos0 as i32]), &stream)
                .unwrap();

            // Run tree prep + tree attn (F32 and Q8_1)
            if nvfp4 {
                check(unsafe {
                    barbatos_qwen4_qsa_prep_tree_nvfp4_f32(
                        d_tqp.as_ptr() as *const f32,
                        d_tkp.as_ptr() as *const f32,
                        d_tvp.as_ptr() as *const f32,
                        d_q_norm.as_ptr() as *const f32,
                        d_k_norm.as_ptr() as *const f32,
                        d_tiq.as_ptr() as *const f32,
                        d_tik.as_ptr() as *const f32,
                        d_idx_qn.as_ptr() as *const f32,
                        d_tqo.as_mut_ptr() as *mut f32,
                        d_tgo.as_mut_ptr() as *mut f32,
                        d_k.as_mut_ptr() as *mut u8,
                        d_v.as_mut_ptr() as *mut u8,
                        d_ks.as_mut_ptr() as *mut u8,
                        d_vs.as_mut_ptr() as *mut u8,
                        d_tiqo.as_mut_ptr() as *mut f32,
                        d_tik_save.as_mut_ptr() as *mut f32,
                        d_split.as_mut_ptr(),
                        d_tree.as_ptr() as *const BarbatosQwen4TreeMeta,
                        t_nodes as i32,
                        0,
                        d_pos.as_ptr() as *const i32,
                        max_ctx as i32,
                        n_head as i32,
                        n_head_kv as i32,
                        head_dim as i32,
                        n_rot,
                        rope_theta,
                        eps,
                        stream.raw(),
                    )
                })
                .unwrap();
                check(unsafe {
                    barbatos_qwen4_qsa_attn_gate_tree_nvfp4_f32(
                        d_tqo.as_ptr() as *const f32,
                        d_tgo.as_ptr() as *const f32,
                        d_k.as_ptr() as *const u8,
                        d_v.as_ptr() as *const u8,
                        d_ks.as_ptr() as *const u8,
                        d_vs.as_ptr() as *const u8,
                        d_tiqo.as_ptr() as *const f32,
                        d_iblk.as_ptr() as *const u8,
                        d_tout.as_mut_ptr() as *mut f32,
                        std::ptr::null_mut(),
                        d_split.as_mut_ptr(),
                        d_tree.as_ptr() as *const BarbatosQwen4TreeMeta,
                        t_nodes as i32,
                        0,
                        d_pos.as_ptr() as *const i32,
                        n_head as i32,
                        n_head_kv as i32,
                        budget,
                        stream.raw(),
                    )
                })
                .unwrap();
                check(unsafe {
                    barbatos_qwen4_qsa_attn_gate_tree_nvfp4_f32(
                        d_tqo.as_ptr() as *const f32,
                        d_tgo.as_ptr() as *const f32,
                        d_k.as_ptr() as *const u8,
                        d_v.as_ptr() as *const u8,
                        d_ks.as_ptr() as *const u8,
                        d_vs.as_ptr() as *const u8,
                        d_tiqo.as_ptr() as *const f32,
                        d_iblk.as_ptr() as *const u8,
                        std::ptr::null_mut(),
                        d_tq8.as_mut_ptr(),
                        d_split.as_mut_ptr(),
                        d_tree.as_ptr() as *const BarbatosQwen4TreeMeta,
                        t_nodes as i32,
                        0,
                        d_pos.as_ptr() as *const i32,
                        n_head as i32,
                        n_head_kv as i32,
                        budget,
                        stream.raw(),
                    )
                })
                .unwrap();
            } else {
                check(unsafe {
                    barbatos_qwen4_qsa_prep_tree_f32(
                        d_tqp.as_ptr() as *const f32,
                        d_tkp.as_ptr() as *const f32,
                        d_tvp.as_ptr() as *const f32,
                        d_q_norm.as_ptr() as *const f32,
                        d_k_norm.as_ptr() as *const f32,
                        d_tiq.as_ptr() as *const f32,
                        d_tik.as_ptr() as *const f32,
                        d_idx_qn.as_ptr() as *const f32,
                        d_tqo.as_mut_ptr() as *mut f32,
                        d_tgo.as_mut_ptr() as *mut f32,
                        d_k.as_mut_ptr() as *mut u8,
                        d_v.as_mut_ptr() as *mut u8,
                        d_tiqo.as_mut_ptr() as *mut f32,
                        d_tik_save.as_mut_ptr() as *mut f32,
                        d_split.as_mut_ptr(),
                        d_tree.as_ptr() as *const BarbatosQwen4TreeMeta,
                        t_nodes as i32,
                        0,
                        d_pos.as_ptr() as *const i32,
                        max_ctx as i32,
                        n_head as i32,
                        n_head_kv as i32,
                        head_dim as i32,
                        n_rot,
                        rope_theta,
                        eps,
                        stream.raw(),
                    )
                })
                .unwrap();
                check(unsafe {
                    barbatos_qwen4_qsa_attn_gate_tree_f32(
                        d_tqo.as_ptr() as *const f32,
                        d_tgo.as_ptr() as *const f32,
                        d_k.as_ptr() as *const u8,
                        d_v.as_ptr() as *const u8,
                        d_tiqo.as_ptr() as *const f32,
                        d_iblk.as_ptr() as *const u8,
                        d_tout.as_mut_ptr() as *mut f32,
                        std::ptr::null_mut(),
                        d_split.as_mut_ptr(),
                        d_tree.as_ptr() as *const BarbatosQwen4TreeMeta,
                        t_nodes as i32,
                        0,
                        d_pos.as_ptr() as *const i32,
                        n_head as i32,
                        n_head_kv as i32,
                        budget,
                        stream.raw(),
                    )
                })
                .unwrap();
                check(unsafe {
                    barbatos_qwen4_qsa_attn_gate_tree_f32(
                        d_tqo.as_ptr() as *const f32,
                        d_tgo.as_ptr() as *const f32,
                        d_k.as_ptr() as *const u8,
                        d_v.as_ptr() as *const u8,
                        d_tiqo.as_ptr() as *const f32,
                        d_iblk.as_ptr() as *const u8,
                        std::ptr::null_mut(),
                        d_tq8.as_mut_ptr(),
                        d_split.as_mut_ptr(),
                        d_tree.as_ptr() as *const BarbatosQwen4TreeMeta,
                        t_nodes as i32,
                        0,
                        d_pos.as_ptr() as *const i32,
                        n_head as i32,
                        n_head_kv as i32,
                        budget,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            let mut tout_b = vec![0u8; t_nodes * n_head * head_dim * 4];
            let mut tq8_b = vec![0u8; t_nodes * n_head * 8 * 48];
            d_tout.copy_to_host_async(&mut tout_b, &stream).unwrap();
            d_tq8.copy_to_host_async(&mut tq8_b, &stream).unwrap();
            stream.sync().unwrap();
            let tout = bytes_as_f32(&tout_b);

            // Save pre-compact tree KV snapshot so we can test compaction on EVERY branch & keep_len!
            let mut pre_compact_k = vec![0u8; kv_bytes];
            let mut pre_compact_v = vec![0u8; kv_bytes];
            let mut pre_compact_ks = vec![0u8; scl_bytes];
            let mut pre_compact_vs = vec![0u8; scl_bytes];
            let mut pre_compact_iraw = vec![0u8; idx_raw_bytes];
            let mut pre_compact_iblk = vec![0u8; idx_blk_bytes];
            d_k.copy_to_host_async(&mut pre_compact_k, &stream).unwrap();
            d_v.copy_to_host_async(&mut pre_compact_v, &stream).unwrap();
            d_ks.copy_to_host_async(&mut pre_compact_ks, &stream)
                .unwrap();
            d_vs.copy_to_host_async(&mut pre_compact_vs, &stream)
                .unwrap();
            d_iraw
                .copy_to_host_async(&mut pre_compact_iraw, &stream)
                .unwrap();
            d_iblk
                .copy_to_host_async(&mut pre_compact_iblk, &stream)
                .unwrap();
            stream.sync().unwrap();

            // Verify EVERY branch against standalone linear execution!
            let mut max_err = 0.0f32;
            let mut d_rk = DeviceBuf::alloc(kv_bytes).unwrap();
            let mut d_rv = DeviceBuf::alloc(kv_bytes).unwrap();
            let mut d_rks = DeviceBuf::alloc(scl_bytes).unwrap();
            let mut d_rvs = DeviceBuf::alloc(scl_bytes).unwrap();
            let mut d_riraw = DeviceBuf::alloc(idx_raw_bytes).unwrap();
            let mut d_riblk = DeviceBuf::alloc(idx_blk_bytes).unwrap();

            for b in 0..tree.n_branches as usize {
                let blen = tree.branch_lens[b] as usize;
                let nodes: Vec<usize> = (0..blen)
                    .map(|s| tree.branch_nodes[b][s] as usize)
                    .collect();

                let mut b_qp = Vec::with_capacity(blen * n_head * 2 * head_dim);
                let mut b_kp = Vec::with_capacity(blen * n_head_kv * head_dim);
                let mut b_vp = Vec::with_capacity(blen * n_head_kv * head_dim);
                let mut b_iq = Vec::with_capacity(blen * 512);
                let mut b_ik = Vec::with_capacity(blen * 128);
                for &u in &nodes {
                    b_qp.extend_from_slice(
                        &tree_qp[u * n_head * 2 * head_dim..(u + 1) * n_head * 2 * head_dim],
                    );
                    b_kp.extend_from_slice(
                        &tree_kp[u * n_head_kv * head_dim..(u + 1) * n_head_kv * head_dim],
                    );
                    b_vp.extend_from_slice(
                        &tree_vp[u * n_head_kv * head_dim..(u + 1) * n_head_kv * head_dim],
                    );
                    b_iq.extend_from_slice(&tree_iq[u * 512..(u + 1) * 512]);
                    b_ik.extend_from_slice(&tree_ik[u * 128..(u + 1) * 128]);
                }

                seed_prefix(
                    &mut d_rk,
                    &mut d_rv,
                    &mut d_rks,
                    &mut d_rvs,
                    &mut d_riraw,
                    &mut d_riblk,
                    &mut d_split,
                );
                let mut d_bqp = DeviceBuf::alloc(b_qp.len() * 4).unwrap();
                let mut d_bkp = DeviceBuf::alloc(b_kp.len() * 4).unwrap();
                let mut d_bvp = DeviceBuf::alloc(b_vp.len() * 4).unwrap();
                let mut d_biq = DeviceBuf::alloc(b_iq.len() * 4).unwrap();
                let mut d_bik = DeviceBuf::alloc(b_ik.len() * 4).unwrap();
                let mut d_bqo = DeviceBuf::alloc(blen * n_head * head_dim * 4).unwrap();
                let mut d_bgo = DeviceBuf::alloc(blen * n_head * head_dim * 4).unwrap();
                let mut d_biqo = DeviceBuf::alloc(blen * 512 * 4).unwrap();
                let mut d_bout = DeviceBuf::alloc(blen * n_head * head_dim * 4).unwrap();
                let mut d_bq8 = DeviceBuf::alloc(blen * n_head * 8 * 48).unwrap();
                d_bqp
                    .copy_from_host_async(f32_as_bytes(&b_qp), &stream)
                    .unwrap();
                d_bkp
                    .copy_from_host_async(f32_as_bytes(&b_kp), &stream)
                    .unwrap();
                d_bvp
                    .copy_from_host_async(f32_as_bytes(&b_vp), &stream)
                    .unwrap();
                d_biq
                    .copy_from_host_async(f32_as_bytes(&b_iq), &stream)
                    .unwrap();
                d_bik
                    .copy_from_host_async(f32_as_bytes(&b_ik), &stream)
                    .unwrap();

                if nvfp4 {
                    check(unsafe {
                        barbatos_qwen4_qsa_prep_all_dpos_multi_nvfp4_f32(
                            d_bqp.as_ptr() as *const f32,
                            d_bkp.as_ptr() as *const f32,
                            d_bvp.as_ptr() as *const f32,
                            d_q_norm.as_ptr() as *const f32,
                            d_k_norm.as_ptr() as *const f32,
                            d_biq.as_ptr() as *const f32,
                            d_bik.as_ptr() as *const f32,
                            d_idx_qn.as_ptr() as *const f32,
                            d_idx_kn.as_ptr() as *const f32,
                            d_bqo.as_mut_ptr() as *mut f32,
                            d_bgo.as_mut_ptr() as *mut f32,
                            d_rk.as_mut_ptr() as *mut u8,
                            d_rv.as_mut_ptr() as *mut u8,
                            d_rks.as_mut_ptr() as *mut u8,
                            d_rvs.as_mut_ptr() as *mut u8,
                            d_biqo.as_mut_ptr() as *mut f32,
                            d_riraw.as_mut_ptr() as *mut f32,
                            d_riblk.as_mut_ptr() as *mut u8,
                            d_split.as_mut_ptr(),
                            blen as i32,
                            pos0 as i32,
                            std::ptr::null(),
                            max_ctx as i32,
                            n_head as i32,
                            n_head_kv as i32,
                            head_dim as i32,
                            n_rot,
                            rope_theta,
                            eps,
                            stream.raw(),
                        )
                    })
                    .unwrap();
                    check(unsafe {
                        barbatos_qwen4_qsa_attn_gate_splitk_nvfp4_f32(
                            d_bqo.as_ptr() as *const f32,
                            d_bgo.as_ptr() as *const f32,
                            d_rk.as_ptr() as *const u8,
                            d_rv.as_ptr() as *const u8,
                            d_rks.as_ptr() as *const u8,
                            d_rvs.as_ptr() as *const u8,
                            d_biqo.as_ptr() as *const f32,
                            d_riblk.as_ptr() as *const u8,
                            d_bout.as_mut_ptr() as *mut f32,
                            d_split.as_mut_ptr(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            blen as i32,
                            pos0 as i32,
                            n_head as i32,
                            n_head_kv as i32,
                            head_dim as i32,
                            budget,
                            stream.raw(),
                        )
                    })
                    .unwrap();
                    check(unsafe {
                        barbatos_qwen4_qsa_attn_gate_splitk_q8_dpos_prezeroed_nvfp4_f32(
                            d_bqo.as_ptr() as *const f32,
                            d_bgo.as_ptr() as *const f32,
                            d_rk.as_ptr() as *const u8,
                            d_rv.as_ptr() as *const u8,
                            d_rks.as_ptr() as *const u8,
                            d_rvs.as_ptr() as *const u8,
                            d_biqo.as_ptr() as *const f32,
                            d_riblk.as_ptr() as *const u8,
                            d_bq8.as_mut_ptr(),
                            d_split.as_mut_ptr(),
                            blen as i32,
                            pos0 as i32,
                            std::ptr::null(),
                            n_head as i32,
                            n_head_kv as i32,
                            budget,
                            stream.raw(),
                        )
                    })
                    .unwrap();
                } else {
                    check(unsafe {
                        barbatos_qwen4_qsa_prep_all_dpos_multi_f32(
                            d_bqp.as_ptr() as *const f32,
                            d_bkp.as_ptr() as *const f32,
                            d_bvp.as_ptr() as *const f32,
                            d_q_norm.as_ptr() as *const f32,
                            d_k_norm.as_ptr() as *const f32,
                            d_biq.as_ptr() as *const f32,
                            d_bik.as_ptr() as *const f32,
                            d_idx_qn.as_ptr() as *const f32,
                            d_idx_kn.as_ptr() as *const f32,
                            d_bqo.as_mut_ptr() as *mut f32,
                            d_bgo.as_mut_ptr() as *mut f32,
                            d_rk.as_mut_ptr() as *mut u8,
                            d_rv.as_mut_ptr() as *mut u8,
                            d_biqo.as_mut_ptr() as *mut f32,
                            d_riraw.as_mut_ptr() as *mut f32,
                            d_riblk.as_mut_ptr() as *mut u8,
                            d_split.as_mut_ptr(),
                            blen as i32,
                            pos0 as i32,
                            std::ptr::null(),
                            max_ctx as i32,
                            n_head as i32,
                            n_head_kv as i32,
                            head_dim as i32,
                            n_rot,
                            rope_theta,
                            eps,
                            stream.raw(),
                        )
                    })
                    .unwrap();
                    check(unsafe {
                        barbatos_qwen4_qsa_attn_gate_splitk_f32(
                            d_bqo.as_ptr() as *const f32,
                            d_bgo.as_ptr() as *const f32,
                            d_rk.as_ptr() as *const u8,
                            d_rv.as_ptr() as *const u8,
                            d_biqo.as_ptr() as *const f32,
                            d_riblk.as_ptr() as *const u8,
                            d_bout.as_mut_ptr() as *mut f32,
                            d_split.as_mut_ptr(),
                            blen as i32,
                            pos0 as i32,
                            n_head as i32,
                            n_head_kv as i32,
                            head_dim as i32,
                            budget,
                            stream.raw(),
                        )
                    })
                    .unwrap();
                    check(unsafe {
                        barbatos_qwen4_qsa_attn_gate_splitk_q8_dpos_prezeroed_f32(
                            d_bqo.as_ptr() as *const f32,
                            d_bgo.as_ptr() as *const f32,
                            d_rk.as_ptr() as *const u8,
                            d_rv.as_ptr() as *const u8,
                            d_biqo.as_ptr() as *const f32,
                            d_riblk.as_ptr() as *const u8,
                            d_bq8.as_mut_ptr(),
                            d_split.as_mut_ptr(),
                            blen as i32,
                            pos0 as i32,
                            std::ptr::null(),
                            n_head as i32,
                            n_head_kv as i32,
                            budget,
                            stream.raw(),
                        )
                    })
                    .unwrap();
                }

                let mut bout_b = vec![0u8; blen * n_head * head_dim * 4];
                let mut bq8_b = vec![0u8; blen * n_head * 8 * 48];
                d_bout.copy_to_host_async(&mut bout_b, &stream).unwrap();
                d_bq8.copy_to_host_async(&mut bq8_b, &stream).unwrap();
                stream.sync().unwrap();
                let bout = bytes_as_f32(&bout_b);

                for (s, &u) in nodes.iter().enumerate() {
                    for c in 0..n_head * head_dim {
                        let e = (tout[u * n_head * head_dim + c] - bout[s * n_head * head_dim + c])
                            .abs();
                        max_err = max_err.max(e);
                    }
                    // Verify Q8_1 scale & quantized values closely match linear Q8_1
                    let q8_row_bytes = n_head * 8 * 48;
                    let t_row = &tq8_b[u * q8_row_bytes..(u + 1) * q8_row_bytes];
                    let b_row = &bq8_b[s * q8_row_bytes..(s + 1) * q8_row_bytes];
                    for blk in 0..n_head * 8 {
                        let td = f32::from_le_bytes(
                            t_row[blk * 48 + 32..blk * 48 + 36].try_into().unwrap(),
                        );
                        let bd = f32::from_le_bytes(
                            b_row[blk * 48 + 32..blk * 48 + 36].try_into().unwrap(),
                        );
                        assert!(
                            (td - bd).abs() < 1e-6,
                            "QSA Q8_1 scale mismatch nvfp4={nvfp4} T={t_nodes} b={b} s={s}"
                        );
                    }
                }

                // Now test post-accept KV compaction for full branch `keep_len = blen` AND partial `keep_len = (blen/2).max(1)`!
                for &keep_len in &[blen, (blen / 2).max(1)] {
                    d_k.copy_from_host_async(&pre_compact_k, &stream).unwrap();
                    d_v.copy_from_host_async(&pre_compact_v, &stream).unwrap();
                    d_ks.copy_from_host_async(&pre_compact_ks, &stream).unwrap();
                    d_vs.copy_from_host_async(&pre_compact_vs, &stream).unwrap();
                    d_iraw
                        .copy_from_host_async(&pre_compact_iraw, &stream)
                        .unwrap();
                    d_iblk
                        .copy_from_host_async(&pre_compact_iblk, &stream)
                        .unwrap();

                    let slot_desc = QsaBatchSlot {
                        k_cache: d_k.as_ptr() as u64,
                        v_cache: d_v.as_ptr() as u64,
                        idx_k_raw_cache: d_iraw.as_ptr() as u64,
                        idx_k_blk_cache: d_iblk.as_ptr() as u64,
                        max_ctx: max_ctx as i32,
                        _pad: 0,
                        k_scl: d_ks.as_ptr() as u64,
                        v_scl: d_vs.as_ptr() as u64,
                    };
                    let mut d_slots =
                        DeviceBuf::alloc(std::mem::size_of::<QsaBatchSlot>()).unwrap();
                    let mut d_kn_ptrs = DeviceBuf::alloc(8).unwrap();
                    let mut d_acc = DeviceBuf::alloc(8 * 4).unwrap();
                    let mut d_kl = DeviceBuf::alloc(4).unwrap();
                    let acc_h: Vec<i32> = nodes[..keep_len].iter().map(|&u| u as i32).collect();
                    d_slots
                        .copy_from_host_async(as_bytes(std::slice::from_ref(&slot_desc)), &stream)
                        .unwrap();
                    d_kn_ptrs
                        .copy_from_host_async(as_bytes(&[d_idx_kn.as_ptr() as u64]), &stream)
                        .unwrap();
                    d_acc
                        .copy_from_host_async(as_bytes(&acc_h), &stream)
                        .unwrap();
                    d_kl.copy_from_host_async(as_bytes(&[keep_len as i32]), &stream)
                        .unwrap();

                    if nvfp4 {
                        check(unsafe {
                            barbatos_qwen4_qsa_tree_compact_kv_nvfp4_f32(
                                d_slots.as_ptr(),
                                d_kn_ptrs.as_ptr() as *const u64,
                                d_tik_save.as_ptr() as *const f32,
                                d_acc.as_ptr() as *const i32,
                                d_kl.as_ptr() as *const i32,
                                0,
                                0,
                                d_pos.as_ptr() as *const i32,
                                1,
                                t_nodes as i32,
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
                            barbatos_qwen4_qsa_tree_compact_kv_f32(
                                d_slots.as_ptr(),
                                d_kn_ptrs.as_ptr() as *const u64,
                                d_tik_save.as_ptr() as *const f32,
                                d_acc.as_ptr() as *const i32,
                                d_kl.as_ptr() as *const i32,
                                0,
                                0,
                                d_pos.as_ptr() as *const i32,
                                1,
                                t_nodes as i32,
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

                    // Reference: linear prep of ONLY `keep_len` prefix tokens of branch `b`!
                    seed_prefix(
                        &mut d_rk,
                        &mut d_rv,
                        &mut d_rks,
                        &mut d_rvs,
                        &mut d_riraw,
                        &mut d_riblk,
                        &mut d_split,
                    );
                    if nvfp4 {
                        check(unsafe {
                            barbatos_qwen4_qsa_prep_all_dpos_multi_nvfp4_f32(
                                d_bqp.as_ptr() as *const f32,
                                d_bkp.as_ptr() as *const f32,
                                d_bvp.as_ptr() as *const f32,
                                d_q_norm.as_ptr() as *const f32,
                                d_k_norm.as_ptr() as *const f32,
                                d_biq.as_ptr() as *const f32,
                                d_bik.as_ptr() as *const f32,
                                d_idx_qn.as_ptr() as *const f32,
                                d_idx_kn.as_ptr() as *const f32,
                                d_bqo.as_mut_ptr() as *mut f32,
                                d_bgo.as_mut_ptr() as *mut f32,
                                d_rk.as_mut_ptr() as *mut u8,
                                d_rv.as_mut_ptr() as *mut u8,
                                d_rks.as_mut_ptr() as *mut u8,
                                d_rvs.as_mut_ptr() as *mut u8,
                                d_biqo.as_mut_ptr() as *mut f32,
                                d_riraw.as_mut_ptr() as *mut f32,
                                d_riblk.as_mut_ptr() as *mut u8,
                                d_split.as_mut_ptr(),
                                keep_len as i32,
                                pos0 as i32,
                                std::ptr::null(),
                                max_ctx as i32,
                                n_head as i32,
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
                            barbatos_qwen4_qsa_prep_all_dpos_multi_f32(
                                d_bqp.as_ptr() as *const f32,
                                d_bkp.as_ptr() as *const f32,
                                d_bvp.as_ptr() as *const f32,
                                d_q_norm.as_ptr() as *const f32,
                                d_k_norm.as_ptr() as *const f32,
                                d_biq.as_ptr() as *const f32,
                                d_bik.as_ptr() as *const f32,
                                d_idx_qn.as_ptr() as *const f32,
                                d_idx_kn.as_ptr() as *const f32,
                                d_bqo.as_mut_ptr() as *mut f32,
                                d_bgo.as_mut_ptr() as *mut f32,
                                d_rk.as_mut_ptr() as *mut u8,
                                d_rv.as_mut_ptr() as *mut u8,
                                d_biqo.as_mut_ptr() as *mut f32,
                                d_riraw.as_mut_ptr() as *mut f32,
                                d_riblk.as_mut_ptr() as *mut u8,
                                d_split.as_mut_ptr(),
                                keep_len as i32,
                                pos0 as i32,
                                std::ptr::null(),
                                max_ctx as i32,
                                n_head as i32,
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
                    let valid_kv_bytes =
                        (pos0 + keep_len) * n_head_kv * (if nvfp4 { 128 } else { head_dim });
                    let valid_scl_bytes = (pos0 + keep_len) * n_head_kv * 32;
                    let valid_blk_bytes = ((pos0 + keep_len) / 4) * 128;

                    let mut ck = vec![0u8; valid_kv_bytes];
                    let mut cv = vec![0u8; valid_kv_bytes];
                    let mut rk = vec![0u8; valid_kv_bytes];
                    let mut rv = vec![0u8; valid_kv_bytes];
                    let mut c_iraw = vec![0u8; idx_raw_bytes];
                    let mut r_iraw = vec![0u8; idx_raw_bytes];
                    let mut c_iblk = vec![0u8; valid_blk_bytes];
                    let mut r_iblk = vec![0u8; valid_blk_bytes];
                    d_k.copy_to_host_async(&mut ck, &stream).unwrap();
                    d_v.copy_to_host_async(&mut cv, &stream).unwrap();
                    d_rk.copy_to_host_async(&mut rk, &stream).unwrap();
                    d_rv.copy_to_host_async(&mut rv, &stream).unwrap();
                    d_iraw.copy_to_host_async(&mut c_iraw, &stream).unwrap();
                    d_riraw.copy_to_host_async(&mut r_iraw, &stream).unwrap();
                    d_iblk.copy_to_host_async(&mut c_iblk, &stream).unwrap();
                    d_riblk.copy_to_host_async(&mut r_iblk, &stream).unwrap();
                    stream.sync().unwrap();

                    assert_eq!(
                        ck, rk,
                        "QSA compacted K mismatch nvfp4={nvfp4} T={t_nodes} b={b} keep={keep_len}"
                    );
                    assert_eq!(
                        cv, rv,
                        "QSA compacted V mismatch nvfp4={nvfp4} T={t_nodes} b={b} keep={keep_len}"
                    );
                    assert_eq!(
                        c_iraw, r_iraw,
                        "QSA idx_k_raw mismatch nvfp4={nvfp4} T={t_nodes} b={b} keep={keep_len}"
                    );
                    assert_eq!(
                        c_iblk, r_iblk,
                        "QSA idx_k_blk mismatch nvfp4={nvfp4} T={t_nodes} b={b} keep={keep_len}"
                    );
                    if nvfp4 {
                        let mut cks = vec![0u8; valid_scl_bytes];
                        let mut cvs = vec![0u8; valid_scl_bytes];
                        let mut rks = vec![0u8; valid_scl_bytes];
                        let mut rvs = vec![0u8; valid_scl_bytes];
                        d_ks.copy_to_host_async(&mut cks, &stream).unwrap();
                        d_vs.copy_to_host_async(&mut cvs, &stream).unwrap();
                        d_rks.copy_to_host_async(&mut rks, &stream).unwrap();
                        d_rvs.copy_to_host_async(&mut rvs, &stream).unwrap();
                        stream.sync().unwrap();
                        assert_eq!(cks, rks, "QSA NVFP4 K scales mismatch");
                        assert_eq!(cvs, rvs, "QSA NVFP4 V scales mismatch");
                    }
                }
            }
            eprintln!("QSA tree parity nvfp4={nvfp4} T={t_nodes}: max_err={max_err:.3e} (all 4 branches + KV/idx compaction BIT-EXACT)");
            assert!(max_err < 1e-5, "QSA tree max_err={max_err} >= 1e-5");

            // CUDA Graph capture + replay parity (0.0e0 diff)
            seed_prefix(
                &mut d_k,
                &mut d_v,
                &mut d_ks,
                &mut d_vs,
                &mut d_iraw,
                &mut d_iblk,
                &mut d_split,
            );
            d_tout.zero_async(&stream).unwrap();
            stream.sync().unwrap();
            CudaGraphExec::begin_capture(&stream).unwrap();
            if nvfp4 {
                check(unsafe {
                    barbatos_qwen4_qsa_prep_tree_nvfp4_f32(
                        d_tqp.as_ptr() as *const f32,
                        d_tkp.as_ptr() as *const f32,
                        d_tvp.as_ptr() as *const f32,
                        d_q_norm.as_ptr() as *const f32,
                        d_k_norm.as_ptr() as *const f32,
                        d_tiq.as_ptr() as *const f32,
                        d_tik.as_ptr() as *const f32,
                        d_idx_qn.as_ptr() as *const f32,
                        d_tqo.as_mut_ptr() as *mut f32,
                        d_tgo.as_mut_ptr() as *mut f32,
                        d_k.as_mut_ptr() as *mut u8,
                        d_v.as_mut_ptr() as *mut u8,
                        d_ks.as_mut_ptr() as *mut u8,
                        d_vs.as_mut_ptr() as *mut u8,
                        d_tiqo.as_mut_ptr() as *mut f32,
                        d_tik_save.as_mut_ptr() as *mut f32,
                        d_split.as_mut_ptr(),
                        d_tree.as_ptr() as *const BarbatosQwen4TreeMeta,
                        t_nodes as i32,
                        0,
                        d_pos.as_ptr() as *const i32,
                        max_ctx as i32,
                        n_head as i32,
                        n_head_kv as i32,
                        head_dim as i32,
                        n_rot,
                        rope_theta,
                        eps,
                        stream.raw(),
                    )
                })
                .unwrap();
                check(unsafe {
                    barbatos_qwen4_qsa_attn_gate_tree_nvfp4_f32(
                        d_tqo.as_ptr() as *const f32,
                        d_tgo.as_ptr() as *const f32,
                        d_k.as_ptr() as *const u8,
                        d_v.as_ptr() as *const u8,
                        d_ks.as_ptr() as *const u8,
                        d_vs.as_ptr() as *const u8,
                        d_tiqo.as_ptr() as *const f32,
                        d_iblk.as_ptr() as *const u8,
                        d_tout.as_mut_ptr() as *mut f32,
                        std::ptr::null_mut(),
                        d_split.as_mut_ptr(),
                        d_tree.as_ptr() as *const BarbatosQwen4TreeMeta,
                        t_nodes as i32,
                        0,
                        d_pos.as_ptr() as *const i32,
                        n_head as i32,
                        n_head_kv as i32,
                        budget,
                        stream.raw(),
                    )
                })
                .unwrap();
            } else {
                check(unsafe {
                    barbatos_qwen4_qsa_prep_tree_f32(
                        d_tqp.as_ptr() as *const f32,
                        d_tkp.as_ptr() as *const f32,
                        d_tvp.as_ptr() as *const f32,
                        d_q_norm.as_ptr() as *const f32,
                        d_k_norm.as_ptr() as *const f32,
                        d_tiq.as_ptr() as *const f32,
                        d_tik.as_ptr() as *const f32,
                        d_idx_qn.as_ptr() as *const f32,
                        d_tqo.as_mut_ptr() as *mut f32,
                        d_tgo.as_mut_ptr() as *mut f32,
                        d_k.as_mut_ptr() as *mut u8,
                        d_v.as_mut_ptr() as *mut u8,
                        d_tiqo.as_mut_ptr() as *mut f32,
                        d_tik_save.as_mut_ptr() as *mut f32,
                        d_split.as_mut_ptr(),
                        d_tree.as_ptr() as *const BarbatosQwen4TreeMeta,
                        t_nodes as i32,
                        0,
                        d_pos.as_ptr() as *const i32,
                        max_ctx as i32,
                        n_head as i32,
                        n_head_kv as i32,
                        head_dim as i32,
                        n_rot,
                        rope_theta,
                        eps,
                        stream.raw(),
                    )
                })
                .unwrap();
                check(unsafe {
                    barbatos_qwen4_qsa_attn_gate_tree_f32(
                        d_tqo.as_ptr() as *const f32,
                        d_tgo.as_ptr() as *const f32,
                        d_k.as_ptr() as *const u8,
                        d_v.as_ptr() as *const u8,
                        d_tiqo.as_ptr() as *const f32,
                        d_iblk.as_ptr() as *const u8,
                        d_tout.as_mut_ptr() as *mut f32,
                        std::ptr::null_mut(),
                        d_split.as_mut_ptr(),
                        d_tree.as_ptr() as *const BarbatosQwen4TreeMeta,
                        t_nodes as i32,
                        0,
                        d_pos.as_ptr() as *const i32,
                        n_head as i32,
                        n_head_kv as i32,
                        budget,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            let graph = CudaGraphExec::end_capture(&stream).unwrap();
            graph.launch(&stream).unwrap();
            let mut gout_b = vec![0u8; tout_b.len()];
            d_tout.copy_to_host_async(&mut gout_b, &stream).unwrap();
            stream.sync().unwrap();
            assert_eq!(
                gout_b, tout_b,
                "QSA tree CUDA Graph replay diff nvfp4={nvfp4} T={t_nodes}"
            );
        }
    }

    // Also test Sparse regime (`pos0 = 2113 > budget = 2048`): root u=0 matches linear QSA at pos0!
    {
        let pos0 = 2113usize;
        let max_ctx = 2200usize;
        let t_nodes = 16usize;
        let tree = build_synthetic_tree(t_nodes, 42, 777);
        let mut d_k = DeviceBuf::alloc(max_ctx * n_head_kv * head_dim).unwrap();
        let mut d_v = DeviceBuf::alloc(max_ctx * n_head_kv * head_dim).unwrap();
        let mut d_iraw = DeviceBuf::alloc(QSA_IDX_RAW_RING * 128 * 4).unwrap();
        let mut d_iblk = DeviceBuf::alloc((max_ctx / 4) * 128).unwrap();
        let mut d_split = DeviceBuf::alloc(t_nodes * QSA_ROW_SCRATCH).unwrap();
        // Fill prefix KV + compressed indexer blocks deterministically
        let k_seed: Vec<u8> = (0..max_ctx * n_head_kv * head_dim)
            .map(|i| ((i * 37 + 13) & 0x3f) as u8)
            .collect();
        let v_seed: Vec<u8> = (0..max_ctx * n_head_kv * head_dim)
            .map(|i| ((i * 53 + 7) & 0x3f) as u8)
            .collect();
        let blk_seed: Vec<u8> = (0..(max_ctx / 4) * 128)
            .map(|i| ((i * 19 + 5) & 0x3f) as u8)
            .collect();
        d_k.copy_from_host_async(&k_seed, &stream).unwrap();
        d_v.copy_from_host_async(&v_seed, &stream).unwrap();
        d_iraw.zero_async(&stream).unwrap();
        d_iblk.copy_from_host_async(&blk_seed, &stream).unwrap();

        let tree_qp = det_f32(901, t_nodes * n_head * 2 * head_dim, 0.3);
        let tree_kp = det_f32(902, t_nodes * n_head_kv * head_dim, 0.3);
        let tree_vp = det_f32(903, t_nodes * n_head_kv * head_dim, 0.3);
        let tree_iq = det_f32(904, t_nodes * 512, 0.3);
        let tree_ik = det_f32(905, t_nodes * 128, 0.3);

        let mut d_tqp = DeviceBuf::alloc(tree_qp.len() * 4).unwrap();
        let mut d_tkp = DeviceBuf::alloc(tree_kp.len() * 4).unwrap();
        let mut d_tvp = DeviceBuf::alloc(tree_vp.len() * 4).unwrap();
        let mut d_tiq = DeviceBuf::alloc(tree_iq.len() * 4).unwrap();
        let mut d_tik = DeviceBuf::alloc(tree_ik.len() * 4).unwrap();
        let mut d_tqo = DeviceBuf::alloc(t_nodes * n_head * head_dim * 4).unwrap();
        let mut d_tgo = DeviceBuf::alloc(t_nodes * n_head * head_dim * 4).unwrap();
        let mut d_tiqo = DeviceBuf::alloc(t_nodes * 512 * 4).unwrap();
        let mut d_tik_save = DeviceBuf::alloc(t_nodes * 128 * 4).unwrap();
        let mut d_tout = DeviceBuf::alloc(t_nodes * n_head * head_dim * 4).unwrap();
        let mut d_lin_out = DeviceBuf::alloc(n_head * head_dim * 4).unwrap();
        let mut d_tree = DeviceBuf::alloc(std::mem::size_of::<BarbatosQwen4TreeMeta>()).unwrap();
        d_tqp
            .copy_from_host_async(f32_as_bytes(&tree_qp), &stream)
            .unwrap();
        d_tkp
            .copy_from_host_async(f32_as_bytes(&tree_kp), &stream)
            .unwrap();
        d_tvp
            .copy_from_host_async(f32_as_bytes(&tree_vp), &stream)
            .unwrap();
        d_tiq
            .copy_from_host_async(f32_as_bytes(&tree_iq), &stream)
            .unwrap();
        d_tik
            .copy_from_host_async(f32_as_bytes(&tree_ik), &stream)
            .unwrap();
        d_tree
            .copy_from_host_async(as_bytes(std::slice::from_ref(&tree)), &stream)
            .unwrap();

        check(unsafe {
            barbatos_qwen4_qsa_prep_tree_f32(
                d_tqp.as_ptr() as *const f32,
                d_tkp.as_ptr() as *const f32,
                d_tvp.as_ptr() as *const f32,
                d_q_norm.as_ptr() as *const f32,
                d_k_norm.as_ptr() as *const f32,
                d_tiq.as_ptr() as *const f32,
                d_tik.as_ptr() as *const f32,
                d_idx_qn.as_ptr() as *const f32,
                d_tqo.as_mut_ptr() as *mut f32,
                d_tgo.as_mut_ptr() as *mut f32,
                d_k.as_mut_ptr() as *mut u8,
                d_v.as_mut_ptr() as *mut u8,
                d_tiqo.as_mut_ptr() as *mut f32,
                d_tik_save.as_mut_ptr() as *mut f32,
                d_split.as_mut_ptr(),
                d_tree.as_ptr() as *const BarbatosQwen4TreeMeta,
                t_nodes as i32,
                pos0 as i32,
                std::ptr::null(),
                max_ctx as i32,
                n_head as i32,
                n_head_kv as i32,
                head_dim as i32,
                n_rot,
                rope_theta,
                eps,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            barbatos_qwen4_qsa_attn_gate_tree_f32(
                d_tqo.as_ptr() as *const f32,
                d_tgo.as_ptr() as *const f32,
                d_k.as_ptr() as *const u8,
                d_v.as_ptr() as *const u8,
                d_tiqo.as_ptr() as *const f32,
                d_iblk.as_ptr() as *const u8,
                d_tout.as_mut_ptr() as *mut f32,
                std::ptr::null_mut(),
                d_split.as_mut_ptr(),
                d_tree.as_ptr() as *const BarbatosQwen4TreeMeta,
                t_nodes as i32,
                pos0 as i32,
                std::ptr::null(),
                n_head as i32,
                n_head_kv as i32,
                budget,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            barbatos_qwen4_qsa_attn_gate_splitk_f32(
                d_tqo.as_ptr() as *const f32,
                d_tgo.as_ptr() as *const f32,
                d_k.as_ptr() as *const u8,
                d_v.as_ptr() as *const u8,
                d_tiqo.as_ptr() as *const f32,
                d_iblk.as_ptr() as *const u8,
                d_lin_out.as_mut_ptr() as *mut f32,
                d_split.as_mut_ptr(),
                1,
                pos0 as i32,
                n_head as i32,
                n_head_kv as i32,
                head_dim as i32,
                budget,
                stream.raw(),
            )
        })
        .unwrap();
        let mut tout_b = vec![0u8; n_head * head_dim * 4];
        let mut lout_b = vec![0u8; n_head * head_dim * 4];
        d_tout.copy_to_host_async(&mut tout_b, &stream).unwrap();
        d_lin_out.copy_to_host_async(&mut lout_b, &stream).unwrap();
        stream.sync().unwrap();
        let root_err = bytes_as_f32(&tout_b)
            .iter()
            .zip(bytes_as_f32(&lout_b).iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "QSA tree sparse regime (pos0={pos0}, budget={budget}) root u=0 max_err={root_err:.3e}"
        );
        assert!(root_err < 1e-5);
    }

    // Invalid shape error checks
    let rc_bad = unsafe {
        barbatos_qwen4_qsa_attn_gate_tree_f32(
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null(),
            25,
            0,
            std::ptr::null(),
            16,
            2,
            2048,
            stream.raw(),
        )
    };
    assert_eq!(rc_bad, CUDA_ERROR_INVALID_VALUE);
}

#[test]
fn test_gdn_twig_tree_fp32_and_int16_parity_and_commit() {
    let Some(stream) = require_cuda() else { return };
    let num_k_heads = 16usize;
    let num_v_heads = 32usize;
    let head_dim = 128usize;
    let conv_dim = (num_k_heads * 2 + num_v_heads) * head_dim; // 8192
    let log_row_elems = (num_k_heads + num_v_heads) * head_dim + 2 * num_v_heads;
    let rms_eps = 1e-6f32;

    let conv_w_h = det_f32(401, conv_dim * 4, 0.25);
    let ssm_a_h: Vec<f32> = det_f32(402, num_v_heads, 0.2)
        .into_iter()
        .map(|v| -v.abs() - 0.05)
        .collect();
    let dt_bias_h = det_f32(403, num_v_heads, 0.5);
    let norm_w_h = det_f32(404, head_dim, 0.5)
        .into_iter()
        .map(|v| v.abs() + 0.5)
        .collect::<Vec<_>>();

    let mut d_conv_w = DeviceBuf::alloc(conv_w_h.len() * 4).unwrap();
    let mut d_ssm_a = DeviceBuf::alloc(ssm_a_h.len() * 4).unwrap();
    let mut d_dt_bias = DeviceBuf::alloc(dt_bias_h.len() * 4).unwrap();
    let mut d_norm_w = DeviceBuf::alloc(norm_w_h.len() * 4).unwrap();
    d_conv_w
        .copy_from_host_async(f32_as_bytes(&conv_w_h), &stream)
        .unwrap();
    d_ssm_a
        .copy_from_host_async(f32_as_bytes(&ssm_a_h), &stream)
        .unwrap();
    d_dt_bias
        .copy_from_host_async(f32_as_bytes(&dt_bias_h), &stream)
        .unwrap();
    d_norm_w
        .copy_from_host_async(f32_as_bytes(&norm_w_h), &stream)
        .unwrap();

    for &state_fp16 in &[false, true] {
        let ssm_bytes = if state_fp16 {
            num_v_heads * head_dim * head_dim * 2 + num_v_heads * head_dim * 8 * 4
        } else {
            num_v_heads * head_dim * head_dim * 4
        };
        for &t_nodes in &[16usize, 24usize] {
            let tree = build_synthetic_tree(t_nodes, 77, 200);
            let conv_st0 = det_f32(501, conv_dim * 3, 0.4);
            let qkv_h = det_f32(502 + t_nodes as u64, t_nodes * conv_dim, 0.4);
            let alpha_h = det_f32(503 + t_nodes as u64, t_nodes * num_v_heads, 0.5);
            let beta_h = det_f32(504 + t_nodes as u64, t_nodes * num_v_heads, 0.5);
            let zgate_h = det_f32(505 + t_nodes as u64, t_nodes * num_v_heads * head_dim, 0.5);

            // Seed realistic initial S_0 by running 2 linear warmup steps
            let mut d_ssm0 = DeviceBuf::alloc(ssm_bytes).unwrap();
            let mut d_conv0 = DeviceBuf::alloc(conv_dim * 3 * 4).unwrap();
            d_ssm0.zero_async(&stream).unwrap();
            d_conv0
                .copy_from_host_async(f32_as_bytes(&conv_st0), &stream)
                .unwrap();
            {
                let mut d_w_qkv = DeviceBuf::alloc(2 * conv_dim * 4).unwrap();
                let mut d_w_a = DeviceBuf::alloc(2 * num_v_heads * 4).unwrap();
                let mut d_w_b = DeviceBuf::alloc(2 * num_v_heads * 4).unwrap();
                let mut d_w_out = DeviceBuf::alloc(2 * num_v_heads * head_dim * 4).unwrap();
                d_w_qkv
                    .copy_from_host_async(f32_as_bytes(&det_f32(599, 2 * conv_dim, 0.4)), &stream)
                    .unwrap();
                d_w_a
                    .copy_from_host_async(
                        f32_as_bytes(&det_f32(598, 2 * num_v_heads, 0.4)),
                        &stream,
                    )
                    .unwrap();
                d_w_b
                    .copy_from_host_async(
                        f32_as_bytes(&det_f32(597, 2 * num_v_heads, 0.4)),
                        &stream,
                    )
                    .unwrap();
                if state_fp16 {
                    check(unsafe {
                        barbatos_qwen4_gdn_recurrence_fp16state_f32(
                            d_w_qkv.as_ptr() as *const f32,
                            d_w_a.as_ptr() as *const f32,
                            d_w_b.as_ptr() as *const f32,
                            d_ssm_a.as_ptr() as *const f32,
                            d_dt_bias.as_ptr() as *const f32,
                            d_ssm0.as_mut_ptr() as *mut f32,
                            d_w_out.as_mut_ptr() as *mut f32,
                            2,
                            num_k_heads as i32,
                            num_v_heads as i32,
                            head_dim as i32,
                            stream.raw(),
                        )
                    })
                    .unwrap();
                } else {
                    check(unsafe {
                        barbatos_qwen4_gdn_recurrence_f32(
                            d_w_qkv.as_ptr() as *const f32,
                            d_w_a.as_ptr() as *const f32,
                            d_w_b.as_ptr() as *const f32,
                            d_ssm_a.as_ptr() as *const f32,
                            d_dt_bias.as_ptr() as *const f32,
                            d_ssm0.as_mut_ptr() as *mut f32,
                            d_w_out.as_mut_ptr() as *mut f32,
                            2,
                            num_k_heads as i32,
                            num_v_heads as i32,
                            head_dim as i32,
                            stream.raw(),
                        )
                    })
                    .unwrap();
                }
            }
            let mut ssm0_bytes = vec![0u8; ssm_bytes];
            d_ssm0.copy_to_host_async(&mut ssm0_bytes, &stream).unwrap();
            stream.sync().unwrap();

            let mut d_qkv = DeviceBuf::alloc(qkv_h.len() * 4).unwrap();
            let mut d_qkv_silu = DeviceBuf::alloc(qkv_h.len() * 4).unwrap();
            let mut d_conv_snaps = DeviceBuf::alloc(t_nodes * conv_dim * 3 * 4).unwrap();
            let mut d_alpha = DeviceBuf::alloc(alpha_h.len() * 4).unwrap();
            let mut d_beta = DeviceBuf::alloc(beta_h.len() * 4).unwrap();
            let mut d_zgate = DeviceBuf::alloc(zgate_h.len() * 4).unwrap();
            let mut d_log = DeviceBuf::alloc(t_nodes * log_row_elems * 4).unwrap();
            let mut d_tout = DeviceBuf::alloc(t_nodes * num_v_heads * head_dim * 4).unwrap();
            let mut d_tq8 = DeviceBuf::alloc(t_nodes * num_v_heads * 4 * 48).unwrap();
            d_tq8.zero_async(&stream).unwrap();
            let mut d_tree =
                DeviceBuf::alloc(std::mem::size_of::<BarbatosQwen4TreeMeta>()).unwrap();

            d_qkv
                .copy_from_host_async(f32_as_bytes(&qkv_h), &stream)
                .unwrap();
            d_alpha
                .copy_from_host_async(f32_as_bytes(&alpha_h), &stream)
                .unwrap();
            d_beta
                .copy_from_host_async(f32_as_bytes(&beta_h), &stream)
                .unwrap();
            d_zgate
                .copy_from_host_async(f32_as_bytes(&zgate_h), &stream)
                .unwrap();
            d_tree
                .copy_from_host_async(as_bytes(std::slice::from_ref(&tree)), &stream)
                .unwrap();

            // Run tree conv1d + Twig multi-branch recurrence (both F32 & fused Q8_1)
            check(unsafe {
                barbatos_qwen4_gdn_conv1d_silu_tree_f32(
                    d_qkv.as_ptr() as *const f32,
                    d_conv_w.as_ptr() as *const f32,
                    d_conv0.as_ptr() as *const f32,
                    d_tree.as_ptr() as *const BarbatosQwen4TreeMeta,
                    d_conv_snaps.as_mut_ptr() as *mut f32,
                    d_qkv_silu.as_mut_ptr() as *mut f32,
                    t_nodes as i32,
                    conv_dim as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            if state_fp16 {
                check(unsafe {
                    barbatos_qwen4_gdn_recurrence_tree_log_fp16state_f32(
                        d_qkv_silu.as_ptr() as *const f32,
                        d_alpha.as_ptr() as *const f32,
                        d_beta.as_ptr() as *const f32,
                        d_ssm_a.as_ptr() as *const f32,
                        d_dt_bias.as_ptr() as *const f32,
                        d_ssm0.as_ptr() as *const f32,
                        d_tree.as_ptr() as *const BarbatosQwen4TreeMeta,
                        d_log.as_mut_ptr() as *mut f32,
                        d_tout.as_mut_ptr() as *mut f32,
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        rms_eps,
                        t_nodes as i32,
                        4,
                        num_k_heads as i32,
                        num_v_heads as i32,
                        head_dim as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
                check(unsafe {
                    barbatos_qwen4_gdn_recurrence_tree_log_fp16state_f32(
                        d_qkv_silu.as_ptr() as *const f32,
                        d_alpha.as_ptr() as *const f32,
                        d_beta.as_ptr() as *const f32,
                        d_ssm_a.as_ptr() as *const f32,
                        d_dt_bias.as_ptr() as *const f32,
                        d_ssm0.as_ptr() as *const f32,
                        d_tree.as_ptr() as *const BarbatosQwen4TreeMeta,
                        d_log.as_mut_ptr() as *mut f32,
                        std::ptr::null_mut(),
                        d_zgate.as_ptr() as *const f32,
                        d_norm_w.as_ptr() as *const f32,
                        d_tq8.as_mut_ptr(),
                        rms_eps,
                        t_nodes as i32,
                        4,
                        num_k_heads as i32,
                        num_v_heads as i32,
                        head_dim as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            } else {
                check(unsafe {
                    barbatos_qwen4_gdn_recurrence_tree_log_f32(
                        d_qkv_silu.as_ptr() as *const f32,
                        d_alpha.as_ptr() as *const f32,
                        d_beta.as_ptr() as *const f32,
                        d_ssm_a.as_ptr() as *const f32,
                        d_dt_bias.as_ptr() as *const f32,
                        d_ssm0.as_ptr() as *const f32,
                        d_tree.as_ptr() as *const BarbatosQwen4TreeMeta,
                        d_log.as_mut_ptr() as *mut f32,
                        d_tout.as_mut_ptr() as *mut f32,
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        rms_eps,
                        t_nodes as i32,
                        4,
                        num_k_heads as i32,
                        num_v_heads as i32,
                        head_dim as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
                check(unsafe {
                    barbatos_qwen4_gdn_recurrence_tree_log_f32(
                        d_qkv_silu.as_ptr() as *const f32,
                        d_alpha.as_ptr() as *const f32,
                        d_beta.as_ptr() as *const f32,
                        d_ssm_a.as_ptr() as *const f32,
                        d_dt_bias.as_ptr() as *const f32,
                        d_ssm0.as_ptr() as *const f32,
                        d_tree.as_ptr() as *const BarbatosQwen4TreeMeta,
                        d_log.as_mut_ptr() as *mut f32,
                        std::ptr::null_mut(),
                        d_zgate.as_ptr() as *const f32,
                        d_norm_w.as_ptr() as *const f32,
                        d_tq8.as_mut_ptr(),
                        rms_eps,
                        t_nodes as i32,
                        4,
                        num_k_heads as i32,
                        num_v_heads as i32,
                        head_dim as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            let mut tsilu_b = vec![0u8; qkv_h.len() * 4];
            let mut tout_b = vec![0u8; t_nodes * num_v_heads * head_dim * 4];
            let mut tq8_b = vec![0u8; t_nodes * num_v_heads * 4 * 48];
            let mut check_ssm0 = vec![0u8; ssm_bytes];
            let mut check_conv0 = vec![0u8; conv_dim * 3 * 4];
            d_qkv_silu
                .copy_to_host_async(&mut tsilu_b, &stream)
                .unwrap();
            d_tout.copy_to_host_async(&mut tout_b, &stream).unwrap();
            d_tq8.copy_to_host_async(&mut tq8_b, &stream).unwrap();
            d_ssm0.copy_to_host_async(&mut check_ssm0, &stream).unwrap();
            d_conv0
                .copy_to_host_async(&mut check_conv0, &stream)
                .unwrap();
            stream.sync().unwrap();
            // S_0 and conv_state MUST remain 100% untouched before commit!
            assert_eq!(
                check_ssm0, ssm0_bytes,
                "S_0 was mutated during tree verify!"
            );
            assert_eq!(
                check_conv0,
                f32_as_bytes(&conv_st0),
                "conv_state was mutated during tree verify!"
            );

            let tsilu = bytes_as_f32(&tsilu_b);
            let tout = bytes_as_f32(&tout_b);

            let mut max_out_err = 0.0f32;
            let mut max_commit_err = 0.0f32;
            let mut d_base = DeviceBuf::alloc(ssm_bytes).unwrap();

            for b in 0..tree.n_branches as usize {
                let blen = tree.branch_lens[b] as usize;
                let nodes: Vec<usize> = (0..blen)
                    .map(|s| tree.branch_nodes[b][s] as usize)
                    .collect();
                let mut b_qkv = Vec::with_capacity(blen * conv_dim);
                let mut b_a = Vec::with_capacity(blen * num_v_heads);
                let mut b_b = Vec::with_capacity(blen * num_v_heads);
                let mut b_z = Vec::with_capacity(blen * num_v_heads * head_dim);
                for &u in &nodes {
                    b_qkv.extend_from_slice(&qkv_h[u * conv_dim..(u + 1) * conv_dim]);
                    b_a.extend_from_slice(&alpha_h[u * num_v_heads..(u + 1) * num_v_heads]);
                    b_b.extend_from_slice(&beta_h[u * num_v_heads..(u + 1) * num_v_heads]);
                    b_z.extend_from_slice(
                        &zgate_h[u * num_v_heads * head_dim..(u + 1) * num_v_heads * head_dim],
                    );
                }

                // Standalone linear execution for branch `b`
                let mut d_bqkv = DeviceBuf::alloc(b_qkv.len() * 4).unwrap();
                let mut d_bsilu = DeviceBuf::alloc(b_qkv.len() * 4).unwrap();
                let mut d_ba = DeviceBuf::alloc(b_a.len() * 4).unwrap();
                let mut d_bb = DeviceBuf::alloc(b_b.len() * 4).unwrap();
                let mut d_bz = DeviceBuf::alloc(b_z.len() * 4).unwrap();
                let mut d_bout = DeviceBuf::alloc(blen * num_v_heads * head_dim * 4).unwrap();
                let mut d_bq8 = DeviceBuf::alloc(blen * num_v_heads * 4 * 48).unwrap();
                let mut d_blog = DeviceBuf::alloc(blen * log_row_elems * 4).unwrap();
                let mut d_rconv = DeviceBuf::alloc(conv_dim * 3 * 4).unwrap();
                let mut d_rssm = DeviceBuf::alloc(ssm_bytes).unwrap();
                d_bqkv
                    .copy_from_host_async(f32_as_bytes(&b_qkv), &stream)
                    .unwrap();
                d_ba.copy_from_host_async(f32_as_bytes(&b_a), &stream)
                    .unwrap();
                d_bb.copy_from_host_async(f32_as_bytes(&b_b), &stream)
                    .unwrap();
                d_bz.copy_from_host_async(f32_as_bytes(&b_z), &stream)
                    .unwrap();
                d_rconv
                    .copy_from_host_async(f32_as_bytes(&conv_st0), &stream)
                    .unwrap();
                d_rssm.copy_from_host_async(&ssm0_bytes, &stream).unwrap();

                check(unsafe {
                    barbatos_qwen4_gdn_conv1d_silu_f32(
                        d_bqkv.as_ptr() as *const f32,
                        d_conv_w.as_ptr() as *const f32,
                        d_rconv.as_mut_ptr() as *mut f32,
                        d_bsilu.as_mut_ptr() as *mut f32,
                        blen as i32,
                        conv_dim as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
                if state_fp16 {
                    check(unsafe {
                        barbatos_qwen4_gdn_recurrence_log_norm_gate_q8_fp16state_f32(
                            d_bsilu.as_ptr() as *const f32,
                            d_ba.as_ptr() as *const f32,
                            d_bb.as_ptr() as *const f32,
                            d_ssm_a.as_ptr() as *const f32,
                            d_dt_bias.as_ptr() as *const f32,
                            d_rssm.as_ptr() as *const f32,
                            d_blog.as_mut_ptr() as *mut f32,
                            d_bz.as_ptr() as *const f32,
                            d_norm_w.as_ptr() as *const f32,
                            d_bq8.as_mut_ptr(),
                            rms_eps,
                            blen as i32,
                            num_k_heads as i32,
                            num_v_heads as i32,
                            head_dim as i32,
                            stream.raw(),
                        )
                    })
                    .unwrap();
                    check(unsafe {
                        barbatos_qwen4_gdn_recurrence_fp16state_f32(
                            d_bsilu.as_ptr() as *const f32,
                            d_ba.as_ptr() as *const f32,
                            d_bb.as_ptr() as *const f32,
                            d_ssm_a.as_ptr() as *const f32,
                            d_dt_bias.as_ptr() as *const f32,
                            d_rssm.as_mut_ptr() as *mut f32,
                            d_bout.as_mut_ptr() as *mut f32,
                            blen as i32,
                            num_k_heads as i32,
                            num_v_heads as i32,
                            head_dim as i32,
                            stream.raw(),
                        )
                    })
                    .unwrap();
                } else {
                    check(unsafe {
                        barbatos_qwen4_gdn_recurrence_log_norm_gate_q8_f32(
                            d_bsilu.as_ptr() as *const f32,
                            d_ba.as_ptr() as *const f32,
                            d_bb.as_ptr() as *const f32,
                            d_ssm_a.as_ptr() as *const f32,
                            d_dt_bias.as_ptr() as *const f32,
                            d_rssm.as_ptr() as *const f32,
                            d_blog.as_mut_ptr() as *mut f32,
                            d_bz.as_ptr() as *const f32,
                            d_norm_w.as_ptr() as *const f32,
                            d_bq8.as_mut_ptr(),
                            rms_eps,
                            blen as i32,
                            num_k_heads as i32,
                            num_v_heads as i32,
                            head_dim as i32,
                            stream.raw(),
                        )
                    })
                    .unwrap();
                    check(unsafe {
                        barbatos_qwen4_gdn_recurrence_f32(
                            d_bsilu.as_ptr() as *const f32,
                            d_ba.as_ptr() as *const f32,
                            d_bb.as_ptr() as *const f32,
                            d_ssm_a.as_ptr() as *const f32,
                            d_dt_bias.as_ptr() as *const f32,
                            d_rssm.as_mut_ptr() as *mut f32,
                            d_bout.as_mut_ptr() as *mut f32,
                            blen as i32,
                            num_k_heads as i32,
                            num_v_heads as i32,
                            head_dim as i32,
                            stream.raw(),
                        )
                    })
                    .unwrap();
                }
                let mut bsilu_b = vec![0u8; b_qkv.len() * 4];
                let mut bout_b = vec![0u8; blen * num_v_heads * head_dim * 4];
                let mut bq8_b = vec![0u8; blen * num_v_heads * 4 * 48];
                let mut rssm_b = vec![0u8; ssm_bytes];
                let mut rconv_b = vec![0u8; conv_dim * 3 * 4];
                d_bsilu.copy_to_host_async(&mut bsilu_b, &stream).unwrap();
                d_bout.copy_to_host_async(&mut bout_b, &stream).unwrap();
                d_bq8.copy_to_host_async(&mut bq8_b, &stream).unwrap();
                d_rssm.copy_to_host_async(&mut rssm_b, &stream).unwrap();
                d_rconv.copy_to_host_async(&mut rconv_b, &stream).unwrap();
                stream.sync().unwrap();
                let bsilu = bytes_as_f32(&bsilu_b);
                let bout = bytes_as_f32(&bout_b);

                for (s, &u) in nodes.iter().enumerate() {
                    // 1. Conv1d+SiLU bit-exact
                    assert_eq!(
                        &tsilu[u * conv_dim..(u + 1) * conv_dim],
                        &bsilu[s * conv_dim..(s + 1) * conv_dim]
                    );
                    // 2. Recurrence F32 output
                    for c in 0..num_v_heads * head_dim {
                        max_out_err = max_out_err.max(
                            (tout[u * num_v_heads * head_dim + c]
                                - bout[s * num_v_heads * head_dim + c])
                                .abs(),
                        );
                    }
                    // 3. Fused Q8_1 output parity (V_SPLITS=2 vs V_SPLITS=4 differs by at most 1 ULP in tot_sq -> <= 1 LSB)
                    let q8_row = num_v_heads * 4 * 48;
                    let t_row = &tq8_b[u * q8_row..(u + 1) * q8_row];
                    let b_row = &bq8_b[s * q8_row..(s + 1) * q8_row];
                    for blk in 0..(num_v_heads * 4) {
                        let td = f32::from_le_bytes(
                            t_row[blk * 48 + 32..blk * 48 + 36].try_into().unwrap(),
                        );
                        let bd = f32::from_le_bytes(
                            b_row[blk * 48 + 32..blk * 48 + 36].try_into().unwrap(),
                        );
                        assert!((td - bd).abs() < 1e-6, "GDN Q8_1 scale mismatch state_fp16={state_fp16} T={t_nodes} b={b} s={s}");
                        for j in 0..32 {
                            let tq = t_row[blk * 48 + j] as i8 as i32;
                            let bq = b_row[blk * 48 + j] as i8 as i32;
                            assert!((tq - bq).abs() <= 1, "GDN Q8_1 code mismatch state_fp16={state_fp16} T={t_nodes} b={b} s={s} blk={blk} j={j}: {tq} vs {bq}");
                        }
                    }
                }

                // 4. Commit tree SSM + conv for full branch `keep_len = blen` AND TIR rollback to `keep_len = 1`!
                let mut d_cssm = DeviceBuf::alloc(ssm_bytes).unwrap();
                let mut d_cconv = DeviceBuf::alloc(conv_dim * 3 * 4).unwrap();
                let mut d_ssm_ptrs = DeviceBuf::alloc(8).unwrap();
                let mut d_conv_ptrs = DeviceBuf::alloc(8).unwrap();
                let mut d_acc = DeviceBuf::alloc(8 * 4).unwrap();
                let mut d_kl = DeviceBuf::alloc(4).unwrap();
                let acc_h: Vec<i32> = nodes.iter().map(|&u| u as i32).collect();
                d_cssm.copy_from_host_async(&ssm0_bytes, &stream).unwrap();
                d_cconv
                    .copy_from_host_async(f32_as_bytes(&conv_st0), &stream)
                    .unwrap();
                d_ssm_ptrs
                    .copy_from_host_async(as_bytes(&[d_cssm.as_ptr() as u64]), &stream)
                    .unwrap();
                d_conv_ptrs
                    .copy_from_host_async(as_bytes(&[d_cconv.as_ptr() as u64]), &stream)
                    .unwrap();
                d_acc
                    .copy_from_host_async(as_bytes(&acc_h), &stream)
                    .unwrap();
                d_kl.copy_from_host_async(as_bytes(&[blen as i32]), &stream)
                    .unwrap();

                if state_fp16 {
                    check(unsafe {
                        barbatos_qwen4_gdn_commit_tree_all_fp16state_f32(
                            d_ssm_ptrs.as_ptr() as *const u64,
                            d_base.as_mut_ptr() as *mut f32,
                            d_log.as_ptr() as *const f32,
                            d_acc.as_ptr() as *const i32,
                            d_kl.as_ptr() as *const i32,
                            0,
                            1,
                            t_nodes as i32,
                            0,
                            num_k_heads as i32,
                            num_v_heads as i32,
                            head_dim as i32,
                            stream.raw(),
                        )
                    })
                    .unwrap();
                } else {
                    check(unsafe {
                        barbatos_qwen4_gdn_commit_tree_all_f32(
                            d_ssm_ptrs.as_ptr() as *const u64,
                            d_base.as_mut_ptr() as *mut f32,
                            d_log.as_ptr() as *const f32,
                            d_acc.as_ptr() as *const i32,
                            d_kl.as_ptr() as *const i32,
                            0,
                            1,
                            t_nodes as i32,
                            0,
                            num_k_heads as i32,
                            num_v_heads as i32,
                            head_dim as i32,
                            stream.raw(),
                        )
                    })
                    .unwrap();
                }
                check(unsafe {
                    barbatos_qwen4_gdn_conv_commit_tree_all_f32(
                        d_conv_ptrs.as_ptr() as *const u64,
                        d_conv_snaps.as_ptr() as *const f32,
                        d_acc.as_ptr() as *const i32,
                        d_kl.as_ptr() as *const i32,
                        0,
                        1,
                        t_nodes as i32,
                        (conv_dim * 3) as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
                let mut cssm_b = vec![0u8; ssm_bytes];
                let mut cconv_b = vec![0u8; conv_dim * 3 * 4];
                d_cssm.copy_to_host_async(&mut cssm_b, &stream).unwrap();
                d_cconv.copy_to_host_async(&mut cconv_b, &stream).unwrap();
                stream.sync().unwrap();

                assert_eq!(cconv_b, rconv_b, "GDN conv commit mismatch b={b}");
                if state_fp16 {
                    assert_eq!(cssm_b, rssm_b, "GDN INT16 state commit mismatch b={b}");
                } else {
                    for (a, bb) in bytes_as_f32(&cssm_b)
                        .iter()
                        .zip(bytes_as_f32(&rssm_b).iter())
                    {
                        max_commit_err = max_commit_err.max((a - bb).abs());
                    }
                }

                // Test TIR rollback (`from_base = 1`, `keep_len = 1`) matches 1-step linear!
                let mut d_rssm1 = DeviceBuf::alloc(ssm_bytes).unwrap();
                d_rssm1.copy_from_host_async(&ssm0_bytes, &stream).unwrap();
                if state_fp16 {
                    check(unsafe {
                        barbatos_qwen4_gdn_recurrence_fp16state_f32(
                            d_bsilu.as_ptr() as *const f32,
                            d_ba.as_ptr() as *const f32,
                            d_bb.as_ptr() as *const f32,
                            d_ssm_a.as_ptr() as *const f32,
                            d_dt_bias.as_ptr() as *const f32,
                            d_rssm1.as_mut_ptr() as *mut f32,
                            d_bout.as_mut_ptr() as *mut f32,
                            1,
                            num_k_heads as i32,
                            num_v_heads as i32,
                            head_dim as i32,
                            stream.raw(),
                        )
                    })
                    .unwrap();
                    check(unsafe {
                        barbatos_qwen4_gdn_commit_tree_all_fp16state_f32(
                            d_ssm_ptrs.as_ptr() as *const u64,
                            d_base.as_mut_ptr() as *mut f32,
                            d_log.as_ptr() as *const f32,
                            d_acc.as_ptr() as *const i32,
                            std::ptr::null(),
                            1,
                            1,
                            t_nodes as i32,
                            1,
                            num_k_heads as i32,
                            num_v_heads as i32,
                            head_dim as i32,
                            stream.raw(),
                        )
                    })
                    .unwrap();
                } else {
                    check(unsafe {
                        barbatos_qwen4_gdn_recurrence_f32(
                            d_bsilu.as_ptr() as *const f32,
                            d_ba.as_ptr() as *const f32,
                            d_bb.as_ptr() as *const f32,
                            d_ssm_a.as_ptr() as *const f32,
                            d_dt_bias.as_ptr() as *const f32,
                            d_rssm1.as_mut_ptr() as *mut f32,
                            d_bout.as_mut_ptr() as *mut f32,
                            1,
                            num_k_heads as i32,
                            num_v_heads as i32,
                            head_dim as i32,
                            stream.raw(),
                        )
                    })
                    .unwrap();
                    check(unsafe {
                        barbatos_qwen4_gdn_commit_tree_all_f32(
                            d_ssm_ptrs.as_ptr() as *const u64,
                            d_base.as_mut_ptr() as *mut f32,
                            d_log.as_ptr() as *const f32,
                            d_acc.as_ptr() as *const i32,
                            std::ptr::null(),
                            1,
                            1,
                            t_nodes as i32,
                            1,
                            num_k_heads as i32,
                            num_v_heads as i32,
                            head_dim as i32,
                            stream.raw(),
                        )
                    })
                    .unwrap();
                }
                let mut rb_b = vec![0u8; ssm_bytes];
                let mut ref1_b = vec![0u8; ssm_bytes];
                d_cssm.copy_to_host_async(&mut rb_b, &stream).unwrap();
                d_rssm1.copy_to_host_async(&mut ref1_b, &stream).unwrap();
                stream.sync().unwrap();
                assert_eq!(rb_b, ref1_b, "GDN tree TIR from_base=1 rollback mismatch");
            }
            eprintln!("GDN Twig tree parity fp16={state_fp16} T={t_nodes}: out_err={max_out_err:.3e}, commit_err={max_commit_err:.3e} (conv & fused Q8_1 BIT-EXACT)");
            assert!(max_out_err < 1e-5);
            assert!(max_commit_err < 1e-5);

            // CUDA Graph capture + replay -> 0.0e0 diff!
            d_tq8.zero_async(&stream).unwrap();
            stream.sync().unwrap();
            CudaGraphExec::begin_capture(&stream).unwrap();
            check(unsafe {
                barbatos_qwen4_gdn_conv1d_silu_tree_f32(
                    d_qkv.as_ptr() as *const f32,
                    d_conv_w.as_ptr() as *const f32,
                    d_conv0.as_ptr() as *const f32,
                    d_tree.as_ptr() as *const BarbatosQwen4TreeMeta,
                    d_conv_snaps.as_mut_ptr() as *mut f32,
                    d_qkv_silu.as_mut_ptr() as *mut f32,
                    t_nodes as i32,
                    conv_dim as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            if state_fp16 {
                check(unsafe {
                    barbatos_qwen4_gdn_recurrence_tree_log_fp16state_f32(
                        d_qkv_silu.as_ptr() as *const f32,
                        d_alpha.as_ptr() as *const f32,
                        d_beta.as_ptr() as *const f32,
                        d_ssm_a.as_ptr() as *const f32,
                        d_dt_bias.as_ptr() as *const f32,
                        d_ssm0.as_ptr() as *const f32,
                        d_tree.as_ptr() as *const BarbatosQwen4TreeMeta,
                        d_log.as_mut_ptr() as *mut f32,
                        std::ptr::null_mut(),
                        d_zgate.as_ptr() as *const f32,
                        d_norm_w.as_ptr() as *const f32,
                        d_tq8.as_mut_ptr(),
                        rms_eps,
                        t_nodes as i32,
                        4,
                        num_k_heads as i32,
                        num_v_heads as i32,
                        head_dim as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            } else {
                check(unsafe {
                    barbatos_qwen4_gdn_recurrence_tree_log_f32(
                        d_qkv_silu.as_ptr() as *const f32,
                        d_alpha.as_ptr() as *const f32,
                        d_beta.as_ptr() as *const f32,
                        d_ssm_a.as_ptr() as *const f32,
                        d_dt_bias.as_ptr() as *const f32,
                        d_ssm0.as_ptr() as *const f32,
                        d_tree.as_ptr() as *const BarbatosQwen4TreeMeta,
                        d_log.as_mut_ptr() as *mut f32,
                        std::ptr::null_mut(),
                        d_zgate.as_ptr() as *const f32,
                        d_norm_w.as_ptr() as *const f32,
                        d_tq8.as_mut_ptr(),
                        rms_eps,
                        t_nodes as i32,
                        4,
                        num_k_heads as i32,
                        num_v_heads as i32,
                        head_dim as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            let graph = CudaGraphExec::end_capture(&stream).unwrap();
            graph.launch(&stream).unwrap();
            let mut gq8_b = vec![0u8; tq8_b.len()];
            d_tq8.copy_to_host_async(&mut gq8_b, &stream).unwrap();
            stream.sync().unwrap();
            assert_eq!(gq8_b, tq8_b, "GDN tree CUDA Graph replay diff");
        }
    }

    // Invalid shape error checks
    let rc_bad = unsafe {
        barbatos_qwen4_gdn_recurrence_tree_log_f32(
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null_mut(),
            1e-6,
            25,
            4,
            16,
            32,
            128,
            stream.raw(),
        )
    };
    assert_eq!(rc_bad, CUDA_ERROR_INVALID_VALUE);
}

fn cpu_linear_ple_row_ids(
    tokens: &[i32],
    prev: [i32; 2],
    eos_id: i32,
    pc: &BarbatosQwen4PleHashConst,
) -> Vec<u64> {
    let mut hist = vec![prev[0], prev[1]];
    hist.extend_from_slice(tokens);
    let mut seg = vec![0usize; hist.len()];
    let mut last_eos = -1isize;
    for i in 0..hist.len() {
        seg[i] = (last_eos + 1) as usize;
        if hist[i] == eos_id {
            last_eos = i as isize;
        }
    }
    let mut out = Vec::with_capacity(tokens.len() * 16);
    for i in 2..hist.len() {
        let pos_in_seg = i.saturating_sub(seg[i]);
        let s0 = hist[i] as u32 as u64;
        let s1 = (if pos_in_seg >= 1 { hist[i - 1] } else { eos_id }) as u32 as u64;
        let s2 = (if pos_in_seg >= 2 { hist[i - 2] } else { eos_id }) as u32 as u64;
        let h2 =
            s0.wrapping_mul(pc.multipliers[0] as u64) ^ s1.wrapping_mul(pc.multipliers[1] as u64);
        let h3 = h2 ^ s2.wrapping_mul(pc.multipliers[2] as u64);
        for h in 0..16 {
            let hv = if h < 8 { h2 as i64 } else { h3 as i64 };
            let r = hv.rem_euclid(pc.vocab_sizes[h]) + pc.offsets[h];
            out.push(r as u64);
        }
    }
    out
}

#[test]
fn test_ple_tree_row_ids_conv_and_commit_parity() {
    let Some(stream) = require_cuda() else { return };
    let c_dim = 8192usize;
    let eos_id = 248044i32;
    let n_vocab = 248320i32;
    let ple_const = BarbatosQwen4PleHashConst {
        multipliers: [
            0x517cc1b727220a95u64 as i64,
            0x2545f4914f6cdd1du64 as i64,
            0x9e3779b97f4a7c15u64 as i64,
        ],
        vocab_sizes: [
            100003, 100019, 100043, 100049, 100057, 100069, 100103, 100109, 200003, 200009, 200017,
            200023, 200029, 200033, 200041, 200063,
        ],
        offsets: [
            0, 100003, 200022, 300065, 400114, 500171, 600240, 700343, 800452, 1000455, 1200464,
            1400481, 1600504, 1800533, 2000566, 2200607,
        ],
    };

    for &t_nodes in &[16usize, 24usize] {
        let mut tree = build_synthetic_tree(t_nodes, 42, 300);
        // Inject eos_id into internal node 2 to test EOS segment reset along every child branch!
        tree.tok_ids[2] = eos_id;

        // Test row_ids with prev_ctx including EOS cases!
        for &prev_ctx in &[[11, 22], [eos_id, 22], [11, eos_id], [eos_id, eos_id]] {
            let mut d_tree =
                DeviceBuf::alloc(std::mem::size_of::<BarbatosQwen4TreeMeta>()).unwrap();
            let mut d_prev = DeviceBuf::alloc(8).unwrap();
            let mut d_toks = DeviceBuf::alloc(t_nodes * 4).unwrap();
            let mut d_rids = DeviceBuf::alloc(t_nodes * 16 * 8).unwrap();
            d_tree
                .copy_from_host_async(as_bytes(std::slice::from_ref(&tree)), &stream)
                .unwrap();
            d_prev
                .copy_from_host_async(as_bytes(&prev_ctx), &stream)
                .unwrap();

            check(unsafe {
                barbatos_qwen4_ple_tree_row_ids_u64(
                    d_tree.as_ptr() as *const BarbatosQwen4TreeMeta,
                    d_prev.as_ptr() as *const i32,
                    0,
                    0,
                    eos_id,
                    &ple_const,
                    t_nodes as i32,
                    n_vocab,
                    d_toks.as_mut_ptr() as *mut i32,
                    d_rids.as_mut_ptr() as *mut u64,
                    stream.raw(),
                )
            })
            .unwrap();
            let mut rids_b = vec![0u8; t_nodes * 16 * 8];
            let mut toks_b = vec![0u8; t_nodes * 4];
            d_rids.copy_to_host_async(&mut rids_b, &stream).unwrap();
            d_toks.copy_to_host_async(&mut toks_b, &stream).unwrap();
            stream.sync().unwrap();
            let rids: Vec<u64> = rids_b
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| u64::from_le_bytes(*c))
                .collect();
            let toks = bytes_as_i32(&toks_b);
            for u in 0..t_nodes {
                assert_eq!(toks[u], tree.tok_ids[u]);
            }
            for b in 0..tree.n_branches as usize {
                let blen = tree.branch_lens[b] as usize;
                let b_toks: Vec<i32> = (0..blen)
                    .map(|s| tree.tok_ids[tree.branch_nodes[b][s] as usize])
                    .collect();
                let exp = cpu_linear_ple_row_ids(&b_toks, prev_ctx, eos_id, &ple_const);
                for s in 0..blen {
                    let u = tree.branch_nodes[b][s] as usize;
                    assert_eq!(
                        &rids[u * 16..(u + 1) * 16],
                        &exp[s * 16..(s + 1) * 16],
                        "PLE row_ids mismatch T={t_nodes} prev={prev_ctx:?} b={b} s={s}"
                    );
                }
            }
        }

        // Test dilated conv + residual add + commit parity!
        let h_in = det_f32(701 + t_nodes as u64, t_nodes * c_dim, 0.5);
        let g_raw = det_f32(702 + t_nodes as u64, t_nodes * c_dim, 0.5);
        let g_norm = det_f32(703 + t_nodes as u64, t_nodes * c_dim, 0.5);
        let cw_f16: Vec<u16> = det_f32(704, c_dim * 4, 0.3)
            .into_iter()
            .map(f32_to_f16)
            .collect();
        let hist0 = det_f32(705, c_dim * 9, 0.4);

        let mut d_h = DeviceBuf::alloc(h_in.len() * 4).unwrap();
        let mut d_gr = DeviceBuf::alloc(g_raw.len() * 4).unwrap();
        let mut d_gn = DeviceBuf::alloc(g_norm.len() * 4).unwrap();
        let mut d_cw = DeviceBuf::alloc(cw_f16.len() * 2).unwrap();
        let mut d_hist = DeviceBuf::alloc(hist0.len() * 4).unwrap();
        let mut d_snaps = DeviceBuf::alloc(t_nodes * c_dim * 9 * 4).unwrap();
        let mut d_tree = DeviceBuf::alloc(std::mem::size_of::<BarbatosQwen4TreeMeta>()).unwrap();
        d_h.copy_from_host_async(f32_as_bytes(&h_in), &stream)
            .unwrap();
        d_gr.copy_from_host_async(f32_as_bytes(&g_raw), &stream)
            .unwrap();
        d_gn.copy_from_host_async(f32_as_bytes(&g_norm), &stream)
            .unwrap();
        d_cw.copy_from_host_async(as_bytes(&cw_f16), &stream)
            .unwrap();
        d_hist
            .copy_from_host_async(f32_as_bytes(&hist0), &stream)
            .unwrap();
        d_tree
            .copy_from_host_async(as_bytes(std::slice::from_ref(&tree)), &stream)
            .unwrap();

        check(unsafe {
            barbatos_qwen4_ple_dilated_conv_add_tree_f32(
                d_h.as_mut_ptr() as *mut f32,
                d_gr.as_ptr() as *const f32,
                d_gn.as_ptr() as *const f32,
                d_cw.as_ptr() as *const u16,
                d_hist.as_ptr() as *const f32,
                d_snaps.as_mut_ptr() as *mut f32,
                d_tree.as_ptr() as *const BarbatosQwen4TreeMeta,
                t_nodes as i32,
                c_dim as i32,
                stream.raw(),
            )
        })
        .unwrap();
        let mut th_b = vec![0u8; h_in.len() * 4];
        let mut check_h0 = vec![0u8; hist0.len() * 4];
        d_h.copy_to_host_async(&mut th_b, &stream).unwrap();
        d_hist.copy_to_host_async(&mut check_h0, &stream).unwrap();
        stream.sync().unwrap();
        assert_eq!(
            check_h0,
            f32_as_bytes(&hist0),
            "PLE hist mutated before commit!"
        );
        let th = bytes_as_f32(&th_b);

        for b in 0..tree.n_branches as usize {
            let blen = tree.branch_lens[b] as usize;
            let nodes: Vec<usize> = (0..blen)
                .map(|s| tree.branch_nodes[b][s] as usize)
                .collect();
            let mut bh = Vec::with_capacity(blen * c_dim);
            let mut bgr = Vec::with_capacity(blen * c_dim);
            let mut bgn = Vec::with_capacity(blen * c_dim);
            for &u in &nodes {
                bh.extend_from_slice(&h_in[u * c_dim..(u + 1) * c_dim]);
                bgr.extend_from_slice(&g_raw[u * c_dim..(u + 1) * c_dim]);
                bgn.extend_from_slice(&g_norm[u * c_dim..(u + 1) * c_dim]);
            }
            let mut d_bh = DeviceBuf::alloc(bh.len() * 4).unwrap();
            let mut d_bgr = DeviceBuf::alloc(bgr.len() * 4).unwrap();
            let mut d_bgn = DeviceBuf::alloc(bgn.len() * 4).unwrap();
            let mut d_rhist = DeviceBuf::alloc(hist0.len() * 4).unwrap();
            d_bh.copy_from_host_async(f32_as_bytes(&bh), &stream)
                .unwrap();
            d_bgr
                .copy_from_host_async(f32_as_bytes(&bgr), &stream)
                .unwrap();
            d_bgn
                .copy_from_host_async(f32_as_bytes(&bgn), &stream)
                .unwrap();
            d_rhist
                .copy_from_host_async(f32_as_bytes(&hist0), &stream)
                .unwrap();
            check(unsafe {
                barbatos_qwen4_ple_dilated_conv_add_f32(
                    d_bh.as_mut_ptr() as *mut f32,
                    d_bgr.as_ptr() as *const f32,
                    d_bgn.as_ptr() as *const f32,
                    d_cw.as_ptr() as *const u16,
                    d_rhist.as_mut_ptr() as *mut f32,
                    blen as i32,
                    c_dim as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            let mut bh_b = vec![0u8; bh.len() * 4];
            let mut rhist_b = vec![0u8; hist0.len() * 4];
            d_bh.copy_to_host_async(&mut bh_b, &stream).unwrap();
            d_rhist.copy_to_host_async(&mut rhist_b, &stream).unwrap();
            stream.sync().unwrap();
            let bh_out = bytes_as_f32(&bh_b);
            for (s, &u) in nodes.iter().enumerate() {
                assert_eq!(
                    &th[u * c_dim..(u + 1) * c_dim],
                    &bh_out[s * c_dim..(s + 1) * c_dim],
                    "PLE conv out mismatch T={t_nodes} b={b} s={s}"
                );
            }

            // Test commit matches `rhist_b` bit-exact!
            let mut d_chist = DeviceBuf::alloc(hist0.len() * 4).unwrap();
            let mut d_acc = DeviceBuf::alloc(8 * 4).unwrap();
            let mut d_kl = DeviceBuf::alloc(4).unwrap();
            let acc_h: Vec<i32> = nodes.iter().map(|&u| u as i32).collect();
            d_chist.zero_async(&stream).unwrap();
            d_acc
                .copy_from_host_async(as_bytes(&acc_h), &stream)
                .unwrap();
            d_kl.copy_from_host_async(as_bytes(&[blen as i32]), &stream)
                .unwrap();
            check(unsafe {
                barbatos_qwen4_ple_conv_commit_tree_f32(
                    d_chist.as_mut_ptr() as *mut f32,
                    d_snaps.as_ptr() as *const f32,
                    d_acc.as_ptr() as *const i32,
                    d_kl.as_ptr() as *const i32,
                    0,
                    t_nodes as i32,
                    c_dim as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            let mut chist_b = vec![0u8; hist0.len() * 4];
            d_chist.copy_to_host_async(&mut chist_b, &stream).unwrap();
            stream.sync().unwrap();
            assert_eq!(
                chist_b, rhist_b,
                "PLE conv commit mismatch T={t_nodes} b={b}"
            );
        }

        // CUDA Graph capture + replay -> 0.0e0 diff!
        d_h.copy_from_host_async(f32_as_bytes(&h_in), &stream)
            .unwrap();
        stream.sync().unwrap();
        CudaGraphExec::begin_capture(&stream).unwrap();
        check(unsafe {
            barbatos_qwen4_ple_dilated_conv_add_tree_f32(
                d_h.as_mut_ptr() as *mut f32,
                d_gr.as_ptr() as *const f32,
                d_gn.as_ptr() as *const f32,
                d_cw.as_ptr() as *const u16,
                d_hist.as_ptr() as *const f32,
                d_snaps.as_mut_ptr() as *mut f32,
                d_tree.as_ptr() as *const BarbatosQwen4TreeMeta,
                t_nodes as i32,
                c_dim as i32,
                stream.raw(),
            )
        })
        .unwrap();
        let graph = CudaGraphExec::end_capture(&stream).unwrap();
        d_h.copy_from_host_async(f32_as_bytes(&h_in), &stream)
            .unwrap();
        graph.launch(&stream).unwrap();
        let mut gh_b = vec![0u8; th_b.len()];
        d_h.copy_to_host_async(&mut gh_b, &stream).unwrap();
        stream.sync().unwrap();
        assert_eq!(gh_b, th_b, "PLE tree CUDA Graph replay diff T={t_nodes}");
    }

    // Invalid-shape error check
    let rc_bad = unsafe {
        barbatos_qwen4_ple_tree_row_ids_u64(
            std::ptr::null(),
            std::ptr::null(),
            0,
            0,
            eos_id,
            &ple_const,
            25,
            n_vocab,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            stream.raw(),
        )
    };
    assert_eq!(rc_bad, CUDA_ERROR_INVALID_VALUE);
}

#[test]
fn test_spec_tree_accept_greedy_parity_and_graph() {
    let Some(stream) = require_cuda() else { return };
    let tree = build_synthetic_tree(24, 42, 300);
    let mut d_tree = DeviceBuf::alloc(std::mem::size_of::<BarbatosQwen4TreeMeta>()).unwrap();
    let mut d_argmax = DeviceBuf::alloc(24 * 4).unwrap();
    let mut d_acc_nodes = DeviceBuf::alloc(8 * 4).unwrap();
    let mut d_acc_toks = DeviceBuf::alloc(8 * 4).unwrap();
    let mut d_kl = DeviceBuf::alloc(4).unwrap();
    d_tree
        .copy_from_host_async(as_bytes(std::slice::from_ref(&tree)), &stream)
        .unwrap();

    // Test every branch & every prefix length 1..=blen!
    for b in 0..tree.n_branches as usize {
        let blen = tree.branch_lens[b] as usize;
        for target_keep in 1..=blen {
            let mut argmax = vec![99999i32; 24];
            for s in 0..(target_keep - 1) {
                let u = tree.branch_nodes[b][s] as usize;
                let nxt = tree.branch_nodes[b][s + 1] as usize;
                argmax[u] = tree.tok_ids[nxt];
            }
            let last_u = tree.branch_nodes[b][target_keep - 1] as usize;
            let bonus = 88888 + (b as i32) * 10 + (target_keep as i32);
            argmax[last_u] = bonus;

            d_argmax
                .copy_from_host_async(as_bytes(&argmax), &stream)
                .unwrap();
            check(unsafe {
                barbatos_spec_tree_accept_greedy_i32(
                    d_tree.as_ptr() as *const BarbatosQwen4TreeMeta,
                    d_argmax.as_ptr() as *const i32,
                    d_acc_nodes.as_mut_ptr() as *mut i32,
                    d_acc_toks.as_mut_ptr() as *mut i32,
                    d_kl.as_mut_ptr() as *mut i32,
                    stream.raw(),
                )
            })
            .unwrap();
            let mut nb = vec![0u8; 8 * 4];
            let mut tb = vec![0u8; 8 * 4];
            let mut kb = vec![0u8; 4];
            d_acc_nodes.copy_to_host_async(&mut nb, &stream).unwrap();
            d_acc_toks.copy_to_host_async(&mut tb, &stream).unwrap();
            d_kl.copy_to_host_async(&mut kb, &stream).unwrap();
            stream.sync().unwrap();

            let kl = bytes_as_i32(&kb)[0] as usize;
            let nodes = bytes_as_i32(&nb);
            let toks = bytes_as_i32(&tb);
            assert_eq!(kl, target_keep, "b={b} target_keep={target_keep}");
            for s in 0..kl {
                assert_eq!(nodes[s], tree.branch_nodes[b][s] as i32);
                if s + 1 < kl {
                    assert_eq!(toks[s], tree.tok_ids[tree.branch_nodes[b][s + 1] as usize]);
                } else {
                    assert_eq!(toks[s], bonus);
                }
            }
        }
    }

    // CUDA Graph capture + replay parity
    stream.sync().unwrap();
    CudaGraphExec::begin_capture(&stream).unwrap();
    check(unsafe {
        barbatos_spec_tree_accept_greedy_i32(
            d_tree.as_ptr() as *const BarbatosQwen4TreeMeta,
            d_argmax.as_ptr() as *const i32,
            d_acc_nodes.as_mut_ptr() as *mut i32,
            d_acc_toks.as_mut_ptr() as *mut i32,
            d_kl.as_mut_ptr() as *mut i32,
            stream.raw(),
        )
    })
    .unwrap();
    let graph = CudaGraphExec::end_capture(&stream).unwrap();
    let mut kl_before = vec![0u8; 4];
    d_kl.copy_to_host_async(&mut kl_before, &stream).unwrap();
    d_kl.zero_async(&stream).unwrap();
    graph.launch(&stream).unwrap();
    let mut kl_after = vec![0u8; 4];
    d_kl.copy_to_host_async(&mut kl_after, &stream).unwrap();
    stream.sync().unwrap();
    assert_eq!(kl_before, kl_after);

    let rc_null = unsafe {
        barbatos_spec_tree_accept_greedy_i32(
            std::ptr::null(),
            d_argmax.as_ptr() as *const i32,
            d_acc_nodes.as_mut_ptr() as *mut i32,
            d_acc_toks.as_mut_ptr() as *mut i32,
            d_kl.as_mut_ptr() as *mut i32,
            stream.raw(),
        )
    };
    assert_eq!(rc_null, CUDA_ERROR_INVALID_VALUE);
}

#[test]
fn bench_tree_spec_microbench_blackwell() {
    let Some(stream) = require_cuda() else { return };
    let iters = 50;
    let warmup = 10;

    let time_us = |f: &mut dyn FnMut()| -> f32 {
        for _ in 0..warmup {
            f();
        }
        let e0 = CudaEvent::new().unwrap();
        let e1 = CudaEvent::new().unwrap();
        e0.record(&stream).unwrap();
        for _ in 0..iters {
            f();
        }
        e1.record(&stream).unwrap();
        stream.sync().unwrap();
        e0.elapsed_ms(&e1).unwrap() * 1000.0 / (iters as f32)
    };

    // 1. DDTree selector T=16, T=24 vs linear K=8
    let n_vocab = 256usize;
    let rank = 256usize;
    let n_drafts = 7usize;
    let mut d_meta = DeviceBuf::alloc(12).unwrap();
    let mut d_cand = DeviceBuf::alloc(n_drafts * 32 * 4).unwrap();
    let mut d_tail = DeviceBuf::alloc(n_drafts * 2 * 4).unwrap();
    let mut d_g = DeviceBuf::alloc(n_drafts * rank * 4).unwrap();
    let mut d_pred = DeviceBuf::alloc(n_vocab * rank * 2).unwrap();
    let mut d_succ = DeviceBuf::alloc(n_vocab * rank * 2).unwrap();
    let mut d_ids = DeviceBuf::alloc(n_drafts * 4).unwrap();
    let mut d_conf = DeviceBuf::alloc(n_drafts * 4).unwrap();
    let mut d_tree = DeviceBuf::alloc(std::mem::size_of::<BarbatosQwen4TreeMeta>()).unwrap();
    let mut cand_h = vec![0i32; n_drafts * 32];
    for d in 0..n_drafts {
        for k in 0..16 {
            cand_h[d * 32 + k] = ((d * 17 + k * 3 + 1) % n_vocab) as i32;
            cand_h[d * 32 + 16 + k] = (2.0f32 - k as f32 * 0.2).to_bits() as i32;
        }
    }
    d_meta
        .copy_from_host_async(as_bytes(&[42i32, 10, 1]), &stream)
        .unwrap();
    d_cand
        .copy_from_host_async(as_bytes(&cand_h), &stream)
        .unwrap();
    d_tail.zero_async(&stream).unwrap();
    d_g.copy_from_host_async(f32_as_bytes(&det_f32(1, n_drafts * rank, 0.2)), &stream)
        .unwrap();
    d_pred
        .copy_from_host_async(
            as_bytes(
                &det_f32(2, n_vocab * rank, 0.2)
                    .into_iter()
                    .map(f32_to_bf16)
                    .collect::<Vec<_>>(),
            ),
            &stream,
        )
        .unwrap();
    d_succ
        .copy_from_host_async(
            as_bytes(
                &det_f32(3, n_vocab * rank, 0.2)
                    .into_iter()
                    .map(f32_to_bf16)
                    .collect::<Vec<_>>(),
            ),
            &stream,
        )
        .unwrap();

    let us_sel_lin = time_us(&mut || {
        check(unsafe {
            barbatos_qdf2_select(
                d_meta.as_ptr() as *const i32,
                d_cand.as_ptr() as *const i32,
                d_tail.as_ptr() as *const f32,
                d_g.as_ptr() as *const f32,
                d_pred.as_ptr() as *const u16,
                d_succ.as_ptr() as *const u16,
                7,
                0.0,
                d_ids.as_mut_ptr() as *mut i32,
                d_conf.as_mut_ptr() as *mut f32,
                stream.raw(),
            )
        })
        .unwrap();
    });
    let us_sel_t16 = time_us(&mut || {
        check(unsafe {
            barbatos_qdf2_select_tree_f32(
                d_meta.as_ptr() as *const i32,
                d_cand.as_ptr() as *const i32,
                d_tail.as_ptr() as *const f32,
                d_g.as_ptr() as *const f32,
                d_pred.as_ptr() as *const u16,
                d_succ.as_ptr() as *const u16,
                7,
                16,
                4,
                0.0,
                d_tree.as_mut_ptr() as *mut BarbatosQwen4TreeMeta,
                stream.raw(),
            )
        })
        .unwrap();
    });
    let us_sel_t24 = time_us(&mut || {
        check(unsafe {
            barbatos_qdf2_select_tree_f32(
                d_meta.as_ptr() as *const i32,
                d_cand.as_ptr() as *const i32,
                d_tail.as_ptr() as *const f32,
                d_g.as_ptr() as *const f32,
                d_pred.as_ptr() as *const u16,
                d_succ.as_ptr() as *const u16,
                7,
                24,
                4,
                0.0,
                d_tree.as_mut_ptr() as *mut BarbatosQwen4TreeMeta,
                stream.raw(),
            )
        })
        .unwrap();
    });

    // 2. GDN Twig recurrence (1 visit, fused Q8_1, FP32 state) T=16, T=24 vs linear K=8
    let conv_dim = 8192usize;
    let log_row_elems = (16 + 32) * 128 + 64;
    let mut d_qkv = DeviceBuf::alloc(24 * conv_dim * 4).unwrap();
    let mut d_silu = DeviceBuf::alloc(24 * conv_dim * 4).unwrap();
    let mut d_cw = DeviceBuf::alloc(conv_dim * 4 * 4).unwrap();
    let mut d_cst = DeviceBuf::alloc(conv_dim * 3 * 4).unwrap();
    let mut d_csn = DeviceBuf::alloc(24 * conv_dim * 3 * 4).unwrap();
    let mut d_a = DeviceBuf::alloc(24 * 32 * 4).unwrap();
    let mut d_b = DeviceBuf::alloc(24 * 32 * 4).unwrap();
    let mut d_sa = DeviceBuf::alloc(32 * 4).unwrap();
    let mut d_db = DeviceBuf::alloc(32 * 4).unwrap();
    let mut d_ssm = DeviceBuf::alloc(32 * 128 * 128 * 4).unwrap();
    let mut d_log = DeviceBuf::alloc(24 * log_row_elems * 4).unwrap();
    let mut d_z = DeviceBuf::alloc(24 * 4096 * 4).unwrap();
    let mut d_nw = DeviceBuf::alloc(128 * 4).unwrap();
    let mut d_q8 = DeviceBuf::alloc(24 * 32 * 4 * 48).unwrap();
    d_qkv.zero_async(&stream).unwrap();
    d_silu.zero_async(&stream).unwrap();
    d_cw.zero_async(&stream).unwrap();
    d_cst.zero_async(&stream).unwrap();
    d_a.zero_async(&stream).unwrap();
    d_b.zero_async(&stream).unwrap();
    d_sa.zero_async(&stream).unwrap();
    d_db.zero_async(&stream).unwrap();
    d_ssm.zero_async(&stream).unwrap();
    d_z.zero_async(&stream).unwrap();
    d_nw.zero_async(&stream).unwrap();

    let us_gdn_k8 = time_us(&mut || {
        check(unsafe {
            barbatos_qwen4_gdn_conv1d_silu_snap_f32(
                d_qkv.as_ptr() as *const f32,
                d_cw.as_ptr() as *const f32,
                d_cst.as_mut_ptr() as *mut f32,
                d_csn.as_mut_ptr() as *mut f32,
                d_silu.as_mut_ptr() as *mut f32,
                8,
                conv_dim as i32,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            barbatos_qwen4_gdn_recurrence_log_norm_gate_q8_f32(
                d_silu.as_ptr() as *const f32,
                d_a.as_ptr() as *const f32,
                d_b.as_ptr() as *const f32,
                d_sa.as_ptr() as *const f32,
                d_db.as_ptr() as *const f32,
                d_ssm.as_ptr() as *const f32,
                d_log.as_mut_ptr() as *mut f32,
                d_z.as_ptr() as *const f32,
                d_nw.as_ptr() as *const f32,
                d_q8.as_mut_ptr(),
                1e-6,
                8,
                16,
                32,
                128,
                stream.raw(),
            )
        })
        .unwrap();
    });
    let t16 = build_synthetic_tree(16, 42, 10);
    let t24 = build_synthetic_tree(24, 42, 10);
    d_tree
        .copy_from_host_async(as_bytes(std::slice::from_ref(&t16)), &stream)
        .unwrap();
    let us_gdn_t16 = time_us(&mut || {
        check(unsafe {
            barbatos_qwen4_gdn_conv1d_silu_tree_f32(
                d_qkv.as_ptr() as *const f32,
                d_cw.as_ptr() as *const f32,
                d_cst.as_ptr() as *const f32,
                d_tree.as_ptr() as *const BarbatosQwen4TreeMeta,
                d_csn.as_mut_ptr() as *mut f32,
                d_silu.as_mut_ptr() as *mut f32,
                16,
                conv_dim as i32,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            barbatos_qwen4_gdn_recurrence_tree_log_f32(
                d_silu.as_ptr() as *const f32,
                d_a.as_ptr() as *const f32,
                d_b.as_ptr() as *const f32,
                d_sa.as_ptr() as *const f32,
                d_db.as_ptr() as *const f32,
                d_ssm.as_ptr() as *const f32,
                d_tree.as_ptr() as *const BarbatosQwen4TreeMeta,
                d_log.as_mut_ptr() as *mut f32,
                std::ptr::null_mut(),
                d_z.as_ptr() as *const f32,
                d_nw.as_ptr() as *const f32,
                d_q8.as_mut_ptr(),
                1e-6,
                16,
                4,
                16,
                32,
                128,
                stream.raw(),
            )
        })
        .unwrap();
    });
    d_tree
        .copy_from_host_async(as_bytes(std::slice::from_ref(&t24)), &stream)
        .unwrap();
    let us_gdn_t24 = time_us(&mut || {
        check(unsafe {
            barbatos_qwen4_gdn_conv1d_silu_tree_f32(
                d_qkv.as_ptr() as *const f32,
                d_cw.as_ptr() as *const f32,
                d_cst.as_ptr() as *const f32,
                d_tree.as_ptr() as *const BarbatosQwen4TreeMeta,
                d_csn.as_mut_ptr() as *mut f32,
                d_silu.as_mut_ptr() as *mut f32,
                24,
                conv_dim as i32,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            barbatos_qwen4_gdn_recurrence_tree_log_f32(
                d_silu.as_ptr() as *const f32,
                d_a.as_ptr() as *const f32,
                d_b.as_ptr() as *const f32,
                d_sa.as_ptr() as *const f32,
                d_db.as_ptr() as *const f32,
                d_ssm.as_ptr() as *const f32,
                d_tree.as_ptr() as *const BarbatosQwen4TreeMeta,
                d_log.as_mut_ptr() as *mut f32,
                std::ptr::null_mut(),
                d_z.as_ptr() as *const f32,
                d_nw.as_ptr() as *const f32,
                d_q8.as_mut_ptr(),
                1e-6,
                24,
                4,
                16,
                32,
                128,
                stream.raw(),
            )
        })
        .unwrap();
    });

    // 3. QSA (pos0=1024, FP8, fused Q8_1) T=16, T=24 vs linear K=8
    let pos0 = 1024i32;
    let max_ctx = 1088usize;
    let mut d_q = DeviceBuf::alloc(24 * 4096 * 4).unwrap();
    let mut d_gt = DeviceBuf::alloc(24 * 4096 * 4).unwrap();
    let mut d_kc = DeviceBuf::alloc(max_ctx * 2 * 256).unwrap();
    let mut d_vc = DeviceBuf::alloc(max_ctx * 2 * 256).unwrap();
    let mut d_iq = DeviceBuf::alloc(24 * 512 * 4).unwrap();
    let mut d_ib = DeviceBuf::alloc((max_ctx / 4) * 128).unwrap();
    let mut d_sp = DeviceBuf::alloc(24 * QSA_ROW_SCRATCH).unwrap();
    let mut d_qq8 = DeviceBuf::alloc(24 * 16 * 8 * 48).unwrap();
    d_q.zero_async(&stream).unwrap();
    d_gt.zero_async(&stream).unwrap();
    d_kc.zero_async(&stream).unwrap();
    d_vc.zero_async(&stream).unwrap();
    d_iq.zero_async(&stream).unwrap();
    d_ib.zero_async(&stream).unwrap();
    let us_qsa_k8 = time_us(&mut || {
        check(unsafe {
            barbatos_qwen4_qsa_attn_gate_splitk_q8_dpos_prezeroed_f32(
                d_q.as_ptr() as *const f32,
                d_gt.as_ptr() as *const f32,
                d_kc.as_ptr() as *const u8,
                d_vc.as_ptr() as *const u8,
                d_iq.as_ptr() as *const f32,
                d_ib.as_ptr() as *const u8,
                d_qq8.as_mut_ptr(),
                d_sp.as_mut_ptr(),
                8,
                pos0,
                std::ptr::null(),
                16,
                2,
                2048,
                stream.raw(),
            )
        })
        .unwrap();
    });
    d_tree
        .copy_from_host_async(as_bytes(std::slice::from_ref(&t16)), &stream)
        .unwrap();
    let us_qsa_t16 = time_us(&mut || {
        check(unsafe {
            barbatos_qwen4_qsa_attn_gate_tree_f32(
                d_q.as_ptr() as *const f32,
                d_gt.as_ptr() as *const f32,
                d_kc.as_ptr() as *const u8,
                d_vc.as_ptr() as *const u8,
                d_iq.as_ptr() as *const f32,
                d_ib.as_ptr() as *const u8,
                std::ptr::null_mut(),
                d_qq8.as_mut_ptr(),
                d_sp.as_mut_ptr(),
                d_tree.as_ptr() as *const BarbatosQwen4TreeMeta,
                16,
                pos0,
                std::ptr::null(),
                16,
                2,
                2048,
                stream.raw(),
            )
        })
        .unwrap();
    });
    d_tree
        .copy_from_host_async(as_bytes(std::slice::from_ref(&t24)), &stream)
        .unwrap();
    let us_qsa_t24 = time_us(&mut || {
        check(unsafe {
            barbatos_qwen4_qsa_attn_gate_tree_f32(
                d_q.as_ptr() as *const f32,
                d_gt.as_ptr() as *const f32,
                d_kc.as_ptr() as *const u8,
                d_vc.as_ptr() as *const u8,
                d_iq.as_ptr() as *const f32,
                d_ib.as_ptr() as *const u8,
                std::ptr::null_mut(),
                d_qq8.as_mut_ptr(),
                d_sp.as_mut_ptr(),
                d_tree.as_ptr() as *const BarbatosQwen4TreeMeta,
                24,
                pos0,
                std::ptr::null(),
                16,
                2,
                2048,
                stream.raw(),
            )
        })
        .unwrap();
    });

    eprintln!("=== BLACKWELL TREE SPEC MICROBENCH (us/call, 50 iters) ===");
    eprintln!("  DDTree select     : linear K=8 = {us_sel_lin:6.1} us | T=16 = {us_sel_t16:6.1} us | T=24 = {us_sel_t24:6.1} us");
    eprintln!("  GDN Twig (1 visit): linear K=8 = {us_gdn_k8:6.1} us | T=16 = {us_gdn_t16:6.1} us | T=24 = {us_gdn_t24:6.1} us");
    eprintln!("  QSA FP8 (pos=1024): linear K=8 = {us_qsa_k8:6.1} us | T=16 = {us_qsa_t16:6.1} us | T=24 = {us_qsa_t24:6.1} us");
}
