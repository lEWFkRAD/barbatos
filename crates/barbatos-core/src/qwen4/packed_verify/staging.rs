//! Safe CPU-only staging helpers for `BarbatosPackedLaneDesc` and the packed
//! row-start/len table. Lives alongside `packed_verify` in barbatos-core.
//!
//! No CUDA calls, no unsafe code: this module only translates a validated
//! [`PackedLayout`] into the flat descriptor arrays consumed by the 9 packed
//! entry points.

use super::layout::{LanePlan, PackedLayout};

#[cfg(target_os = "linux")]
pub use barbatos_cuda_sys::ffi::BarbatosPackedLaneDesc;

/// ABI-mirror of the frozen C `BarbatosPackedLaneDesc` (16 bytes, align 16) on non-Linux hosts.
#[cfg(not(target_os = "linux"))]
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BarbatosPackedLaneDesc {
    /// anchor row index in [0, total_rows)
    pub row_start: i32,
    /// 1 + depth_b in [1, 4] (1 => anchor-only)
    pub row_len: i32,
    /// GDN conv snapshot offset in [0, total_snaps]; unused when row_len == 1
    pub snap_base: i32,
    pub _pad: i32,
}

/// Maximum `1 + depth` representable in `row_len` (matches `MAX_DRAFTS = 3`).
pub const MAX_ROW_LEN: i32 = 4;

/// Fail-closed validation of per-lane descriptors against total row/snapshot
/// budgets. Checks that lanes cover contiguous blocks exactly, depths are in
/// `0..=MAX_DRAFTS`, snapshot bases stay inside `total_snaps`, and i32 bounds.
pub fn try_packed_lane_descs(
    lanes: &[LanePlan],
    total_rows: usize,
    total_snaps: usize,
) -> Result<Vec<BarbatosPackedLaneDesc>, &'static str> {
    if lanes.is_empty() {
        return Err("no lanes");
    }
    if lanes.len() > super::layout::MAX_B {
        return Err("lane count exceeds MAX_B");
    }
    if total_rows > i32::MAX as usize || total_snaps > i32::MAX as usize {
        return Err("budget exceeds i32::MAX");
    }
    let mut out = Vec::with_capacity(lanes.len());
    let mut next_row = 0usize;
    let mut next_snap = 0usize;
    for (i, lp) in lanes.iter().enumerate() {
        if lp.lane != i {
            return Err("lane index out of order");
        }
        if lp.depth > super::layout::MAX_DRAFTS {
            return Err("depth exceeds MAX_DRAFTS");
        }
        let row_len = 1usize.checked_add(lp.depth).ok_or("row length overflow")?;
        if row_len > MAX_ROW_LEN as usize {
            return Err("row_len exceeds 4");
        }
        if lp.anchor_row != next_row {
            return Err("anchor rows are not contiguous");
        }
        let end = lp
            .anchor_row
            .checked_add(row_len)
            .ok_or("row block overflow")?;
        if end > total_rows {
            return Err("lane block exceeds total_rows");
        }
        if lp.snapshot_base != next_snap {
            return Err("snapshot bases are not contiguous");
        }
        let snap_end = lp
            .snapshot_base
            .checked_add(lp.depth)
            .ok_or("snapshot block overflow")?;
        if snap_end > total_snaps {
            return Err("lane snapshot block exceeds total_snaps");
        }
        out.push(BarbatosPackedLaneDesc {
            row_start: i32::try_from(lp.anchor_row).map_err(|_| "row_start overflow")?,
            row_len: row_len as i32,
            snap_base: i32::try_from(lp.snapshot_base).map_err(|_| "snap_base overflow")?,
            _pad: 0,
        });
        next_row = end;
        next_snap = snap_end;
    }
    if next_row != total_rows {
        return Err("lane blocks do not cover total_rows");
    }
    if next_snap != total_snaps {
        return Err("lane snapshots do not cover total_snaps");
    }
    Ok(out)
}

/// Flat `BarbatosPackedLaneDesc` array, one per lane in input order.
pub fn packed_lane_descs(layout: &PackedLayout) -> Vec<BarbatosPackedLaneDesc> {
    try_packed_lane_descs(layout.lanes(), layout.rows(), layout.snaps())
        .expect("validated PackedLayout must map to lane descriptors")
}

/// Per-row `[total_rows]` table for `qsa_prep_all_packed_*`: carries `row_len`
/// (`1..=4`) at each lane's anchor row and `0` on every draft row.
pub fn packed_row_start_len(layout: &PackedLayout) -> Vec<i32> {
    let mut out = vec![0i32; layout.rows()];
    for d in packed_lane_descs(layout) {
        out[d.row_start as usize] = d.row_len;
    }
    out
}

/// Graph cache key `(batch, total_rows, total_snaps)`.
/// Invariant under lane permutation: depends only on lane count and the sums
/// of `1 + depth` and `depth`, never on per-lane placement.
#[cfg(test)]
pub fn packed_graph_key(layout: &PackedLayout) -> (usize, usize, usize) {
    (layout.lanes().len(), layout.rows(), layout.snaps())
}

#[cfg(test)]
mod tests {
    use super::super::layout::{lane_of_row, pack_layout, row_of};
    use super::*;

    fn layout_of(depths: &[u8]) -> PackedLayout {
        let pos0s = vec![0u32; depths.len()];
        pack_layout(depths, &pos0s).expect("valid depths")
    }

    fn desc(row_start: i32, row_len: i32, snap_base: i32) -> BarbatosPackedLaneDesc {
        BarbatosPackedLaneDesc {
            row_start,
            row_len,
            snap_base,
            _pad: 0,
        }
    }

    #[test]
    fn descriptor_is_16_bytes_and_align_16() {
        assert_eq!(std::mem::size_of::<BarbatosPackedLaneDesc>(), 16);
        assert_eq!(std::mem::align_of::<BarbatosPackedLaneDesc>(), 16);
        assert_eq!(std::mem::offset_of!(BarbatosPackedLaneDesc, row_start), 0);
        assert_eq!(std::mem::offset_of!(BarbatosPackedLaneDesc, row_len), 4);
        assert_eq!(std::mem::offset_of!(BarbatosPackedLaneDesc, snap_base), 8);
        assert_eq!(std::mem::offset_of!(BarbatosPackedLaneDesc, _pad), 12);
    }

    #[test]
    fn alternating_sixteen_rows_plus_eight_snapshots() {
        // [0, 1] * 8 => 16 lanes, 24 rows, 8 snapshots.
        let depths: Vec<u8> = [0u8, 1].repeat(8);
        let layout = layout_of(&depths);
        assert_eq!(packed_graph_key(&layout), (16, 24, 8));
        let descs = packed_lane_descs(&layout);
        assert_eq!(descs.len(), 16);
        for (i, d) in descs.iter().enumerate() {
            let row_start = i + i / 2;
            let depth = i % 2;
            assert_eq!(*d, desc(row_start as i32, 1 + depth as i32, (i / 2) as i32));
        }
        let rsl = packed_row_start_len(&layout);
        assert_eq!(rsl.len(), 24);
        assert_eq!(rsl, [1, 2, 0].repeat(8));
        // End of last lane block equals total_rows.
        assert_eq!(descs[15].row_start + descs[15].row_len, 24);
    }

    #[test]
    fn front_loaded_depths_one_eight_lanes_zero_eight_lanes() {
        let mut depths = vec![1u8; 8];
        depths.extend(vec![0u8; 8]);
        let layout = layout_of(&depths);
        assert_eq!(packed_graph_key(&layout), (16, 24, 8));
        let descs = packed_lane_descs(&layout);
        for (i, &d) in descs.iter().enumerate().take(8) {
            assert_eq!(d, desc((2 * i) as i32, 2, i as i32));
        }
        for (i, &d) in descs.iter().enumerate().take(16).skip(8) {
            // Zero-draft lanes: row_len 1, snapshot base pinned at end of snaps.
            assert_eq!(d, desc((8 + i) as i32, 1, 8));
        }
        assert_eq!(
            packed_row_start_len(&layout),
            [2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 1, 1, 1, 1, 1, 1, 1, 1]
        );
    }

    #[test]
    fn mixed_depths_zero_one_two_three() {
        let layout = layout_of(&[0u8, 1, 2, 3]);
        assert_eq!(packed_graph_key(&layout), (4, 10, 6));
        let descs = packed_lane_descs(&layout);
        assert_eq!(
            descs,
            vec![desc(0, 1, 0), desc(1, 2, 0), desc(3, 3, 1), desc(6, 4, 3)]
        );
        assert_eq!(
            packed_row_start_len(&layout),
            [1, 2, 0, 3, 0, 0, 4, 0, 0, 0]
        );
    }

    #[test]
    fn all_zero_plain_sixteen_lanes() {
        let layout = layout_of(&[0u8; 16]);
        assert_eq!(packed_graph_key(&layout), (16, 16, 0));
        let descs = packed_lane_descs(&layout);
        assert_eq!(descs.len(), 16);
        for (i, d) in descs.iter().enumerate() {
            assert_eq!(*d, desc(i as i32, 1, 0));
        }
    }

    #[test]
    fn graph_key_invariant_across_permutations() {
        let base = layout_of(&[0u8, 1, 2, 3]);
        let key = packed_graph_key(&base);
        let permutations: [[u8; 4]; 5] = [
            [3, 2, 1, 0],
            [1, 3, 0, 2],
            [2, 0, 3, 1],
            [0, 2, 1, 3],
            [3, 0, 2, 1],
        ];
        for perm in permutations {
            let layout = layout_of(&perm);
            assert_eq!(packed_graph_key(&layout), key);
        }
        // [0,1]*8 shuffled to front-loaded still yields the same key.
        let alt = [0u8, 1].repeat(8);
        let mut front = vec![1u8; 8];
        front.extend(vec![0u8; 8]);
        assert_eq!(alt.len(), 16);
        assert_eq!(front.len(), 16);
        assert_eq!(packed_graph_key(&layout_of(&alt)), (16, 24, 8));
        assert_eq!(packed_graph_key(&layout_of(&front)), (16, 24, 8));
    }

    #[test]
    fn rejects_invalid_depths_and_rows() {
        // pack_layout fail-closed: depth > MAX_DRAFTS and row/snap budgets.
        assert!(pack_layout(&[4u8], &[0]).is_err());
        assert!(pack_layout(&[8u8], &[0]).is_err());
        assert!(pack_layout(&[1u8; 16], &[0u32; 16]).is_err()); // 32 rows
        assert!(pack_layout(&[4u8; 6], &[0u32; 6]).is_err()); // 24 snaps

        let lane = |lane: usize, depth: usize, anchor_row: usize, snap: usize| LanePlan {
            lane,
            pos0: 0,
            depth,
            anchor_row,
            snapshot_base: snap,
        };

        // Forged invalid lane plans fail closed in try_packed_lane_descs.
        assert_eq!(try_packed_lane_descs(&[], 0, 0), Err("no lanes"));
        assert_eq!(
            try_packed_lane_descs(&[lane(0, 4, 0, 0)], 5, 4),
            Err("depth exceeds MAX_DRAFTS")
        );
        // Lane index out of order.
        assert_eq!(
            try_packed_lane_descs(&[lane(1, 0, 0, 0)], 1, 0),
            Err("lane index out of order")
        );
        // Rows must start at 0 and be contiguous.
        assert_eq!(
            try_packed_lane_descs(&[lane(0, 0, 1, 0)], 2, 0),
            Err("anchor rows are not contiguous")
        );
        // Lane block exceeds total_rows.
        assert_eq!(
            try_packed_lane_descs(&[lane(0, 1, 0, 0)], 1, 1),
            Err("lane block exceeds total_rows")
        );
        // Snapshot base must match cumulative snapshot offset.
        assert_eq!(
            try_packed_lane_descs(&[lane(0, 1, 0, 1)], 2, 1),
            Err("snapshot bases are not contiguous")
        );
        // Lane snapshot block exceeds total_snaps.
        assert_eq!(
            try_packed_lane_descs(&[lane(0, 1, 0, 0)], 2, 0),
            Err("lane snapshot block exceeds total_snaps")
        );
        // Budgets must be fully covered by lane blocks.
        assert_eq!(
            try_packed_lane_descs(&[lane(0, 1, 0, 0)], 3, 1),
            Err("lane blocks do not cover total_rows")
        );
        assert_eq!(
            try_packed_lane_descs(&[lane(0, 1, 0, 0)], 2, 2),
            Err("lane snapshots do not cover total_snaps")
        );
        // Valid forged shape succeeds, proving the checks are not blanket-deny.
        assert_eq!(
            try_packed_lane_descs(&[lane(0, 1, 0, 0)], 2, 1),
            Ok(vec![desc(0, 2, 0)])
        );
    }

    #[test]
    fn descriptors_preserve_row_of_and_lane_of_row() {
        let depths = [1u8, 0, 2];
        let pos0s = [3u32, 40, 77];
        let layout = pack_layout(&depths, &pos0s).unwrap();
        let descs = packed_lane_descs(&layout);
        let mut row = 0usize;
        for (lane, d) in descs.iter().enumerate() {
            assert_eq!(d.row_start as usize, row);
            assert_eq!(d.row_len as usize, 1 + depths[lane] as usize);
            for off in 0..d.row_len as usize {
                assert_eq!(row_of(&layout, lane, off).unwrap(), row + off);
                assert_eq!(lane_of_row(&layout, row + off).unwrap(), (lane, off));
            }
            row += d.row_len as usize;
        }
        assert_eq!(row, layout.rows());
        assert_eq!(packed_graph_key(&layout), (3, 6, 3));
    }
}
