//! Radix prefix tree mapping 16-token block hashes (+ overlay_id) to refcounted `PageId`s.
//!
//! Enables O(1)-per-block prefix sharing across multi-turn conversations and `fork_think`
//! branches, with deterministic leaf-first LRU eviction of unreferenced cached pages.

use std::collections::{BTreeSet, HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::PageId;

/// Opaque identifier of a node inside [`RadixPrefixTree`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct RadixNodeId(pub u64);

/// Composite key identifying a unique full-block prefix state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RadixBlockKey {
    pub overlay_id: u64,
    pub block_hash: u128,
}

/// Computes a deterministic 128-bit chained hash for a full token block.
///
/// Chaining `parent_hash` guarantees that identical token blocks at different prefix
/// positions produce distinct hashes, while incorporating `overlay_id` isolates KV entries
/// across different LoRA/RSI adapter overlays.
pub fn compute_block_hash(parent_hash: u128, overlay_id: u64, tokens: &[u32]) -> u128 {
    // Lane A: FNV-1a 64-bit with domain separation.
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325 ^ (parent_hash as u64);
    // Lane B: SplitMix64-inspired mixing seeded with upper half of parent_hash.
    let mut h2: u64 = 0x9e37_79b9_7f4a_7c15u64.wrapping_add((parent_hash >> 64) as u64);

    let mix_u64 = |a: &mut u64, b: &mut u64, v: u64| {
        *a ^= v;
        *a = a.wrapping_mul(0x0000_0100_0000_01b3);

        let mut z = v.wrapping_add(*b).wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        *b = z ^ (z >> 31);
    };

    mix_u64(&mut h1, &mut h2, overlay_id);
    mix_u64(&mut h1, &mut h2, tokens.len() as u64);
    for &tok in tokens {
        mix_u64(&mut h1, &mut h2, tok as u64);
    }

    // Final cross-lane avalanche so every input bit diffuses across all 128 bits.
    let f1 = splitmix64(h1 ^ h2.rotate_left(29));
    let f2 = splitmix64(h2 ^ h1.rotate_right(17) ^ 0x517c_c1b7_2722_0a95);
    ((f2 as u128) << 64) | (f1 as u128)
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[derive(Debug, Clone)]
struct RadixNode {
    id: RadixNodeId,
    parent: Option<RadixNodeId>,
    children: HashSet<RadixNodeId>,
    key: RadixBlockKey,
    page_id: PageId,
    active_refs: u32,
    last_access: u64,
}

/// Result of attempting to insert a completed block into [`RadixPrefixTree`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RadixInsertOutcome {
    /// A fresh radix node was created and bound to `page_id`.
    Inserted(RadixNodeId),
    /// A node for `(overlay_id, block_hash)` already exists in the tree.
    AlreadyPresent {
        node_id: RadixNodeId,
        existing_page_id: PageId,
    },
}

/// Prefix tree indexing complete 16-token KV pages for O(1) prefix sharing and LRU eviction.
///
/// Invariants maintained at all times:
/// 1. Every node has a valid parent (or `None` for depth-0 root blocks).
/// 2. `evictable_leaves` contains **exact** set of nodes with `active_refs == 0 && children.is_empty()`.
/// 3. Eviction is strictly leaf-first in ascending `(last_access, node_id)` order, so the
///    remaining prefix tree never contains orphan nodes.
#[derive(Debug, Default)]
pub struct RadixPrefixTree {
    next_node_id: u64,
    nodes: HashMap<RadixNodeId, RadixNode>,
    by_key: HashMap<RadixBlockKey, RadixNodeId>,
    by_page: HashMap<PageId, RadixNodeId>,
    /// Ordered set of unreferenced leaf nodes eligible for immediate LRU eviction.
    evictable_leaves: BTreeSet<(u64, RadixNodeId)>,
    unreferenced_count: usize,
}

impl RadixPrefixTree {
    pub fn new() -> Self {
        Self::default()
    }

    /// Total number of cached nodes currently stored in the tree.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Number of nodes with `active_refs == 0` (cached solely by the radix tree).
    pub fn unreferenced_len(&self) -> usize {
        self.unreferenced_count
    }

    /// Number of unreferenced leaf nodes immediately eligible for LRU eviction.
    pub fn evictable_leaf_len(&self) -> usize {
        self.evictable_leaves.len()
    }

    pub fn lookup_key(&self, overlay_id: u64, block_hash: u128) -> Option<(RadixNodeId, PageId)> {
        let key = RadixBlockKey {
            overlay_id,
            block_hash,
        };
        let node_id = *self.by_key.get(&key)?;
        let node = self.nodes.get(&node_id)?;
        Some((node_id, node.page_id))
    }

    pub fn node_page(&self, node_id: RadixNodeId) -> Option<PageId> {
        self.nodes.get(&node_id).map(|n| n.page_id)
    }

    pub fn node_active_refs(&self, node_id: RadixNodeId) -> Option<u32> {
        self.nodes.get(&node_id).map(|n| n.active_refs)
    }

    pub fn page_node(&self, page_id: PageId) -> Option<RadixNodeId> {
        self.by_page.get(&page_id).copied()
    }

    /// Inserts a full block into the prefix tree with `initial_active_refs` active references.
    ///
    /// If `(overlay_id, block_hash)` already exists, returns [`RadixInsertOutcome::AlreadyPresent`]
    /// without mutating the existing binding.
    pub fn insert_block(
        &mut self,
        parent: Option<RadixNodeId>,
        overlay_id: u64,
        block_hash: u128,
        page_id: PageId,
        initial_active_refs: u32,
        tick: u64,
    ) -> RadixInsertOutcome {
        let key = RadixBlockKey {
            overlay_id,
            block_hash,
        };
        if let Some(&existing_node_id) = self.by_key.get(&key) {
            let existing_page_id = self.nodes[&existing_node_id].page_id;
            return RadixInsertOutcome::AlreadyPresent {
                node_id: existing_node_id,
                existing_page_id,
            };
        }
        if let Some(&existing_node_id) = self.by_page.get(&page_id) {
            return RadixInsertOutcome::AlreadyPresent {
                node_id: existing_node_id,
                existing_page_id: page_id,
            };
        }

        // Validate parent if specified; if parent was previously evicted, attach at root cleanly.
        let valid_parent = parent.filter(|p| self.nodes.contains_key(p));

        self.next_node_id += 1;
        let id = RadixNodeId(self.next_node_id);

        if let Some(pid) = valid_parent {
            let parent_node = self.nodes.get_mut(&pid).expect("validated parent");
            if parent_node.active_refs == 0 && parent_node.children.is_empty() {
                // Parent is no longer a leaf; remove it from evictable_leaves.
                self.evictable_leaves
                    .remove(&(parent_node.last_access, pid));
            }
            parent_node.children.insert(id);
        }

        let node = RadixNode {
            id,
            parent: valid_parent,
            children: HashSet::new(),
            key,
            page_id,
            active_refs: initial_active_refs,
            last_access: tick,
        };

        if initial_active_refs == 0 {
            self.unreferenced_count += 1;
            self.evictable_leaves.insert((tick, id));
        }

        self.nodes.insert(id, node);
        self.by_key.insert(key, id);
        self.by_page.insert(page_id, id);

        RadixInsertOutcome::Inserted(id)
    }

    /// Matches the longest contiguous prefix of chained `block_hashes` for `overlay_id`.
    ///
    /// Touches `last_access = tick` on every matched node (does NOT modify `active_refs`;
    /// the caller pins each returned node as it attaches the pages to a slot).
    pub fn match_prefix(
        &mut self,
        overlay_id: u64,
        block_hashes: &[u128],
        tick: u64,
    ) -> Vec<(RadixNodeId, PageId)> {
        let mut matched = Vec::new();
        for &block_hash in block_hashes {
            let key = RadixBlockKey {
                overlay_id,
                block_hash,
            };
            let Some(&node_id) = self.by_key.get(&key) else {
                break;
            };
            let page_id = {
                let node = self.nodes.get_mut(&node_id).expect("node in by_key");
                if node.active_refs == 0 && node.children.is_empty() {
                    self.evictable_leaves.remove(&(node.last_access, node_id));
                    node.last_access = tick;
                    self.evictable_leaves.insert((tick, node_id));
                } else {
                    node.last_access = tick;
                }
                node.page_id
            };
            matched.push((node_id, page_id));
        }
        matched
    }

    /// Increments the active reference count on `node_id` and updates `last_access`.
    pub fn pin_node(&mut self, node_id: RadixNodeId, tick: u64) -> bool {
        let Some(node) = self.nodes.get_mut(&node_id) else {
            return false;
        };
        if node.active_refs == 0 {
            self.unreferenced_count -= 1;
            if node.children.is_empty() {
                self.evictable_leaves.remove(&(node.last_access, node_id));
            }
        }
        node.active_refs += 1;
        node.last_access = tick;
        true
    }

    /// Decrements the active reference count on `node_id`.
    ///
    /// When `active_refs` reaches 0 and the node is a leaf, it becomes eligible for LRU eviction.
    pub fn unpin_node(&mut self, node_id: RadixNodeId, tick: u64) -> bool {
        let Some(node) = self.nodes.get_mut(&node_id) else {
            return false;
        };
        debug_assert!(
            node.active_refs > 0,
            "unpin_node called on node {:?} with active_refs == 0",
            node_id
        );
        if node.active_refs == 0 {
            return false;
        }
        node.active_refs -= 1;
        node.last_access = tick;
        if node.active_refs == 0 {
            self.unreferenced_count += 1;
            if node.children.is_empty() {
                self.evictable_leaves.insert((tick, node_id));
            }
        }
        true
    }

    /// Evicts up to `max_count` unreferenced cached pages in strict leaf-first LRU order.
    ///
    /// Removing a leaf may expose its unreferenced parent as a new evictable leaf, which
    /// naturally cascades up the tree within the same call.
    pub fn evict_lru(&mut self, max_count: usize) -> Vec<(RadixNodeId, PageId)> {
        let mut evicted = Vec::with_capacity(max_count.min(self.unreferenced_count));
        while evicted.len() < max_count {
            let Some(&(ts, node_id)) = self.evictable_leaves.first() else {
                break;
            };
            self.evictable_leaves.remove(&(ts, node_id));
            let Some(node) = self.nodes.remove(&node_id) else {
                continue;
            };
            debug_assert_eq!(node.active_refs, 0);
            debug_assert!(node.children.is_empty());

            self.unreferenced_count -= 1;
            self.by_key.remove(&node.key);
            self.by_page.remove(&node.page_id);

            if let Some(pid) = node.parent {
                if let Some(parent_node) = self.nodes.get_mut(&pid) {
                    parent_node.children.remove(&node_id);
                    if parent_node.active_refs == 0 && parent_node.children.is_empty() {
                        self.evictable_leaves.insert((parent_node.last_access, pid));
                    }
                }
            }

            evicted.push((node.id, node.page_id));
        }
        evicted
    }

    /// Evicts up to `max_count` unreferenced leaf pages that satisfy `predicate`.
    ///
    /// Useful when GPU VRAM pressure requires evicting an unreferenced radix page
    /// currently resident on `PageTier::GpuVram` specifically.
    pub fn evict_lru_matching<F>(
        &mut self,
        max_count: usize,
        mut predicate: F,
    ) -> Vec<(RadixNodeId, PageId)>
    where
        F: FnMut(PageId) -> bool,
    {
        let mut evicted = Vec::new();
        while evicted.len() < max_count {
            let candidate = self
                .evictable_leaves
                .iter()
                .copied()
                .find(|&(_, nid)| self.nodes.get(&nid).is_some_and(|n| predicate(n.page_id)));

            let Some((ts, node_id)) = candidate else {
                break;
            };

            self.evictable_leaves.remove(&(ts, node_id));
            let Some(node) = self.nodes.remove(&node_id) else {
                continue;
            };
            debug_assert_eq!(node.active_refs, 0);
            debug_assert!(node.children.is_empty());

            self.unreferenced_count -= 1;
            self.by_key.remove(&node.key);
            self.by_page.remove(&node.page_id);

            if let Some(pid) = node.parent {
                if let Some(parent_node) = self.nodes.get_mut(&pid) {
                    parent_node.children.remove(&node_id);
                    if parent_node.active_refs == 0 && parent_node.children.is_empty() {
                        self.evictable_leaves.insert((parent_node.last_access, pid));
                    }
                }
            }

            evicted.push((node.id, node.page_id));
        }
        evicted
    }

    /// Evicts every unreferenced cached page currently in the radix tree.
    pub fn clear_unreferenced(&mut self) -> Vec<(RadixNodeId, PageId)> {
        let count = self.unreferenced_count;
        self.evict_lru(count)
    }

    /// Debug/test invariant verification.
    pub fn verify_invariants(&self) -> Result<(), String> {
        if self.nodes.len() != self.by_key.len() || self.nodes.len() != self.by_page.len() {
            return Err(format!(
                "index length mismatch: nodes={}, by_key={}, by_page={}",
                self.nodes.len(),
                self.by_key.len(),
                self.by_page.len()
            ));
        }

        let mut counted_unreferenced = 0usize;
        let mut expected_evictable = BTreeSet::new();

        for (&nid, node) in &self.nodes {
            if node.id != nid {
                return Err(format!("node id mismatch: key {:?} vs {:?}", nid, node.id));
            }
            if self.by_key.get(&node.key) != Some(&nid) {
                return Err(format!("by_key missing or mismatched for {:?}", nid));
            }
            if self.by_page.get(&node.page_id) != Some(&nid) {
                return Err(format!("by_page missing or mismatched for {:?}", nid));
            }
            if let Some(pid) = node.parent {
                let Some(parent) = self.nodes.get(&pid) else {
                    return Err(format!("orphan node {:?} missing parent {:?}", nid, pid));
                };
                if !parent.children.contains(&nid) {
                    return Err(format!("parent {:?} missing child link {:?}", pid, nid));
                }
            }
            for &cid in &node.children {
                let Some(child) = self.nodes.get(&cid) else {
                    return Err(format!("node {:?} references missing child {:?}", nid, cid));
                };
                if child.parent != Some(nid) {
                    return Err(format!("child {:?} parent mismatch for {:?}", cid, nid));
                }
            }
            if node.active_refs == 0 {
                counted_unreferenced += 1;
                if node.children.is_empty() {
                    expected_evictable.insert((node.last_access, nid));
                }
            }
        }

        if counted_unreferenced != self.unreferenced_count {
            return Err(format!(
                "unreferenced_count mismatch: tracked={}, actual={}",
                self.unreferenced_count, counted_unreferenced
            ));
        }
        if expected_evictable != self.evictable_leaves {
            return Err(format!(
                "evictable_leaves mismatch: tracked={:?}, expected={:?}",
                self.evictable_leaves, expected_evictable
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_hash_chains_prefix_and_overlay() {
        let toks_a: Vec<u32> = (0..16).collect();
        let toks_b: Vec<u32> = (16..32).collect();

        let h0_o0 = compute_block_hash(0, 0, &toks_a);
        let h0_o1 = compute_block_hash(0, 1, &toks_a);
        assert_ne!(h0_o0, h0_o1, "different overlays must hash differently");

        let h1_a = compute_block_hash(h0_o0, 0, &toks_b);
        let h1_standalone = compute_block_hash(0, 0, &toks_b);
        assert_ne!(h1_a, h1_standalone, "chained parent must affect block hash");
    }

    #[test]
    fn prefix_match_and_cascading_lru_eviction() {
        let mut tree = RadixPrefixTree::new();

        let b0 = compute_block_hash(0, 7, &[1; 16]);
        let b1 = compute_block_hash(b0, 7, &[2; 16]);
        let b2 = compute_block_hash(b1, 7, &[3; 16]);
        let b2_alt = compute_block_hash(b1, 7, &[4; 16]);

        let RadixInsertOutcome::Inserted(n0) = tree.insert_block(None, 7, b0, PageId(10), 1, 1)
        else {
            panic!("expected insert n0");
        };
        let RadixInsertOutcome::Inserted(n1) = tree.insert_block(Some(n0), 7, b1, PageId(11), 1, 2)
        else {
            panic!("expected insert n1");
        };
        let RadixInsertOutcome::Inserted(n2) = tree.insert_block(Some(n1), 7, b2, PageId(12), 1, 3)
        else {
            panic!("expected insert n2");
        };
        let RadixInsertOutcome::Inserted(n2_alt) =
            tree.insert_block(Some(n1), 7, b2_alt, PageId(13), 1, 4)
        else {
            panic!("expected insert n2_alt");
        };

        tree.verify_invariants().unwrap();

        // Prefix match hits shared stem + branch.
        let hit = tree.match_prefix(7, &[b0, b1, b2_alt, 999], 5);
        assert_eq!(
            hit,
            vec![(n0, PageId(10)), (n1, PageId(11)), (n2_alt, PageId(13))]
        );

        // Wrong overlay yields zero hits.
        assert!(tree.match_prefix(99, &[b0, b1], 6).is_empty());

        // Unpin all nodes with staggered timestamps: n2 (t=10) older than n2_alt (t=20).
        assert!(tree.unpin_node(n2, 10));
        assert!(tree.unpin_node(n2_alt, 20));
        assert!(tree.unpin_node(n1, 15));
        assert!(tree.unpin_node(n0, 12));
        tree.verify_invariants().unwrap();

        // Only leaves n2 and n2_alt are immediately evictable.
        assert_eq!(tree.evictable_leaf_len(), 2);
        assert_eq!(tree.unreferenced_len(), 4);

        // Evicting 1 removes n2 first (oldest leaf).
        let ev1 = tree.evict_lru(1);
        assert_eq!(ev1, vec![(n2, PageId(12))]);
        tree.verify_invariants().unwrap();

        // Evicting 3 more cascades: n2_alt -> n1 -> n0.
        let ev_rest = tree.evict_lru(3);
        assert_eq!(
            ev_rest,
            vec![(n2_alt, PageId(13)), (n1, PageId(11)), (n0, PageId(10))]
        );
        assert!(tree.is_empty());
        tree.verify_invariants().unwrap();
    }

    #[test]
    fn duplicate_page_id_rejected_preserving_invariants() {
        let mut tree = RadixPrefixTree::new();
        let b0 = compute_block_hash(0, 1, &[1; 16]);
        let b1 = compute_block_hash(0, 1, &[2; 16]);

        let RadixInsertOutcome::Inserted(n0) = tree.insert_block(None, 1, b0, PageId(42), 1, 1)
        else {
            panic!("expected insert n0");
        };
        let dup = tree.insert_block(None, 1, b1, PageId(42), 1, 2);
        assert_eq!(
            dup,
            RadixInsertOutcome::AlreadyPresent {
                node_id: n0,
                existing_page_id: PageId(42),
            }
        );
        assert_eq!(tree.len(), 1);
        tree.verify_invariants().unwrap();
    }
}
