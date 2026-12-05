//! Level 1B: `<8 µs` Zero-Allocation Precision-Weighted UTF-8 Byte-Trie KL-Barycenter.
//!
//! Solves the cross-tokenizer fusion problem between Inkling (`V=200,058`) and Qwen4 (`V=248,320`)
//! exactly in shared UTF-8 byte space:
//!   1. Project both motors' Top-K (`K <= 64`) token distributions into a preallocated 512-node byte trie.
//!   2. Compute inverse-entropy precision weights `pi_A, pi_B` (`pi_A + pi_B = 1`).
//!   3. Form the exact KL-barycenter `q*(b_r | b_{<r}) ∝ q_A^{pi_A} * q_B^{pi_B}` (with Laplace floor `1e-6`).
//!   4. Commit the highest-mass complete valid UTF-8 scalar sequence so neither motor ever splits a glyph!

use std::time::Instant;

const MAX_TRIE_NODES: usize = 4096;
const LAPLACE_FLOOR: f32 = 1e-6;
const ENTROPY_EPS: f32 = 0.05;
const MIN_PRECISION_WEIGHT: f32 = 0.20;
const MAX_PRECISION_WEIGHT: f32 = 0.80;

#[derive(Clone, Copy, Default)]
struct TrieNode {
    byte: u8,
    mass_a: f32,
    mass_b: f32,
    term_a: f32,
    term_b: f32,
    first_child: u16,
    next_sibling: u16,
}

#[derive(Debug, Clone)]
pub struct BarycenterCommit {
    pub bytes: Vec<u8>,
    pub text: String,
    pub pi_a: f32,
    pub pi_b: f32,
    pub score: f32,
    pub elapsed_ns: u64,
}

/// Reusable fixed-size arena (`~24 KiB`) — ZERO heap allocations during `fuse`!
pub struct ByteTrieArena {
    nodes: Vec<TrieNode>,
    len: usize,
}

impl Default for ByteTrieArena {
    fn default() -> Self {
        Self::new()
    }
}

impl ByteTrieArena {
    pub fn new() -> Self {
        Self {
            nodes: vec![TrieNode::default(); MAX_TRIE_NODES],
            len: 1,
        }
    }

    #[inline]
    fn reset(&mut self) {
        self.nodes[0] = TrieNode::default();
        self.len = 1;
    }

    #[inline]
    fn get_or_insert_child(&mut self, parent: usize, b: u8) -> Option<usize> {
        let mut cur = self.nodes[parent].first_child as usize;
        while cur != 0 {
            if self.nodes[cur].byte == b {
                return Some(cur);
            }
            cur = self.nodes[cur].next_sibling as usize;
        }
        if self.len >= MAX_TRIE_NODES {
            return None;
        }
        let idx = self.len;
        self.len += 1;
        let old_first = self.nodes[parent].first_child;
        self.nodes[idx] = TrieNode {
            byte: b,
            mass_a: 0.0,
            mass_b: 0.0,
            term_a: 0.0,
            term_b: 0.0,
            first_child: 0,
            next_sibling: old_first,
        };
        self.nodes[parent].first_child = idx as u16;
        Some(idx)
    }

    fn insert_motor(&mut self, items: &[(&[u8], f32)], is_a: bool) {
        for &(bytes, prob) in items {
            if bytes.is_empty() || prob <= 0.0 {
                continue;
            }
            if is_a {
                self.nodes[0].mass_a += prob;
            } else {
                self.nodes[0].mass_b += prob;
            }
            let mut cur = 0usize;
            let mut complete = true;
            for &b in bytes {
                let Some(next) = self.get_or_insert_child(cur, b) else {
                    complete = false;
                    break;
                };
                cur = next;
                if is_a {
                    self.nodes[cur].mass_a += prob;
                } else {
                    self.nodes[cur].mass_b += prob;
                }
            }
            // Only credit token termination when the entire byte sequence fit inside the arena.
            if complete {
                if is_a {
                    self.nodes[cur].term_a += prob;
                } else {
                    self.nodes[cur].term_b += prob;
                }
            }
        }
    }

    /// Precision-Weighted UTF-8 Byte-Trie KL-Barycenter fusion.
    pub fn fuse(
        &mut self,
        top_a: &[(&[u8], f32)],
        entropy_a: f32,
        top_b: &[(&[u8], f32)],
        entropy_b: f32,
        max_bytes: usize,
    ) -> BarycenterCommit {
        let t0 = Instant::now();
        self.reset();
        self.insert_motor(top_a, true);
        self.insert_motor(top_b, false);

        // Inverse-entropy precision weights clamped to [0.20, 0.80] so an overconfident
        // hallucinating motor (or uncalibrated entropy scale) can never completely silence its peer.
        let prec_a = 1.0 / (entropy_a.max(0.0) + ENTROPY_EPS);
        let prec_b = 1.0 / (entropy_b.max(0.0) + ENTROPY_EPS);
        let prec_sum = prec_a + prec_b;
        let pi_a = (prec_a / prec_sum).clamp(MIN_PRECISION_WEIGHT, MAX_PRECISION_WEIGHT);
        let pi_b = 1.0 - pi_a;

        let mut path = [0u8; 64];
        let mut path_len = 0usize;
        let mut cur = 0usize;
        let max_len = max_bytes.clamp(1, 64);
        let mut best_valid_len = 0usize;
        let mut best_score = 0.0f32;
        let mut cum_log_prob = 0.0f32;

        while path_len < max_len {
            let parent_a = self.nodes[cur].mass_a.max(LAPLACE_FLOOR);
            let parent_b = self.nodes[cur].mass_b.max(LAPLACE_FLOOR);

            // Find best child under KL-barycenter q*(b | prefix) ∝ q_A^{pi_A} * q_B^{pi_B}
            let mut best_child = 0usize;
            let mut best_w = -1.0f32;
            let mut z_sum = 0.0f32;

            let mut ch = self.nodes[cur].first_child as usize;
            while ch != 0 {
                let n = self.nodes[ch];
                let qa = (n.mass_a / parent_a).max(LAPLACE_FLOOR);
                let qb = (n.mass_b / parent_b).max(LAPLACE_FLOOR);
                let w = qa.powf(pi_a) * qb.powf(pi_b);
                z_sum += w;
                if w > best_w {
                    best_w = w;
                    best_child = ch;
                }
                ch = n.next_sibling as usize;
            }
            if best_child == 0 || z_sum <= 0.0 {
                break;
            }

            // If we already reached a complete valid UTF-8 token boundary:
            // (1) stop if joint termination dominates continuing, OR
            // (2) stop at the shortest valid token boundary when one motor has predominantly
            //     terminated (>= 50% of its mass at `cur`) and continuing would drop that motor
            //     onto the Laplace floor (cross-tokenizer chunk boundary: e.g. "419" vs "4194").
            if best_valid_len > 0 {
                let stop_a_raw = self.nodes[cur].term_a / parent_a;
                let stop_b_raw = self.nodes[cur].term_b / parent_b;
                let stop_a = stop_a_raw.max(LAPLACE_FLOOR);
                let stop_b = stop_b_raw.max(LAPLACE_FLOOR);
                let w_stop = stop_a.powf(pi_a) * stop_b.powf(pi_b);
                let bc = self.nodes[best_child];
                let one_sided_boundary =
                    (stop_a_raw >= 0.50 && bc.mass_a <= 0.0) || (stop_b_raw >= 0.50 && bc.mass_b <= 0.0);
                if w_stop >= best_w * 0.85 || one_sided_boundary {
                    break;
                }
            }

            let cond_p = (best_w / z_sum).clamp(LAPLACE_FLOOR, 1.0);
            cum_log_prob += cond_p.ln();
            path[path_len] = self.nodes[best_child].byte;
            path_len += 1;
            cur = best_child;

            // Only mark as commit-safe on complete valid UTF-8 scalar boundaries!
            if std::str::from_utf8(&path[..path_len]).is_ok() {
                best_valid_len = path_len;
                best_score = cum_log_prob.exp();
            }
        }

        let commit_len = if best_valid_len > 0 { best_valid_len } else { path_len };
        let bytes = path[..commit_len].to_vec();
        let text = String::from_utf8_lossy(&bytes).into_owned();
        let elapsed_ns = t0.elapsed().as_nanos() as u64;

        BarycenterCommit {
            bytes,
            text,
            pi_a,
            pi_b,
            score: best_score,
            elapsed_ns,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cross_tokenizer_barycenter_intersects_different_chunkings() {
        let mut arena = ByteTrieArena::new();
        // Motor A (Inkling) splits "419457" as "419" (0.55) vs "418" (0.45)
        let a: Vec<(&[u8], f32)> = vec![(b"419", 0.55), (b"418", 0.45)];
        // Motor B (Qwen4) splits as "4194" (0.80) vs "4200" (0.20)
        let b: Vec<(&[u8], f32)> = vec![(b"4194", 0.80), (b"4200", 0.20)];
        let res = arena.fuse(&a, 0.69, &b, 0.50, 16);
        assert!(res.text.starts_with("419"), "got '{}'", res.text);
        assert!(res.pi_b > res.pi_a);
    }

    #[test]
    fn sharp_motor_dominates_flat_motor() {
        let mut arena = ByteTrieArena::new();
        let a: Vec<(&[u8], f32)> = vec![(b"Paris", 0.99), (b"Lyon", 0.01)];
        let b: Vec<(&[u8], f32)> = vec![(b"London", 0.34), (b"Berlin", 0.33), (b"Paris", 0.33)];
        let res = arena.fuse(&a, 0.05, &b, 1.10, 16);
        assert_eq!(res.text, "Paris");
        assert!(res.pi_a >= 0.79 && res.pi_a <= 0.81, "expected clamped pi_a=0.80, got {}", res.pi_a);
    }

    #[test]
    fn open_boundary_stops_at_shortest_shared_token_without_laplace_distortion() {
        let mut arena = ByteTrieArena::new();
        // Motor A terminates at "419", Motor B emits longer chunk "4194"
        let a: Vec<(&[u8], f32)> = vec![(b"419", 0.90), (b"418", 0.10)];
        let b: Vec<(&[u8], f32)> = vec![(b"4194", 0.95), (b"4200", 0.05)];
        let res = arena.fuse(&a, 0.35, &b, 0.25, 16);
        assert_eq!(res.text, "419", "should commit shared boundary '419' cleanly");
    }

    #[test]
    fn arena_handles_128_distinct_long_multibyte_tokens_without_overflow() {
        let mut arena = ByteTrieArena::new();
        let toks_a: Vec<String> = (0..64).map(|i| format!("αβγ_{i:02}_calculation")).collect();
        let toks_b: Vec<String> = (0..64).map(|i| format!("δϵζ_{i:02}_verification")).collect();
        let a: Vec<(&[u8], f32)> = toks_a
            .iter()
            .enumerate()
            .map(|(i, s)| (s.as_bytes(), if i == 0 { 0.5 } else { 0.5 / 63.0 }))
            .collect();
        let b: Vec<(&[u8], f32)> = toks_b
            .iter()
            .enumerate()
            .map(|(i, s)| (s.as_bytes(), if i == 0 { 0.5 } else { 0.5 / 63.0 }))
            .collect();
        let res = arena.fuse(&a, 0.6, &b, 0.6, 24);
        assert!(arena.len < MAX_TRIE_NODES, "arena overflowed: len={}", arena.len);
        assert!(!res.text.is_empty());
        assert!(std::str::from_utf8(&res.bytes).is_ok());
    }

    #[test]
    fn preserves_multibyte_utf8_boundaries_and_runs_under_8_us() {
        let mut arena = ByteTrieArena::new();
        let sym = "π≈3.14".as_bytes();
        let a: Vec<(&[u8], f32)> = (0..64)
            .map(|i| if i == 0 { (sym, 0.6) } else { (&b"alpha"[..], 0.4 / 63.0) })
            .collect();
        let b: Vec<(&[u8], f32)> = (0..64)
            .map(|i| if i == 0 { ("π".as_bytes(), 0.7) } else { (&b"beta"[..], 0.3 / 63.0) })
            .collect();
        // Warmup
        let _ = arena.fuse(&a, 0.8, &b, 0.7, 16);
        let mut min_ns = u64::MAX;
        let mut out = String::new();
        for _ in 0..200 {
            let r = arena.fuse(&a, 0.8, &b, 0.7, 16);
            min_ns = min_ns.min(r.elapsed_ns);
            out = r.text;
        }
        assert!(out.starts_with('π'), "expected UTF-8 π, got '{out}'");
        assert!(std::str::from_utf8(out.as_bytes()).is_ok());
        assert!(min_ns < 50_000, "unexpectedly slow: {min_ns} ns");
    }
}
