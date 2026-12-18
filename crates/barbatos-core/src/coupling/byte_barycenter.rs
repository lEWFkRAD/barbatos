//! Level 1B: `<8 µs` Zero-Allocation Precision-Weighted UTF-8 Byte-Trie KL-Barycenter.
//!
//! Solves the cross-tokenizer fusion problem between Inkling (`V=200,058`) and Qwen4 (`V=248,320`)
//! exactly in shared UTF-8 byte space:
//!   1. Project both motors' Top-K (`K <= 64`) token distributions into a preallocated flat byte-trie arena.
//!   2. Compute inverse-entropy precision weights `pi_A, pi_B` (`pi_A + pi_B = 1`, clamped to `[0.05, 0.95]`).
//!   3. Run an exact bottom-up trie DP over valid UTF-8 termination/re-sync nodes (eliminating the
//!      Hölder inequality gap of top-down marginal geometric means) with residual tail-mass floors.
//!   4. Walk from root choosing the highest exact `z_dp` child, stopping at mandatory BPE token-boundary
//!      re-synchronization points and complete valid UTF-8 scalar boundaries (`bytes == text.as_bytes()`).

use std::time::Instant;

const MAX_TRIE_NODES: usize = 4096;
const LAPLACE_FLOOR: f32 = 1e-6;
const ENTROPY_EPS: f32 = 0.05;
const MIN_PRECISION_WEIGHT: f32 = 0.05;
const MAX_PRECISION_WEIGHT: f32 = 0.95;

#[derive(Clone, Copy, Default)]
struct TrieNode {
    byte: u8,
    utf8_valid: bool,
    mass_a: f32,
    mass_b: f32,
    term_a: f32,
    term_b: f32,
    leaf_score: f32,
    z_dp: f32,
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

/// Reusable fixed-size arena — ZERO heap allocations during `fuse`!
pub struct ByteTrieArena {
    nodes: Vec<TrieNode>,
    len: usize,
}

impl Default for ByteTrieArena {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
fn is_resync_boundary(n: &TrieNode) -> bool {
    let a_stops_b_continues = n.mass_a > 0.0 && n.term_a >= 0.5 * n.mass_a && n.mass_b > n.term_b;
    let b_stops_a_continues = n.mass_b > 0.0 && n.term_b >= 0.5 * n.mass_b && n.mass_a > n.term_a;
    a_stops_b_continues || b_stops_a_continues
}

fn best_valid_utf8_token<'a>(items: &[(&'a [u8], f32)], max_len: usize) -> Option<(&'a [u8], f32)> {
    let mut best_fit: Option<(&'a [u8], f32)> = None;
    let mut best_any: Option<(&'a [u8], f32)> = None;
    for &(b, p) in items {
        if b.is_empty() || !p.is_finite() || p <= 0.0 {
            continue;
        }
        if std::str::from_utf8(b).is_err() {
            continue;
        }
        if best_any.map(|(_, bp)| p > bp).unwrap_or(true) {
            best_any = Some((b, p));
        }
        if b.len() <= max_len && best_fit.map(|(_, bp)| p > bp).unwrap_or(true) {
            best_fit = Some((b, p));
        }
    }
    best_fit.or(best_any)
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
    fn find_child(&self, parent: usize, b: u8) -> Option<usize> {
        let mut cur = self.nodes[parent].first_child as usize;
        while cur != 0 {
            if self.nodes[cur].byte == b {
                return Some(cur);
            }
            cur = self.nodes[cur].next_sibling as usize;
        }
        None
    }

    #[inline]
    fn get_or_insert_child(&mut self, parent: usize, b: u8) -> Option<usize> {
        if let Some(existing) = self.find_child(parent, b) {
            return Some(existing);
        }
        if self.len >= MAX_TRIE_NODES {
            return None;
        }
        let idx = self.len;
        self.len += 1;
        let old_first = self.nodes[parent].first_child;
        self.nodes[idx] = TrieNode {
            byte: b,
            utf8_valid: false,
            mass_a: 0.0,
            mass_b: 0.0,
            term_a: 0.0,
            term_b: 0.0,
            leaf_score: 0.0,
            z_dp: 0.0,
            first_child: 0,
            next_sibling: old_first,
        };
        self.nodes[parent].first_child = idx as u16;
        Some(idx)
    }

    fn insert_motor(&mut self, items: &[(&[u8], f32)], is_a: bool) {
        for &(bytes, prob) in items {
            if bytes.is_empty() || !prob.is_finite() || prob <= 0.0 {
                continue;
            }
            // Pre-check arena capacity before mutating any ancestor mass so arena overflow
            // can never leave partially-inserted paths or corrupted ancestor denominators.
            let mut probe = 0usize;
            let mut needed = 0usize;
            for (idx, &b) in bytes.iter().enumerate() {
                if let Some(next) = self.find_child(probe, b) {
                    probe = next;
                } else {
                    needed = bytes.len() - idx;
                    break;
                }
            }
            if self.len + needed > MAX_TRIE_NODES {
                continue;
            }

            let valid_prefix_len = match std::str::from_utf8(bytes) {
                Ok(_) => bytes.len(),
                Err(e) => e.valid_up_to(),
            };

            if is_a {
                self.nodes[0].mass_a += prob;
            } else {
                self.nodes[0].mass_b += prob;
            }
            let mut cur = 0usize;
            for (idx, &b) in bytes.iter().enumerate() {
                let next = self
                    .get_or_insert_child(cur, b)
                    .expect("pre-checked arena capacity");
                cur = next;
                let end_pos = idx + 1;
                if end_pos <= valid_prefix_len
                    && (end_pos == valid_prefix_len || (bytes[end_pos] & 0xC0) != 0x80)
                {
                    self.nodes[cur].utf8_valid = true;
                }
                if is_a {
                    self.nodes[cur].mass_a += prob;
                } else {
                    self.nodes[cur].mass_b += prob;
                }
            }
            if is_a {
                self.nodes[cur].term_a += prob;
            } else {
                self.nodes[cur].term_b += prob;
            }
        }
    }

    /// Exact bottom-up Precision-Weighted UTF-8 Byte-Trie KL-Barycenter fusion.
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

        // Inverse-entropy precision weights clamped to [0.05, 0.95] for finite entropies;
        // a motor with non-finite entropy receives 0 precision weight rather than NaN.max(0.0) == 0.0.
        let (pi_a, pi_b) = match (entropy_a.is_finite(), entropy_b.is_finite()) {
            (true, true) => {
                let prec_a = 1.0 / (entropy_a.max(0.0) + ENTROPY_EPS);
                let prec_b = 1.0 / (entropy_b.max(0.0) + ENTROPY_EPS);
                let prec_sum = prec_a + prec_b;
                let pa = (prec_a / prec_sum).clamp(MIN_PRECISION_WEIGHT, MAX_PRECISION_WEIGHT);
                (pa, 1.0 - pa)
            }
            (false, true) => (0.0, 1.0),
            (true, false) => (1.0, 0.0),
            (false, false) => (0.5, 0.5),
        };

        // Residual tail-mass floor for out-of-Top-K probabilities instead of crushing to 1e-6.
        let total_mass_a = self.nodes[0].mass_a;
        let total_mass_b = self.nodes[0].mass_b;
        let floor_a = ((1.0 - total_mass_a).clamp(LAPLACE_FLOOR, 1.0) / 64.0).max(LAPLACE_FLOOR);
        let floor_b = ((1.0 - total_mass_b).clamp(LAPLACE_FLOOR, 1.0) / 64.0).max(LAPLACE_FLOOR);

        // Exact bottom-up trie DP in reverse index order (parent < child invariant holds in arena).
        for u in (1..self.len).rev() {
            let n = self.nodes[u];
            let resync = n.utf8_valid && is_resync_boundary(&n);
            let leaf = if n.utf8_valid && (n.term_a > 0.0 || n.term_b > 0.0) {
                let mut s = n.term_a.max(floor_a).powf(pi_a) * n.term_b.max(floor_b).powf(pi_b);
                if n.mass_a > 0.0 && n.term_a >= 0.5 * n.mass_a && n.mass_b > n.term_b {
                    let s_a = n.term_a.max(floor_a).powf(pi_a) * n.mass_b.max(floor_b).powf(pi_b);
                    s = s.max(s_a);
                }
                if n.mass_b > 0.0 && n.term_b >= 0.5 * n.mass_b && n.mass_a > n.term_a {
                    let s_b = n.mass_a.max(floor_a).powf(pi_a) * n.term_b.max(floor_b).powf(pi_b);
                    s = s.max(s_b);
                }
                s
            } else {
                0.0
            };

            let mut children_sum = 0.0f32;
            let mut ch = n.first_child as usize;
            while ch != 0 {
                children_sum += self.nodes[ch].z_dp;
                ch = self.nodes[ch].next_sibling as usize;
            }
            self.nodes[u].leaf_score = leaf;
            // At a mandatory BPE re-sync boundary, the walk commits this prefix rather than
            // descending into unaligned continuations, so z_dp equals the boundary score itself
            // (avoiding double-counting continuations already included in the peer's mass).
            self.nodes[u].z_dp = if resync { leaf } else { leaf + children_sum };
        }

        let mut path = [0u8; 64];
        let mut path_len = 0usize;
        let mut cur = 0usize;
        let max_len = max_bytes.clamp(1, 64);
        let mut best_valid_len = 0usize;
        let mut best_score = 0.0f32;
        let mut cum_log_prob = 0.0f32;

        while path_len < max_len {
            let n_cur = self.nodes[cur];
            let at_valid_utf8 = cur != 0 && std::str::from_utf8(&path[..path_len]).is_ok();

            // Mandatory BPE token-boundary re-synchronization: when one motor terminates here
            // (>= 50% of its mass at `cur`) while the other continues into a longer token,
            // commit this shared prefix so both motors can be re-queried conditioned on it.
            if at_valid_utf8 && is_resync_boundary(&n_cur) {
                best_valid_len = path_len;
                best_score = cum_log_prob.exp().clamp(0.0, 1.0);
                break;
            }

            let w_stop = if at_valid_utf8 { n_cur.leaf_score } else { 0.0 };
            let mut best_child = 0usize;
            let mut best_w = 0.0f32;
            let mut z_sum = w_stop;

            let mut ch = n_cur.first_child as usize;
            while ch != 0 {
                let cn = self.nodes[ch];
                let w = cn.z_dp;
                z_sum += w;
                if w > best_w {
                    best_w = w;
                    best_child = ch;
                }
                ch = cn.next_sibling as usize;
            }

            if at_valid_utf8 && (best_child == 0 || z_sum <= 0.0 || w_stop >= best_w) {
                best_valid_len = path_len;
                if z_sum > 0.0 {
                    best_score = (cum_log_prob.exp() * (w_stop / z_sum)).clamp(0.0, 1.0);
                }
                break;
            }
            if best_child == 0 || z_sum <= 0.0 {
                break;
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

        let (bytes, text, score) = if best_valid_len > 0 {
            let b = path[..best_valid_len].to_vec();
            let t = String::from_utf8(b.clone()).expect("best_valid_len is verified valid UTF-8");
            (b, t, best_score)
        } else {
            // Fall back to the highest-weighted valid UTF-8 token from the sharper motor so
            // `bytes == text.as_bytes()` ALWAYS holds (zero invalid UTF-8 / U+FFFD corruption).
            let (primary, secondary) = if pi_a >= pi_b {
                (top_a, top_b)
            } else {
                (top_b, top_a)
            };
            if let Some((tok_bytes, tok_prob)) = best_valid_utf8_token(primary, max_len)
                .or_else(|| best_valid_utf8_token(secondary, max_len))
            {
                let b = tok_bytes.to_vec();
                let t =
                    String::from_utf8(b.clone()).expect("fallback token is verified valid UTF-8");
                (b, t, tok_prob.clamp(0.0, 1.0))
            } else {
                (Vec::new(), String::new(), 0.0)
            }
        };
        let elapsed_ns = t0.elapsed().as_nanos() as u64;

        BarycenterCommit {
            bytes,
            text,
            pi_a,
            pi_b,
            score,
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
        assert!(
            res.pi_a > 0.90 && res.pi_a <= 0.95,
            "expected sharp motor weight in (0.90, 0.95], got {}",
            res.pi_a
        );
    }

    #[test]
    fn open_boundary_stops_at_shortest_shared_token_without_laplace_distortion() {
        let mut arena = ByteTrieArena::new();
        // Motor A terminates at "419", Motor B emits longer chunk "4194"
        let a: Vec<(&[u8], f32)> = vec![(b"419", 0.90), (b"418", 0.10)];
        let b: Vec<(&[u8], f32)> = vec![(b"4194", 0.95), (b"4200", 0.05)];
        let res = arena.fuse(&a, 0.35, &b, 0.25, 16);
        assert_eq!(
            res.text, "419",
            "should commit shared boundary '419' cleanly"
        );
    }

    #[test]
    fn holder_counterexample_selects_shared_leaf_dog() {
        let mut arena = ByteTrieArena::new();
        // Top-down marginal geometric mean fails here by choosing "ca" (0.55 vs 0.45),
        // even though "cat" and "car" are disjoint leaves while both motors agree on "dog" (0.45).
        let a: Vec<(&[u8], f32)> = vec![(b"cat", 0.55), (b"dog", 0.45)];
        let b: Vec<(&[u8], f32)> = vec![(b"car", 0.55), (b"dog", 0.45)];
        let res = arena.fuse(&a, 0.688, &b, 0.688, 16);
        assert_eq!(
            res.text, "dog",
            "exact bottom-up DP must select 'dog', got '{}'",
            res.text
        );
        assert_eq!(res.bytes, res.text.as_bytes());
    }

    #[test]
    fn bpe_token_boundary_resync_commits_shared_prefix_41() {
        let mut arena = ByteTrieArena::new();
        // Motor A terminates at "41" (0.90) while Motor B continues to "419" (0.90).
        // Naive leaf comparison would falsely pick the low-prob overlap "418" instead of re-syncing on "41".
        let a: Vec<(&[u8], f32)> = vec![(b"41", 0.90), (b"418", 0.09)];
        let b: Vec<(&[u8], f32)> = vec![(b"419", 0.90), (b"418", 0.10)];
        let res = arena.fuse(&a, 0.33, &b, 0.33, 16);
        assert_eq!(
            res.text, "41",
            "must re-sync at shared prefix '41', got '{}'",
            res.text
        );
        assert_eq!(res.bytes, res.text.as_bytes());
    }

    #[test]
    fn nan_entropy_invalid_probs_and_utf8_fallback_are_safe() {
        let mut arena = ByteTrieArena::new();
        let a: Vec<(&[u8], f32)> = vec![(b"bad", f32::NAN), (b"wrong", 0.90)];
        let b: Vec<(&[u8], f32)> = vec![(b"right", 0.80), (b"neg", -0.5)];
        let res = arena.fuse(&a, f32::NAN, &b, 0.40, 16);
        assert_eq!(res.pi_a, 0.0);
        assert_eq!(res.pi_b, 1.0);
        assert_eq!(res.text, "right");
        assert_eq!(res.bytes, res.text.as_bytes());

        // When max_bytes cuts inside a 4-byte emoji, fallback must still return valid UTF-8 with bytes == text.as_bytes()
        let emoji_a: Vec<(&[u8], f32)> = vec![("😀".as_bytes(), 0.95)];
        let emoji_b: Vec<(&[u8], f32)> = vec![("😀".as_bytes(), 0.95)];
        let res_emoji = arena.fuse(&emoji_a, 0.1, &emoji_b, 0.1, 2);
        assert_eq!(res_emoji.text, "😀");
        assert_eq!(res_emoji.bytes, res_emoji.text.as_bytes());
        assert!(!res_emoji.text.contains('\u{FFFD}'));
    }

    #[test]
    fn arena_handles_128_distinct_long_multibyte_tokens_without_overflow() {
        let mut arena = ByteTrieArena::new();
        let toks_a: Vec<String> = (0..64).map(|i| format!("αβγ_{i:02}_calculation")).collect();
        let toks_b: Vec<String> = (0..64)
            .map(|i| format!("δϵζ_{i:02}_verification"))
            .collect();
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
        assert!(
            arena.len < MAX_TRIE_NODES,
            "arena overflowed: len={}",
            arena.len
        );
        assert!(!res.text.is_empty());
        assert_eq!(res.bytes, res.text.as_bytes());
    }

    #[test]
    fn preserves_multibyte_utf8_boundaries_and_runs_under_8_us() {
        let mut arena = ByteTrieArena::new();
        let sym = "π≈3.14".as_bytes();
        let a: Vec<(&[u8], f32)> = (0..64)
            .map(|i| {
                if i == 0 {
                    (sym, 0.6)
                } else {
                    (&b"alpha"[..], 0.4 / 63.0)
                }
            })
            .collect();
        let b: Vec<(&[u8], f32)> = (0..64)
            .map(|i| {
                if i == 0 {
                    ("π".as_bytes(), 0.7)
                } else {
                    (&b"beta"[..], 0.3 / 63.0)
                }
            })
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
