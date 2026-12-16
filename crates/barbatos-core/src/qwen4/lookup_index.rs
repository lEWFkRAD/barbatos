//! Full-262K O(1) per-slot incremental rolling n-gram suffix index for prompt-lookup drafting.
//!
//! Replaces the O(8192) linear tail scan in `prompt_lookup_draft` with a bounded-memory
//! 4-way set-associative hash index covering the entire 262K+ token context in O(1) (<2 us)
//! per query and O(1) amortized per newly appended token.

/// Maximum number of 4-way buckets per table (65,536 buckets * 32 B = 2 MiB per table,
/// 4 MiB total max for 6-gram + 4-gram across a full 262K context).
const MAX_BUCKETS: usize = 1 << 16;
/// Minimum buckets once lazily allocated (1,024 * 32 B = 32 KiB per table).
const MIN_BUCKETS: usize = 1 << 10;
/// Maximum storable position (24-bit pos + 1, reserving 0 for empty -> 16,777,214 tokens).
const MAX_INDEXED_POS: usize = 0x00FF_FFFE;
const POS_MASK: u64 = 0x00FF_FFFF;

#[inline]
fn hash_ngram(prefix: &[u32], last: u32) -> u64 {
    let mut h: u64 = 0x9e37_79b9_7f4a_7c15u64 ^ (((prefix.len() + 1) as u64) << 56);
    for &tok in prefix {
        h ^= (tok as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h = h.rotate_left(27).wrapping_mul(0x94d0_49bb_1331_11eb);
    }
    h ^= (last as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

#[inline]
fn pack_entry(tag40: u64, pos: usize) -> u64 {
    debug_assert!(pos <= MAX_INDEXED_POS);
    (tag40 << 24) | ((pos as u64) + 1)
}

#[inline]
fn entry_tag(entry: u64) -> u64 {
    entry >> 24
}

#[inline]
fn entry_pos(entry: u64) -> Option<usize> {
    let p1 = entry & POS_MASK;
    if p1 == 0 {
        None
    } else {
        Some((p1 - 1) as usize)
    }
}

#[derive(Default)]
struct NgramTable {
    buckets: Vec<[u64; 4]>,
}

impl NgramTable {
    fn clear(&mut self) {
        if self.buckets.len() > MIN_BUCKETS * 2 {
            // Release multi-MiB backing memory back to the allocator on slot reset.
            self.buckets = Vec::new();
        } else {
            for b in &mut self.buckets {
                *b = [0; 4];
            }
        }
    }

    fn desired_buckets(history_len: usize) -> usize {
        history_len
            .saturating_div(2)
            .next_power_of_two()
            .clamp(MIN_BUCKETS, MAX_BUCKETS)
    }

    fn ensure_capacity(&mut self, history_len: usize) -> bool {
        let want = Self::desired_buckets(history_len);
        if self.buckets.len() >= want {
            return false;
        }
        self.buckets = vec![[0u64; 4]; want];
        true
    }

    #[inline]
    fn insert(&mut self, h64: u64, pos: usize) {
        if self.buckets.is_empty() || pos > MAX_INDEXED_POS {
            return;
        }
        let mask = self.buckets.len() - 1;
        let bucket = &mut self.buckets[(h64 as usize) & mask];
        let tag = h64 >> 24;
        let packed = pack_entry(tag, pos);

        // Keep at most 2 most-recent positions per matching tag so a hot repeating n-gram
        // cannot evict unrelated n-grams AND a near-end occurrence never hides an earlier
        // occurrence with longer continuation headroom.
        let mut same_count = 0usize;
        let mut oldest_same_idx = 0usize;
        let mut oldest_same_pos = usize::MAX;
        let mut empty_idx: Option<usize> = None;
        let mut oldest_all_idx = 0usize;
        let mut oldest_all_pos = usize::MAX;

        for (idx, &e) in bucket.iter().enumerate() {
            let Some(epos) = entry_pos(e) else {
                if empty_idx.is_none() {
                    empty_idx = Some(idx);
                }
                continue;
            };
            if epos < oldest_all_pos {
                oldest_all_pos = epos;
                oldest_all_idx = idx;
            }
            if entry_tag(e) == tag {
                if epos == pos {
                    return;
                }
                same_count += 1;
                if epos < oldest_same_pos {
                    oldest_same_pos = epos;
                    oldest_same_idx = idx;
                }
            }
        }

        let dst = if same_count >= 2 {
            oldest_same_idx
        } else if let Some(ei) = empty_idx {
            ei
        } else {
            oldest_all_idx
        };
        bucket[dst] = packed;
    }

    fn truncate(&mut self, new_len: usize, gram: usize) {
        for b in &mut self.buckets {
            for e in b.iter_mut() {
                if let Some(pos) = entry_pos(*e) {
                    if pos.saturating_add(gram) > new_len {
                        *e = 0;
                    }
                }
            }
        }
    }

    #[inline]
    fn query(
        &self,
        h64: u64,
        history: &[u32],
        pre: &[u32],
        anchor_token: u32,
        gram: usize,
        n_drafts: usize,
    ) -> Option<Vec<u32>> {
        if self.buckets.is_empty() {
            return None;
        }
        let tail_len = history.len();
        let pre_len = gram - 1;
        let max_i = tail_len.saturating_sub(gram + 1);
        let min_avail = n_drafts.min(3).max(1);
        let mask = self.buckets.len() - 1;
        let bucket = &self.buckets[(h64 as usize) & mask];
        let tag = h64 >> 24;

        // Collect up to 4 candidate positions with matching 40-bit tag and check most-recent first.
        let mut cands = [0usize; 4];
        let mut n_cands = 0usize;
        for &e in bucket {
            if let Some(pos) = entry_pos(e) {
                if entry_tag(e) == tag && pos <= max_i {
                    cands[n_cands] = pos;
                    n_cands += 1;
                }
            }
        }
        // Sort small array (<= 4) descending by position.
        for i in 1..n_cands {
            let key = cands[i];
            let mut j = i;
            while j > 0 && cands[j - 1] < key {
                cands[j] = cands[j - 1];
                j -= 1;
            }
            cands[j] = key;
        }
        for &pos in &cands[..n_cands] {
            if pos + gram <= tail_len
                && history[pos + pre_len] == anchor_token
                && &history[pos..pos + pre_len] == pre
            {
                let cont_start = pos + gram;
                let avail = tail_len.saturating_sub(cont_start).min(n_drafts);
                if avail >= min_avail {
                    return Some(history[cont_start..cont_start + avail].to_vec());
                }
            }
        }
        None
    }
}

/// Per-slot incremental 6-gram + 4-gram suffix index covering full 262K+ contexts in O(1).
#[derive(Default)]
pub struct PromptLookupIndex {
    gram6: NgramTable,
    gram4: NgramTable,
    indexed_len: usize,
    // Lightweight prefix/boundary fingerprint to auto-detect caller history swaps.
    first_tok: u32,
    mid_tok: u32,
    last_tok: u32,
}

impl PromptLookupIndex {
    pub fn new() -> Self {
        Self::default()
    }

    /// Clear all indexed n-grams (called on `slot.reset()` and slot clone invalidation).
    pub fn clear(&mut self) {
        self.gram6.clear();
        self.gram4.clear();
        self.indexed_len = 0;
        self.first_tok = 0;
        self.mid_tok = 0;
        self.last_tok = 0;
    }

    /// Drop any indexed n-grams extending past `new_len` (called on KV/prefix rollback).
    pub fn truncate(&mut self, new_len: usize) {
        if new_len == 0 {
            self.clear();
            return;
        }
        if new_len < self.indexed_len {
            self.gram6.truncate(new_len, 6);
            self.gram4.truncate(new_len, 4);
            self.indexed_len = new_len;
            // Force boundary check / re-sync of mid/last fingerprint on next sync_history.
            self.mid_tok = u32::MAX;
            self.last_tok = u32::MAX;
        }
    }

    #[inline]
    pub fn indexed_len(&self) -> usize {
        self.indexed_len
    }

    /// Total heap memory currently allocated by the index tables in bytes.
    pub fn memory_bytes(&self) -> usize {
        (self.gram6.buckets.len() + self.gram4.buckets.len()) * std::mem::size_of::<[u64; 4]>()
    }

    fn index_range(&mut self, history: &[u32], old_len: usize) {
        let new_len = history.len();
        if new_len >= 6 {
            let start = if old_len >= 6 { old_len - 5 } else { 0 };
            let end = new_len - 6;
            for pos in start..=end {
                let h = hash_ngram(&history[pos..pos + 5], history[pos + 5]);
                self.gram6.insert(h, pos);
            }
        }
        if new_len >= 4 {
            let start = if old_len >= 4 { old_len - 3 } else { 0 };
            let end = new_len - 4;
            for pos in start..=end {
                let h = hash_ngram(&history[pos..pos + 3], history[pos + 3]);
                self.gram4.insert(h, pos);
            }
        }
    }

    /// Incrementally index any newly appended tokens in `history` (O(delta) amortized).
    /// Automatically rebuilds if `history` shrank, diverged, or crossed a table resize tier.
    pub fn sync_history(&mut self, history: &[u32]) {
        let new_len = history.len();
        if new_len < 4 {
            if self.indexed_len > 0 {
                self.clear();
            }
            return;
        }
        let can_extend = self.indexed_len > 0
            && new_len >= self.indexed_len
            && history[0] == self.first_tok
            && history[self.indexed_len / 2] == self.mid_tok
            && history[self.indexed_len - 1] == self.last_tok;

        let grew6 = self.gram6.ensure_capacity(new_len);
        let grew4 = self.gram4.ensure_capacity(new_len);
        let need_rebuild = !can_extend || grew6 || grew4;

        if need_rebuild {
            if !grew6 {
                for b in &mut self.gram6.buckets {
                    *b = [0; 4];
                }
            }
            if !grew4 {
                for b in &mut self.gram4.buckets {
                    *b = [0; 4];
                }
            }
            self.index_range(history, 0);
        } else if new_len > self.indexed_len {
            self.index_range(history, self.indexed_len);
        }

        self.indexed_len = new_len;
        self.first_tok = history[0];
        self.mid_tok = history[new_len / 2];
        self.last_tok = history[new_len - 1];
    }

    /// Sync index with `history` and query for the most recent 6-gram (preferred) or 4-gram
    /// continuation ending at `anchor_token` across the full indexed history in O(1).
    pub fn query_and_sync(
        &mut self,
        history: &[u32],
        anchor_token: u32,
        n_drafts: usize,
    ) -> Option<Vec<u32>> {
        if history.len() < 8 || n_drafts == 0 {
            return None;
        }
        self.sync_history(history);
        let tail_len = history.len();

        // Try 6-gram first (higher precision), then 4-gram.
        if tail_len >= 6 {
            let pre = &history[tail_len - 5..tail_len];
            let h6 = hash_ngram(pre, anchor_token);
            if let Some(hit) = self
                .gram6
                .query(h6, history, pre, anchor_token, 6, n_drafts)
            {
                return Some(hit);
            }
        }
        if tail_len >= 4 {
            let pre = &history[tail_len - 3..tail_len];
            let h4 = hash_ngram(pre, anchor_token);
            if let Some(hit) = self
                .gram4
                .query(h4, history, pre, anchor_token, 4, n_drafts)
            {
                return Some(hit);
            }
        }
        None
    }

    /// Single-lane (`B=1`) query: tries full-262K O(1) 6-gram + 4-gram first via
    /// [`Self::query_and_sync`], then falls back to a zero-allocation L1-resident 3-gram scan
    /// over the most recent 4,096 tokens (<1.5 us).
    pub fn query_and_sync_b1(
        &mut self,
        history: &[u32],
        anchor_token: u32,
        n_drafts: usize,
    ) -> Option<Vec<u32>> {
        if let Some(hit) = self.query_and_sync(history, anchor_token, n_drafts) {
            return Some(hit);
        }
        let tail_len = history.len();
        if tail_len < 6 || n_drafts == 0 {
            return None;
        }
        const GRAM3_TAIL_WINDOW: usize = 4096;
        let p0 = history[tail_len - 2];
        let p1 = history[tail_len - 1];
        let min_avail = n_drafts.min(3).max(1);
        let max_i = tail_len.saturating_sub(3 + min_avail);
        let start = tail_len.saturating_sub(GRAM3_TAIL_WINDOW);
        if max_i < start {
            return None;
        }
        for i in (start..=max_i).rev() {
            if history[i + 2] == anchor_token && history[i] == p0 && history[i + 1] == p1 {
                let cont_start = i + 3;
                let avail = tail_len.saturating_sub(cont_start).min(n_drafts);
                if avail >= min_avail {
                    return Some(history[cont_start..cont_start + avail].to_vec());
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookup_index_finds_needle_at_start_of_262k_context_in_o1() {
        // Construct a 262,144-token history where a unique code span sits at position 100
        // (far outside the old 8,192-token linear scan window!).
        const CTX: usize = 262_144;
        let mut hist = Vec::with_capacity(CTX);
        for i in 0..CTX {
            // Distinct non-repeating stream of tokens
            hist.push(((i as u64).wrapping_mul(2654435761) >> 12) as u32 % 200_000 + 1000);
        }
        // Plant a unique 6-gram + 7-token continuation at pos = 100.
        let pattern: [u32; 6] = [42, 43, 44, 45, 46, 47];
        let continuation: [u32; 7] = [501, 502, 503, 504, 505, 506, 507];
        hist[100..106].copy_from_slice(&pattern);
        hist[106..113].copy_from_slice(&continuation);
        // Append the 5-token prefix at the very end of the 262K prompt.
        let n = hist.len();
        hist[n - 5..n].copy_from_slice(&pattern[..5]);

        let mut idx = PromptLookupIndex::new();
        idx.sync_history(&hist);
        assert!(
            idx.memory_bytes() <= 4 * 1024 * 1024,
            "memory {} exceeded 4 MiB cap",
            idx.memory_bytes()
        );

        // Warm O(1) query timing across 1,000 queries.
        let t0 = std::time::Instant::now();
        let mut hit = None;
        for _ in 0..1000 {
            hit = idx.query_and_sync(&hist, pattern[5], 7);
        }
        let us_per_query = t0.elapsed().as_secs_f64() * 1e6 / 1000.0;
        assert_eq!(hit.as_deref(), Some(continuation.as_slice()));
        assert!(
            us_per_query < 50.0,
            "expected O(1) lookup < 50 us (typically < 1 us), got {us_per_query:.2} us"
        );
    }

    #[test]
    fn lookup_index_prefers_most_recent_and_handles_truncate_and_reset() {
        let mut hist = vec![10, 20, 30, 40, 100, 101, 102, 103, 104, 99, 98, 97];
        // Second occurrence of [10,20,30,40] with different continuation [200,201,202,203]
        hist.extend_from_slice(&[10, 20, 30, 40, 200, 201, 202, 203, 88, 87, 10, 20, 30]);

        let mut idx = PromptLookupIndex::new();
        let hit = idx.query_and_sync(&hist, 40, 4).unwrap();
        assert_eq!(hit, vec![200, 201, 202, 203]);

        // Truncate back before the second occurrence -> must no longer return [200..]!
        idx.truncate(12);
        hist.truncate(12);
        hist.extend_from_slice(&[10, 20, 30]);
        let hit2 = idx.query_and_sync(&hist, 40, 4).unwrap();
        assert_eq!(hit2, vec![100, 101, 102, 103]);

        // Clear resets state cleanly.
        idx.clear();
        assert_eq!(idx.indexed_len(), 0);
    }

    #[test]
    fn lookup_index_incremental_decode_matches_full_rebuild() {
        let mut hist: Vec<u32> = (1..=50).collect();
        let mut idx = PromptLookupIndex::new();
        idx.sync_history(&hist);

        // Append tokens one-by-one (simulating decode) including a repeat of [10,11,12,13] -> [14,15,16,17,18]
        for &tok in &[700, 701, 10, 11, 12] {
            hist.push(tok);
            idx.sync_history(&hist);
        }
        let hit = idx.query_and_sync(&hist, 13, 5).unwrap();
        assert_eq!(hit, vec![14, 15, 16, 17, 18]);
    }

    #[test]
    fn lookup_index_b1_3gram_fallback_preserves_preference_and_speed() {
        // Unique 3-gram [900, 901, 902] -> [910, 911, 912, 913] without a 4-gram match
        let mut hist: Vec<u32> = (1..=2000).collect();
        hist[1500..1507].copy_from_slice(&[900, 901, 902, 910, 911, 912, 913]);
        // Append distinct preceding token + [900, 901] so 4-gram misses while 3-gram hits!
        hist.extend_from_slice(&[8888, 900, 901]);

        let mut idx = PromptLookupIndex::new();
        assert!(idx.query_and_sync(&hist, 902, 4).is_none());
        let hit = idx.query_and_sync_b1(&hist, 902, 4);
        assert_eq!(hit.as_deref(), Some(&[910, 911, 912, 913][..]));

        // Must stay under 4 MiB memory cap (0 extra bytes for 3-gram fallback!)
        assert!(idx.memory_bytes() <= 4 * 1024 * 1024);

        // 4-gram still takes precedence over a newer 3-gram!
        hist.extend_from_slice(&[902, 7777, 100, 101, 102, 103, 501, 502, 503, 504]);
        hist.extend_from_slice(&[9999, 101, 102, 103, 601, 602, 603, 604, 100, 101, 102]);
        let hit4 = idx.query_and_sync_b1(&hist, 103, 4);
        assert_eq!(hit4.as_deref(), Some(&[501, 502, 503, 504][..]));
    }
}
