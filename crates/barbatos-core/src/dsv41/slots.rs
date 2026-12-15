//! Multi-session continuous-batching slot pool for DeepSeek-V4.1-Flash-1214.
//!
//! DeepSeek-V4.1-Flash has a tiny compressed KV cache: ~126.77 MiB per session
//! at 128K FP8 and ~250.77 MiB per session at 256K FP8. That makes 8 to 16+
//! concurrent sessions on one RTX PRO 6000 practical, so this module provides:
//!
//! - exact FP8 KV byte accounting per session and for the whole pool,
//! - a configurable slot pool (`max_slots` up to 64; default 16 at 128K and
//!   8 at 256K; `BARBATOS_DSV41_MAX_SLOTS=32` at 128K or `64` at 64K fits in
//!   ~3.96 GiB of compressed FP8 KV),
//! - interactive vs background scheduling with anti-starvation aging,
//! - prefix-hash matching over chunked KV with Copy-on-Write (CoW) reuse
//!   tracking across sessions.
//!
//! Pure-Rust std-only, so it compiles standalone and drops into `barbatos-core`.

use std::collections::HashMap;

// ---------------------------------------------------------------------------
// Exact FP8 KV footprint (matches specs/dsv41_types_prototype.rs)
// ---------------------------------------------------------------------------

pub const KV_LAYERS: usize = 40;
pub const WINDOW_SLOTS: usize = 136;
pub const WINDOW_ROW_BYTES_FP8: usize = 528;
pub const COMP_ROW_BYTES_FP8: usize = 288;
pub const IDX_ROW_BYTES_FP8: usize = 80;
/// 3 x 8 KiB (ratio 2 layers 2, 8, 14) + 4 KiB (ratio 1 layer 20).
pub const COMPRESSOR_STATE_BYTES: u64 = 28_672;
/// Decode rows scored at once by the indexer workspace.
pub const MAX_DECODE_ROWS: u64 = 8;
/// `cache_rows(pos, ratio) = pos / ratio + 1`.
pub const fn cache_rows(positions: u64, ratio: u64) -> u64 {
    positions / ratio + 1
}

/// Exact FP8 KV bytes for one session at `context_len` positions.
///
/// Components: 40 window rings (136 x 528 B), 3 ratio-2 compressed layers and
/// 1 ratio-1 compressed layer (368 B per row: 288 latent + 80 index key),
/// compressor partial-group state (28,672 B), and the decode indexer workspace
/// (8 x (positions + 1) x 9 B).
pub fn fp8_kv_bytes_per_session(context_len: usize) -> u64 {
    let ctx = context_len as u64;
    let window = KV_LAYERS as u64 * WINDOW_SLOTS as u64 * WINDOW_ROW_BYTES_FP8 as u64;
    let row_bytes = (COMP_ROW_BYTES_FP8 + IDX_ROW_BYTES_FP8) as u64; // 368
    let csa = 3 * cache_rows(ctx, 2) * row_bytes;
    let hca = cache_rows(ctx, 1) * row_bytes;
    let workspace = MAX_DECODE_ROWS * (ctx + 1) * 9;
    window + csa + hca + COMPRESSOR_STATE_BYTES + workspace
}

pub const MAX_SLOTS_LIMIT: usize = 64;
pub const DEFAULT_SLOTS_128K: usize = 16;
pub const DEFAULT_SLOTS_256K: usize = 8;

/// Default concurrent session count for a context length: 16 at <=128K,
/// 8 at <=256K, then scaled down for larger contexts.
pub fn default_max_slots_for_context(context_len: usize) -> usize {
    if context_len <= 131_072 {
        DEFAULT_SLOTS_128K
    } else if context_len <= 262_144 {
        DEFAULT_SLOTS_256K
    } else if context_len <= 524_288 {
        4
    } else {
        2
    }
}

// ---------------------------------------------------------------------------
// Slot pool configuration
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotPoolConfig {
    /// Number of concurrent session slots (1..=64).
    pub max_slots: usize,
    /// Maximum context length per session in tokens.
    pub context_len: usize,
    /// Optional hard cap on total KV VRAM bytes for the pool.
    pub kv_budget_bytes: Option<u64>,
    /// Tokens per CoW / prefix-hash chunk.
    pub prefix_chunk_tokens: usize,
    /// Background priority boost per tick of waiting.
    pub aging_per_tick: u64,
    /// Age (ticks since last scheduled) at which a background slot is promoted
    /// above interactive slots.
    pub starvation_threshold: u64,
    /// Priority bonus added once a background slot crosses the starvation threshold.
    pub starvation_bonus: u64,
    /// Base priority of an interactive slot.
    pub interactive_base: u64,
}

impl SlotPoolConfig {
    pub fn for_context(context_len: usize) -> Self {
        Self {
            max_slots: default_max_slots_for_context(context_len),
            context_len,
            kv_budget_bytes: None,
            prefix_chunk_tokens: 512,
            aging_per_tick: 10_000,
            starvation_threshold: 8,
            starvation_bonus: 1_000_000_000,
            interactive_base: 1_000_000,
        }
    }

    pub fn with_max_slots(mut self, max_slots: usize) -> Self {
        self.max_slots = max_slots;
        self
    }

    pub fn with_kv_budget(mut self, budget_bytes: u64) -> Self {
        self.kv_budget_bytes = Some(budget_bytes);
        self
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.max_slots == 0 || self.max_slots > MAX_SLOTS_LIMIT {
            return Err(format!(
                "max_slots {} out of 1..={}",
                self.max_slots, MAX_SLOTS_LIMIT
            ));
        }
        if self.context_len == 0 {
            return Err("context_len must be > 0".into());
        }
        if self.prefix_chunk_tokens == 0 {
            return Err("prefix_chunk_tokens must be > 0".into());
        }
        if self.starvation_threshold == 0 {
            return Err("starvation_threshold must be > 0".into());
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Slot state, priority, CoW chunks, stats
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotState {
    Free,
    /// Admitted and waiting to be scheduled (may need prefill and/or decode).
    Waiting,
    /// Running prefill (pos < tokens.len()).
    Prefill,
    /// Running decode.
    Decode,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Priority {
    Interactive,
    Background,
}

#[derive(Clone, Debug)]
struct KvChunk {
    /// Prefix-chain hash (valid when `tokens_len == chunk_tokens`).
    hash: u64,
    tokens_len: usize,
    refcount: u32,
    shared: bool,
}

#[derive(Clone, Debug)]
pub struct Slot {
    pub id: usize,
    pub state: SlotState,
    pub priority: Priority,
    /// Authoritative prompt + generated token vector for this lane.
    pub tokens: Vec<i32>,
    /// Number of tokens whose KV has been written (prefix-cached + prefilled + decoded).
    pub pos: usize,
    pub waiting_since: u64,
    pub last_scheduled: u64,
    pub steps_run: u64,
    pub decode_steps: u64,
    /// Chunk ids (index into the pool chunk arena), one per `prefix_chunk_tokens`.
    pub chunk_ids: Vec<usize>,
    pub shared_prefix_tokens: usize,
}

impl Slot {
    pub fn is_active(&self) -> bool {
        self.state != SlotState::Free
    }

    pub fn pending_prefill_tokens(&self) -> usize {
        self.tokens.len().saturating_sub(self.pos)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolStats {
    pub admitted: u64,
    pub released: u64,
    pub prefix_hits: u64,
    pub prefix_hit_tokens: u64,
    pub adopted_chunks: u64,
    pub cow_splits: u64,
    pub batch_steps: u64,
    pub slot_steps: u64,
    pub aged_promotions: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefixMatch {
    pub chunks: usize,
    pub tokens: usize,
    pub chunk_ids: Vec<usize>,
    /// A currently active slot holding the matched prefix, if any.
    pub source_slot: Option<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchSelection {
    pub tick: u64,
    pub slots: Vec<usize>,
    pub interactive: usize,
    pub background: usize,
    pub aged_promoted: usize,
}

// ---------------------------------------------------------------------------
// Prefix chain hashing
// ---------------------------------------------------------------------------

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn hash_chunk(prev: u64, tokens: &[i32]) -> u64 {
    let mut h = prev ^ 0x9e37_79b9_7f4a_7c15;
    for &t in tokens {
        h ^= (t as u32) as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h ^= tokens.len() as u64;
    h = h.wrapping_mul(FNV_PRIME);
    h ^ (h >> 29)
}

// ---------------------------------------------------------------------------
// Slot pool
// ---------------------------------------------------------------------------

pub struct SlotPool {
    config: SlotPoolConfig,
    slots: Vec<Slot>,
    tick: u64,
    chunks: Vec<KvChunk>,
    /// prefix-chain hash -> chunk id (cached chunks stay available after release).
    prefix_index: HashMap<u64, usize>,
    stats: PoolStats,
}

impl SlotPool {
    pub fn new(config: SlotPoolConfig) -> Result<Self, String> {
        config.validate()?;
        let per_session = fp8_kv_bytes_per_session(config.context_len);
        let total = per_session
            .checked_mul(config.max_slots as u64)
            .ok_or_else(|| "KV byte total overflow".to_string())?;
        if let Some(budget) = config.kv_budget_bytes {
            if total > budget {
                return Err(format!(
                    "KV budget exceeded: {} slots x {} B = {} B > budget {} B",
                    config.max_slots, per_session, total, budget
                ));
            }
        }
        let slots = (0..config.max_slots)
            .map(|id| Slot {
                id,
                state: SlotState::Free,
                priority: Priority::Interactive,
                tokens: Vec::new(),
                pos: 0,
                waiting_since: 0,
                last_scheduled: 0,
                steps_run: 0,
                decode_steps: 0,
                chunk_ids: Vec::new(),
                shared_prefix_tokens: 0,
            })
            .collect();
        Ok(Self {
            config,
            slots,
            tick: 0,
            chunks: Vec::new(),
            prefix_index: HashMap::new(),
            stats: PoolStats::default(),
        })
    }

    pub fn for_context(context_len: usize) -> Result<Self, String> {
        Self::new(SlotPoolConfig::for_context(context_len))
    }

    pub fn config(&self) -> &SlotPoolConfig {
        &self.config
    }

    pub fn max_slots(&self) -> usize {
        self.config.max_slots
    }

    pub fn kv_bytes_per_session(&self) -> u64 {
        fp8_kv_bytes_per_session(self.config.context_len)
    }

    /// Exact total KV reservation for the configured slot count.
    pub fn kv_bytes_total(&self) -> u64 {
        self.kv_bytes_per_session() * self.config.max_slots as u64
    }

    pub fn stats(&self) -> PoolStats {
        self.stats
    }

    pub fn tick(&self) -> u64 {
        self.tick
    }

    pub fn slot(&self, id: usize) -> Option<&Slot> {
        self.slots.get(id)
    }

    pub fn slots(&self) -> &[Slot] {
        &self.slots
    }

    pub fn active_count(&self) -> usize {
        self.slots.iter().filter(|s| s.is_active()).count()
    }

    pub fn chunk_refcount(&self, chunk_id: usize) -> Option<u32> {
        self.chunks.get(chunk_id).map(|c| c.refcount)
    }

    pub fn chunk_is_shared(&self, chunk_id: usize) -> Option<bool> {
        self.chunks.get(chunk_id).map(|c| c.shared)
    }

    pub fn cached_chunk_count(&self) -> usize {
        self.chunks.len()
    }

    fn chunk_hashes(&self, tokens: &[i32]) -> Vec<u64> {
        let ct = self.config.prefix_chunk_tokens;
        let n_full = tokens.len() / ct;
        let mut out = Vec::with_capacity(n_full);
        let mut prev = FNV_OFFSET;
        for i in 0..n_full {
            let h = hash_chunk(prev, &tokens[i * ct..(i + 1) * ct]);
            out.push(h);
            prev = h;
        }
        out
    }

    /// Longest full-chunk prefix of `tokens` currently present in the prefix cache.
    pub fn match_prefix(&self, tokens: &[i32]) -> Option<PrefixMatch> {
        let ct = self.config.prefix_chunk_tokens;
        let hashes = self.chunk_hashes(tokens);
        let mut chunk_ids = Vec::new();
        for &h in &hashes {
            match self.prefix_index.get(&h) {
                Some(&cid) => chunk_ids.push(cid),
                None => break,
            }
        }
        if chunk_ids.is_empty() {
            return None;
        }
        let source_slot = self
            .slots
            .iter()
            .find(|s| s.is_active() && s.chunk_ids.first() == Some(&chunk_ids[0]))
            .map(|s| s.id);
        Some(PrefixMatch {
            chunks: chunk_ids.len(),
            tokens: chunk_ids.len() * ct,
            chunk_ids,
            source_slot,
        })
    }

    /// Admit a session with `tokens`. A matching cached prefix is shared
    /// zero-copy (refcounts incremented); the slot starts at the matched
    /// prefix boundary and needs prefill only for the suffix.
    pub fn admit(&mut self, tokens: &[i32], priority: Priority) -> Result<usize, String> {
        if tokens.is_empty() {
            return Err("prompt must not be empty".into());
        }
        if tokens.len() > self.config.context_len {
            return Err(format!(
                "prompt len {} exceeds context_len {}",
                tokens.len(),
                self.config.context_len
            ));
        }
        let id = self
            .slots
            .iter()
            .position(|s| s.state == SlotState::Free)
            .ok_or_else(|| "no free slot".to_string())?;
        let ct = self.config.prefix_chunk_tokens;
        let hashes = self.chunk_hashes(tokens);

        let mut chunk_ids = Vec::new();
        let mut matched_tokens = 0usize;
        for (i, &h) in hashes.iter().enumerate() {
            match self.prefix_index.get(&h).copied() {
                Some(cid) => {
                    self.chunks[cid].refcount += 1;
                    self.chunks[cid].shared = self.chunks[cid].refcount > 1;
                    chunk_ids.push(cid);
                    matched_tokens += ct;
                    let _ = i;
                }
                None => break,
            }
        }
        if matched_tokens > 0 {
            self.stats.prefix_hits += 1;
            self.stats.prefix_hit_tokens += matched_tokens as u64;
            self.stats.adopted_chunks += chunk_ids.len() as u64;
        }

        let total_chunks = (tokens.len() + ct - 1) / ct;
        for i in chunk_ids.len()..total_chunks {
            let start = i * ct;
            let end = (start + ct).min(tokens.len());
            let slice = &tokens[start..end];
            let h = if slice.len() == ct {
                hashes[i]
            } else {
                let prev = if i == 0 { FNV_OFFSET } else { hashes[i - 1] };
                hash_chunk(prev, slice)
            };
            let cid = self.chunks.len();
            self.chunks.push(KvChunk {
                hash: h,
                tokens_len: slice.len(),
                refcount: 1,
                shared: false,
            });
            // Only full chunks are registered at admit time; suffix hashes are
            // registered when the prefill actually completes.
            chunk_ids.push(cid);
        }

        let slot = &mut self.slots[id];
        slot.state = SlotState::Waiting;
        slot.priority = priority;
        slot.tokens = tokens.to_vec();
        slot.pos = matched_tokens;
        slot.waiting_since = self.tick;
        slot.last_scheduled = 0;
        slot.steps_run = 0;
        slot.decode_steps = 0;
        slot.chunk_ids = chunk_ids;
        slot.shared_prefix_tokens = matched_tokens;
        self.stats.admitted += 1;
        Ok(id)
    }

    fn ensure_writable_chunk(&mut self, slot_id: usize, chunk_idx: usize) -> bool {
        let cid = self.slots[slot_id].chunk_ids[chunk_idx];
        if self.chunks[cid].refcount <= 1 {
            self.chunks[cid].shared = false;
            return false;
        }
        self.chunks[cid].refcount -= 1;
        self.chunks[cid].shared = self.chunks[cid].refcount > 1;
        let hash = self.chunks[cid].hash;
        let tokens_len = self.chunks[cid].tokens_len;
        let new_cid = self.chunks.len();
        self.chunks.push(KvChunk {
            hash,
            tokens_len,
            refcount: 1,
            shared: false,
        });
        self.slots[slot_id].chunk_ids[chunk_idx] = new_cid;
        self.stats.cow_splits += 1;
        true
    }

    /// Finish prefill for a slot: advance `pos` to the full prompt and register
    /// the suffix chunks in the prefix cache.
    pub fn finish_prefill(&mut self, slot_id: usize) -> Result<(), String> {
        let ct = self.config.prefix_chunk_tokens;
        let (pos, token_len, state) = {
            let s = self
                .slots
                .get(slot_id)
                .ok_or_else(|| format!("slot {slot_id} out of range"))?;
            (s.pos, s.tokens.len(), s.state)
        };
        if state == SlotState::Free {
            return Err(format!("slot {slot_id} is free"));
        }
        if pos > token_len {
            return Err(format!("slot {slot_id} pos {pos} > tokens {token_len}"));
        }
        let n_full = token_len / ct;
        for i in 0..n_full {
            let cid = self.slots[slot_id].chunk_ids[i];
            if self.chunks[cid].tokens_len == ct {
                let h = self.chunks[cid].hash;
                self.prefix_index.insert(h, cid);
            }
        }
        let slot = &mut self.slots[slot_id];
        slot.pos = token_len;
        slot.state = SlotState::Decode;
        Ok(())
    }

    /// Append one accepted decode token, writing its KV chunk with CoW split if
    /// the target chunk is currently shared with another slot.
    pub fn push_token(&mut self, slot_id: usize, token: i32) -> Result<(), String> {
        let ct = self.config.prefix_chunk_tokens;
        let pos = {
            let s = self
                .slots
                .get(slot_id)
                .ok_or_else(|| format!("slot {slot_id} out of range"))?;
            if s.state == SlotState::Free {
                return Err(format!("slot {slot_id} is free"));
            }
            s.pos
        };
        if pos >= self.config.context_len {
            return Err(format!(
                "slot {slot_id} context full at {} tokens",
                self.config.context_len
            ));
        }
        let idx = pos / ct;
        if idx >= self.slots[slot_id].chunk_ids.len() {
            let cid = self.chunks.len();
            self.chunks.push(KvChunk {
                hash: 0,
                tokens_len: 0,
                refcount: 1,
                shared: false,
            });
            self.slots[slot_id].chunk_ids.push(cid);
        }
        self.ensure_writable_chunk(slot_id, idx);
        let cid = self.slots[slot_id].chunk_ids[idx];
        self.chunks[cid].tokens_len += 1;
        self.slots[slot_id].tokens.push(token);
        self.slots[slot_id].pos += 1;
        self.slots[slot_id].decode_steps += 1;
        let new_pos = self.slots[slot_id].pos;
        if new_pos % ct == 0 {
            let prev = if idx == 0 {
                FNV_OFFSET
            } else {
                let pcid = self.slots[slot_id].chunk_ids[idx - 1];
                self.chunks[pcid].hash
            };
            let start = idx * ct;
            let h = hash_chunk(prev, &self.slots[slot_id].tokens[start..new_pos]);
            let cid = self.slots[slot_id].chunk_ids[idx];
            self.chunks[cid].hash = h;
            self.chunks[cid].tokens_len = ct;
            self.prefix_index.insert(h, cid);
        }
        Ok(())
    }

    /// Rewind a slot to `to_pos` (e.g. after rejected speculative tokens),
    /// dropping chunks above the new position. Rewriting into a shared prefix
    /// chunk triggers CoW on the next `push_token`.
    pub fn rewind(&mut self, slot_id: usize, to_pos: usize) -> Result<(), String> {
        let ct = self.config.prefix_chunk_tokens;
        let (pos, state) = {
            let s = self
                .slots
                .get(slot_id)
                .ok_or_else(|| format!("slot {slot_id} out of range"))?;
            (s.pos, s.state)
        };
        if state == SlotState::Free {
            return Err(format!("slot {slot_id} is free"));
        }
        if to_pos > pos {
            return Err(format!("rewind to {to_pos} > pos {pos}"));
        }
        let keep_chunks = (to_pos + ct - 1) / ct;
        let old_len = self.slots[slot_id].chunk_ids.len();
        for i in keep_chunks..old_len {
            let cid = self.slots[slot_id].chunk_ids[i];
            if self.chunks[cid].refcount > 0 {
                self.chunks[cid].refcount -= 1;
                self.chunks[cid].shared = self.chunks[cid].refcount > 1;
            }
        }
        self.slots[slot_id].chunk_ids.truncate(keep_chunks);
        self.slots[slot_id].tokens.truncate(to_pos);
        self.slots[slot_id].pos = to_pos;
        if to_pos % ct != 0 {
            let idx = to_pos / ct;
            // If the target chunk is shared, split before mutating its metadata
            // so the other slot's view of the chunk is untouched.
            self.ensure_writable_chunk(slot_id, idx);
            let cid = self.slots[slot_id].chunk_ids[idx];
            self.chunks[cid].tokens_len = to_pos - idx * ct;
        }
        Ok(())
    }

    /// Release a slot. Its chunks stay in the prefix cache (refcount 0) so a
    /// later session with the same prefix can reuse them.
    pub fn release(&mut self, slot_id: usize) -> Result<(), String> {
        let slot = self
            .slots
            .get_mut(slot_id)
            .ok_or_else(|| format!("slot {slot_id} out of range"))?;
        if slot.state == SlotState::Free {
            return Err(format!("slot {slot_id} already free"));
        }
        let ids = std::mem::take(&mut slot.chunk_ids);
        for cid in ids {
            if self.chunks[cid].refcount > 0 {
                self.chunks[cid].refcount -= 1;
                self.chunks[cid].shared = self.chunks[cid].refcount > 1;
            }
        }
        slot.tokens.clear();
        slot.pos = 0;
        slot.state = SlotState::Free;
        slot.shared_prefix_tokens = 0;
        slot.decode_steps = 0;
        self.stats.released += 1;
        Ok(())
    }

    /// Pick up to `max_batch` active slots for the next continuous-batching step.
    ///
    /// Interactive slots have base priority `interactive_base`. Background
    /// slots gain `aging_per_tick` per tick since they were last scheduled and,
    /// once they reach `starvation_threshold`, receive `starvation_bonus` so
    /// they are promoted above interactive work and cannot starve.
    pub fn schedule_step(&mut self, max_batch: usize) -> BatchSelection {
        self.tick += 1;
        let tick = self.tick;
        let limit = max_batch.min(self.config.max_slots);
        let mut cands: Vec<(u64, u64, usize, Priority, bool)> = Vec::new();
        for s in &self.slots {
            if s.state == SlotState::Free {
                continue;
            }
            let age = tick.saturating_sub(s.waiting_since);
            let mut score = match s.priority {
                Priority::Interactive => self.config.interactive_base,
                Priority::Background => 0,
            };
            score = score.saturating_add(age.saturating_mul(self.config.aging_per_tick));
            let promoted =
                s.priority == Priority::Background && age >= self.config.starvation_threshold;
            if promoted {
                score = score.saturating_add(self.config.starvation_bonus);
            }
            cands.push((score, s.waiting_since, s.id, s.priority, promoted));
        }
        cands.sort_by(|a, b| {
            b.0.cmp(&a.0)
                .then(a.1.cmp(&b.1))
                .then(a.2.cmp(&b.2))
        });
        let selected: Vec<_> = cands.into_iter().take(limit).collect();
        let mut slots = Vec::with_capacity(selected.len());
        let mut interactive = 0usize;
        let mut background = 0usize;
        let mut aged_promoted = 0usize;
        for (_, _, id, prio, promoted) in selected {
            let s = &mut self.slots[id];
            s.state = if s.pos < s.tokens.len() {
                SlotState::Prefill
            } else {
                SlotState::Decode
            };
            s.last_scheduled = tick;
            s.waiting_since = tick;
            s.steps_run += 1;
            slots.push(id);
            match prio {
                Priority::Interactive => interactive += 1,
                Priority::Background => background += 1,
            }
            if promoted {
                aged_promoted += 1;
                self.stats.aged_promotions += 1;
            }
        }
        self.stats.batch_steps += 1;
        self.stats.slot_steps += slots.len() as u64;
        BatchSelection {
            tick,
            slots,
            interactive,
            background,
            aged_promoted,
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp8_kv_bytes_match_spec_exactly() {
        assert_eq!(fp8_kv_bytes_per_session(8_192), 11_029_000);
        assert_eq!(fp8_kv_bytes_per_session(32_768), 35_408_392);
        assert_eq!(fp8_kv_bytes_per_session(131_072), 132_925_960);
        assert_eq!(fp8_kv_bytes_per_session(262_144), 262_949_384);
        assert_eq!(fp8_kv_bytes_per_session(1_048_576), 1_043_089_928);
        // Breakdown at 128K: 40 window rings + 3 ratio-2 + 1 ratio-1 + state + workspace.
        let ctx = 131_072u64;
        let window = 40 * 136 * 528;
        let csa = 3 * (ctx / 2 + 1) * 368;
        let hca = (ctx + 1) * 368;
        let ws = 8 * (ctx + 1) * 9;
        assert_eq!(
            fp8_kv_bytes_per_session(131_072),
            window + csa + hca + 28_672 + ws
        );
    }

    #[test]
    fn slot_pool_defaults_and_budget_accounting() {
        let p128 = SlotPool::for_context(131_072).unwrap();
        assert_eq!(p128.max_slots(), 16);
        assert_eq!(p128.kv_bytes_per_session(), 132_925_960);
        assert_eq!(p128.kv_bytes_total(), 16 * 132_925_960);

        let p256 = SlotPool::for_context(262_144).unwrap();
        assert_eq!(p256.max_slots(), 8);
        assert_eq!(p256.kv_bytes_total(), 8 * 262_949_384);

        // Configurable up to 64 slots.
        let cfg32 = SlotPoolConfig::for_context(131_072).with_max_slots(32);
        let p32 = SlotPool::new(cfg32).unwrap();
        assert_eq!(p32.max_slots(), 32);
        assert_eq!(p32.kv_bytes_total(), 32 * 132_925_960);

        let cfg64 = SlotPoolConfig::for_context(65_536).with_max_slots(64);
        let p64 = SlotPool::new(cfg64).unwrap();
        assert_eq!(p64.max_slots(), 64);
        assert_eq!(p64.kv_bytes_total(), 64 * 67_914_248);

        let too_many = SlotPoolConfig::for_context(131_072).with_max_slots(65);
        assert!(SlotPool::new(too_many).is_err());
        let zero = SlotPoolConfig::for_context(131_072).with_max_slots(0);
        assert!(SlotPool::new(zero).is_err());

        // Exact budget: equal succeeds, one byte short fails.
        let exact = 16 * fp8_kv_bytes_per_session(131_072);
        let ok = SlotPool::new(
            SlotPoolConfig::for_context(131_072)
                .with_max_slots(16)
                .with_kv_budget(exact),
        );
        assert!(ok.is_ok());
        let short = SlotPool::new(
            SlotPoolConfig::for_context(131_072)
                .with_max_slots(16)
                .with_kv_budget(exact - 1),
        );
        assert!(short.is_err());
    }

    #[test]
    fn wide_concurrency_fits_kv_budget() {
        const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
        // 64 concurrent sessions at 64K compressed FP8 KV ~= 3.96 GiB.
        let p64_64k = SlotPool::new(
            SlotPoolConfig::for_context(65_536).with_max_slots(64),
        )
        .unwrap();
        assert_eq!(p64_64k.max_slots(), 64);
        let gib_64_64k = p64_64k.kv_bytes_total() as f64 / GIB;
        assert!(
            gib_64_64k <= 4.1,
            "64 sessions @ 64K KV = {gib_64_64k:.3} GiB > 4.1 GiB"
        );

        // 32 concurrent sessions at 128K compressed FP8 KV ~= 3.96 GiB.
        let p32_128k = SlotPool::new(
            SlotPoolConfig::for_context(131_072).with_max_slots(32),
        )
        .unwrap();
        assert_eq!(p32_128k.max_slots(), 32);
        let gib_32_128k = p32_128k.kv_bytes_total() as f64 / GIB;
        assert!(
            gib_32_128k <= 4.1,
            "32 sessions @ 128K KV = {gib_32_128k:.3} GiB > 4.1 GiB"
        );

        // 64 sessions at 128K is also allowed (~7.92 GiB) within the 95 GiB card.
        let p64_128k = SlotPool::new(
            SlotPoolConfig::for_context(131_072).with_max_slots(64),
        )
        .unwrap();
        let gib_64_128k = p64_128k.kv_bytes_total() as f64 / GIB;
        assert!(gib_64_128k > 7.8 && gib_64_128k < 8.0);
        assert_eq!(MAX_SLOTS_LIMIT, 64);
        assert!(SlotPool::new(
            SlotPoolConfig::for_context(131_072).with_max_slots(65)
        )
        .is_err());
    }

    #[test]
    fn prefix_matching_and_cow_reuse_tracking() {
        let mut cfg = SlotPoolConfig::for_context(131_072).with_max_slots(4);
        cfg.prefix_chunk_tokens = 4;
        let mut pool = SlotPool::new(cfg).unwrap();

        let prompt: Vec<i32> = vec![10, 11, 12, 13, 14, 15, 16, 17];
        let a = pool.admit(&prompt, Priority::Interactive).unwrap();
        pool.finish_prefill(a).unwrap();
        assert_eq!(pool.slot(a).unwrap().pos, 8);
        assert_eq!(pool.match_prefix(&prompt).unwrap().tokens, 8);

        // Second session shares the 2 full chunks zero-copy.
        let b = pool.admit(&prompt, Priority::Interactive).unwrap();
        let sb = pool.slot(b).unwrap();
        assert_eq!(sb.shared_prefix_tokens, 8);
        assert_eq!(sb.pos, 8, "matched prefix skips re-prefill");
        assert_eq!(sb.chunk_ids.len(), 2);
        assert_eq!(pool.slot(a).unwrap().chunk_ids, sb.chunk_ids);
        assert_eq!(pool.stats().prefix_hits, 1);
        assert_eq!(pool.stats().adopted_chunks, 2);
        for cid in &sb.chunk_ids {
            assert_eq!(pool.chunk_refcount(*cid), Some(2));
            assert_eq!(pool.chunk_is_shared(*cid), Some(true));
        }

        // Rewind B into the second shared chunk and write a divergent token:
        // must CoW-split chunk 1 without touching A.
        pool.finish_prefill(b).unwrap();
        pool.rewind(b, 5).unwrap();
        assert_eq!(pool.slot(b).unwrap().pos, 5);
        assert_eq!(pool.slot(b).unwrap().tokens.len(), 5);
        pool.push_token(b, 99).unwrap();
        assert_eq!(pool.stats().cow_splits, 1);
        assert_eq!(pool.slot(b).unwrap().tokens, vec![10, 11, 12, 13, 14, 99]);
        assert_eq!(pool.slot(a).unwrap().tokens, prompt);
        assert_eq!(pool.slot(a).unwrap().pos, 8);
        let a_chunk1 = pool.slot(a).unwrap().chunk_ids[1];
        let b_chunk1 = pool.slot(b).unwrap().chunk_ids[1];
        assert_ne!(a_chunk1, b_chunk1);
        assert_eq!(pool.chunk_refcount(a_chunk1), Some(1));
        assert_eq!(pool.chunk_refcount(b_chunk1), Some(1));

        // Release A; its chunks remain cached with refcount 0 and are reusable.
        pool.release(a).unwrap();
        assert_eq!(pool.chunk_refcount(a_chunk1), Some(0));
        let c = pool.admit(&prompt, Priority::Background).unwrap();
        assert_eq!(pool.slot(c).unwrap().shared_prefix_tokens, 8);
        assert_eq!(pool.slot(c).unwrap().pos, 8);
        assert_eq!(pool.chunk_refcount(a_chunk1), Some(1));
        assert_eq!(pool.stats().prefix_hits, 2);
    }

    #[test]
    fn prefix_hash_detects_divergent_suffix_and_chunk_alignment() {
        let mut cfg = SlotPoolConfig::for_context(131_072).with_max_slots(4);
        cfg.prefix_chunk_tokens = 4;
        let mut pool = SlotPool::new(cfg).unwrap();
        let p1: Vec<i32> = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let p2: Vec<i32> = vec![1, 2, 3, 4, 9, 6, 7, 8];
        let a = pool.admit(&p1, Priority::Interactive).unwrap();
        pool.finish_prefill(a).unwrap();
        // p2 shares chunk 0 (4 tokens) but diverges at chunk 1.
        assert_eq!(pool.match_prefix(&p2).unwrap().tokens, 4);
        let b = pool.admit(&p2, Priority::Interactive).unwrap();
        assert_eq!(pool.slot(b).unwrap().shared_prefix_tokens, 4);
        assert_eq!(pool.slot(b).unwrap().pos, 4);
        // Partial prompt (not chunk-aligned) matches only full chunks.
        assert_eq!(pool.match_prefix(&[1, 2, 3, 4, 5, 6]).unwrap().tokens, 4);
        // Non-matching prompt has no prefix.
        assert!(pool.match_prefix(&[7, 7, 7, 7]).is_none());
    }

    #[test]
    fn sixteen_session_concurrent_scheduling_with_aging() {
        let mut cfg = SlotPoolConfig::for_context(131_072).with_max_slots(16);
        cfg.prefix_chunk_tokens = 8;
        cfg.starvation_threshold = 6;
        let mut pool = SlotPool::new(cfg).unwrap();
        assert_eq!(pool.max_slots(), 16);

        // 12 interactive + 4 background sessions.
        let mut ids = Vec::new();
        for s in 0..16usize {
            let prio = if s < 12 {
                Priority::Interactive
            } else {
                Priority::Background
            };
            let prompt: Vec<i32> = (0..16).map(|i| (i + s * 100) as i32).collect();
            let id = pool.admit(&prompt, prio).unwrap();
            ids.push(id);
        }
        assert_eq!(pool.active_count(), 16);

        let mut background_runs = 0usize;
        let mut interactive_runs = 0usize;
        let mut promotions = 0usize;
        let mut last_seen: Vec<u64> = vec![0; 16];
        let mut max_bg_gap = 0u64;

        for step in 0..120u64 {
            let sel = pool.schedule_step(4);
            assert!(sel.slots.len() <= 4);
            // No duplicate slots in a step.
            let mut uniq = sel.slots.clone();
            uniq.sort_unstable();
            uniq.dedup();
            assert_eq!(uniq.len(), sel.slots.len());
            assert_eq!(sel.interactive + sel.background, sel.slots.len());
            interactive_runs += sel.interactive;
            background_runs += sel.background;
            promotions += sel.aged_promoted;
            for &id in &sel.slots {
                let (state, prio) = {
                    let slot = pool.slot(id).unwrap();
                    assert!(slot.is_active());
                    (slot.state, slot.priority)
                };
                if state == SlotState::Prefill {
                    pool.finish_prefill(id).unwrap();
                } else {
                    let tok = (step as i32) + (id as i32) * 1000;
                    pool.push_token(id, tok).unwrap();
                }
                if prio == Priority::Background {
                    let gap = step - last_seen[id];
                    if gap > max_bg_gap && step > 0 {
                        max_bg_gap = gap;
                    }
                    last_seen[id] = step;
                }
            }
        }
        // Every session made progress; background was not starved despite 12
        // interactive sessions competing for 4 batch lanes.
        for &id in &ids {
            let s = pool.slot(id).unwrap();
            assert!(s.steps_run > 0, "slot {id} starved");
            assert!(s.pos > 16, "slot {id} did not decode");
        }
        assert!(background_runs > 0, "background never scheduled");
        assert!(promotions > 0, "anti-starvation aging never triggered");
        assert!(
            interactive_runs > background_runs,
            "interactive should dominate overall: {interactive_runs} vs {background_runs}"
        );
        assert!(
            max_bg_gap <= 12,
            "background gap {max_bg_gap} too large for threshold 6"
        );
        let stats = pool.stats();
        assert_eq!(stats.batch_steps, 120);
        assert!(stats.slot_steps <= 120 * 4);
        assert!(stats.aged_promotions > 0);
    }

    #[test]
    fn rewind_and_release_error_paths() {
        let mut cfg = SlotPoolConfig::for_context(131_072).with_max_slots(2);
        cfg.prefix_chunk_tokens = 4;
        let mut pool = SlotPool::new(cfg).unwrap();
        let a = pool.admit(&[1, 2, 3, 4], Priority::Interactive).unwrap();
        pool.finish_prefill(a).unwrap();
        assert!(pool.rewind(a, 5).is_err());
        pool.rewind(a, 2).unwrap();
        assert_eq!(pool.slot(a).unwrap().pos, 2);
        assert_eq!(pool.slot(a).unwrap().chunk_ids.len(), 1);
        pool.push_token(a, 77).unwrap();
        assert_eq!(pool.slot(a).unwrap().tokens, vec![1, 2, 77]);
        pool.release(a).unwrap();
        assert!(pool.release(a).is_err());
        assert!(pool.push_token(a, 1).is_err());
        // Only 2 slots: fill both then admission fails.
        let b = pool.admit(&[1, 2], Priority::Background).unwrap();
        let _c = pool.admit(&[3, 4], Priority::Background).unwrap();
        assert!(pool.admit(&[5, 6], Priority::Background).is_err());
        assert_eq!(pool.slot(b).unwrap().state, SlotState::Waiting);
    }
}
