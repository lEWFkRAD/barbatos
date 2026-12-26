//! Byte-level BPE merging on token ids.
//!
//! A merge rule joins two vocabulary pieces into a third, so a rule can be stored as
//! `(left id, right id) -> (rank, joined id)`. Encoding then needs one small lookup per pair and
//! builds no strings. The result is the same as merging by text: lowest rank first, leftmost on a tie.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::hash::{BuildHasherDefault, Hasher};

/// Short, unkeyed hash. The tables are filled once from the tokenizer file and only read afterwards,
/// so a request can not add entries that collide.
#[derive(Default)]
pub(crate) struct FoldHasher(u64);

impl Hasher for FoldHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for part in bytes.chunks(8) {
            let mut word = [0u8; 8];
            word[..part.len()].copy_from_slice(part);
            self.write_u64(u64::from_le_bytes(word));
        }
    }

    fn write_usize(&mut self, v: usize) {
        self.write_u64(v as u64);
    }

    fn write_u64(&mut self, v: u64) {
        let wide = u128::from(self.0 ^ v ^ 0x9E37_79B9_7F4A_7C15) * 0xD6E8_FEB8_6659_FD93_u128;
        self.0 = (wide as u64) ^ ((wide >> 64) as u64);
    }
}

pub(crate) type FoldMap<K, V> = HashMap<K, V, BuildHasherDefault<FoldHasher>>;

/// Pieces up to this many bytes are merged in place by scanning for the lowest rank. That is
/// quicker than a heap at this size, and nearly every piece of normal text is shorter.
const SHORT: usize = 48;

/// Ids from here up stand for a single byte without a vocabulary entry. They can take part in
/// merges but are never emitted. Real ids are far below (`MAX_VOCAB_ID`).
const UNLISTED: u32 = 1 << 31;

/// No neighbour, at either end of the list in `merge_long`.
const END: u32 = u32::MAX;

#[derive(Clone, Copy)]
struct Merge {
    rank: u32,
    id: u32,
}

const NO_MERGE: Merge = Merge {
    rank: u32::MAX,
    id: 0,
};

impl Merge {
    /// Queue entry that sorts by rank, then by position. None when there is nothing to merge.
    fn queued_at(self, at: u32) -> Option<u64> {
        (self.rank != NO_MERGE.rank).then_some((u64::from(self.rank) << 32) | u64::from(at))
    }
}

/// One piece in the linked list of `merge_long`. `merge` joins it with the next one.
#[derive(Clone, Copy)]
struct Node {
    id: u32,
    prev: u32,
    next: u32,
    merge: Merge,
}

pub(crate) struct IdPairBpe {
    /// raw bytes of a piece -> token id
    pieces: FoldMap<Box<[u8]>, u32>,
    merges: FoldMap<u64, Merge>,
    byte_ids: [u32; 256],
}

fn pair_key(left: u32, right: u32) -> u64 {
    (u64::from(left) << 32) | u64::from(right)
}

impl IdPairBpe {
    /// `pieces` maps the raw bytes of every vocabulary piece to its id. No two pieces may share an id.
    pub(crate) fn new(pieces: FoldMap<Box<[u8]>, u32>, merge_count: usize) -> Self {
        let byte_ids = std::array::from_fn(|b| {
            let listed = pieces.get([b as u8].as_slice()).copied();
            listed.unwrap_or(UNLISTED | b as u32)
        });
        Self {
            pieces,
            merges: FoldMap::with_capacity_and_hasher(merge_count, Default::default()),
            byte_ids,
        }
    }

    /// Add the rule that joins `joined[..split]` and `joined[split..]`. A rule whose parts or
    /// result are not in the vocabulary can never apply and is left out. A repeated rule takes the
    /// later rank.
    pub(crate) fn add_merge(&mut self, rank: u32, joined: &[u8], split: usize) {
        let id_of = |piece: &[u8]| match piece {
            [b] => Some(self.byte_ids[*b as usize]),
            _ => self.pieces.get(piece).copied(),
        };
        let (left, right) = joined.split_at(split);
        if let (Some(left), Some(right), Some(&id)) =
            (id_of(left), id_of(right), self.pieces.get(joined))
        {
            self.merges
                .insert(pair_key(left, right), Merge { rank, id });
        }
    }

    #[inline]
    fn merge_of(&self, left: u32, right: u32) -> Merge {
        self.merges
            .get(&pair_key(left, right))
            .copied()
            .unwrap_or(NO_MERGE)
    }

    /// Append the token ids of one pre-tokenized piece.
    pub(crate) fn piece_keys(&self) -> impl Iterator<Item = &[u8]> + '_ {
        self.pieces.keys().map(|k| &k[..])
    }

    pub(crate) fn encode_piece(&self, piece: &[u8], out: &mut Vec<u32>) {
        if let Some(&id) = self.pieces.get(piece) {
            out.push(id);
        } else if piece.len() <= SHORT {
            self.merge_short(piece, out);
        } else {
            self.merge_long(piece, out);
        }
    }

    fn merge_short(&self, piece: &[u8], out: &mut Vec<u32>) {
        let mut n = piece.len();
        let mut ids = [0u32; SHORT];
        // `merges[i]` joins `ids[i]` and `ids[i + 1]`; the last one is always `NO_MERGE`.
        let mut merges = [NO_MERGE; SHORT];
        for (id, &b) in ids.iter_mut().zip(piece) {
            *id = self.byte_ids[b as usize];
        }
        for i in 1..n {
            merges[i - 1] = self.merge_of(ids[i - 1], ids[i]);
        }
        loop {
            let mut at = 0;
            let mut best = NO_MERGE;
            for (i, m) in merges[..n].iter().enumerate() {
                if m.rank < best.rank {
                    best = *m;
                    at = i;
                }
            }
            if best.rank == NO_MERGE.rank {
                break;
            }
            ids[at] = best.id;
            ids.copy_within(at + 2..n, at + 1);
            merges.copy_within(at + 1..n, at);
            n -= 1;
            if at + 1 < n {
                merges[at] = self.merge_of(ids[at], ids[at + 1]);
            }
            if at > 0 {
                merges[at - 1] = self.merge_of(ids[at - 1], ids[at]);
            }
        }
        out.extend(ids[..n].iter().filter(|&&id| id < UNLISTED));
    }

    /// Every pair waits in order of (rank, position). The pairs of single bytes are sorted once; only
    /// pairs that a merge creates go through the heap, which keeps it small on very long pieces.
    fn merge_long(&self, piece: &[u8], out: &mut Vec<u32>) {
        let mut nodes: Vec<Node> = piece
            .iter()
            .enumerate()
            .map(|(i, &b)| Node {
                id: self.byte_ids[b as usize],
                prev: (i as u32).wrapping_sub(1),
                next: i as u32 + 1,
                merge: NO_MERGE,
            })
            .collect();
        let last = nodes.len() - 1;
        nodes[last].next = END;

        let mut first = Vec::with_capacity(nodes.len());
        for i in 0..last {
            nodes[i].merge = self.merge_of(nodes[i].id, nodes[i + 1].id);
            first.extend(nodes[i].merge.queued_at(i as u32));
        }
        first.sort_unstable();
        let mut first = first.into_iter().peekable();
        let mut created: BinaryHeap<Reverse<u64>> = BinaryHeap::new();
        loop {
            let from_first = match (first.peek(), created.peek()) {
                (Some(a), Some(Reverse(b))) => a < b,
                (a, _) => a.is_some(),
            };
            let next = if from_first {
                first.next()
            } else {
                created.pop().map(|e| e.0)
            };
            let Some(entry) = next else { break };
            let (rank, at) = ((entry >> 32) as u32, entry as u32);
            let left = nodes[at as usize];
            // An entry is stale when its pair has changed since. A rank belongs to one pair only,
            // and a node that was merged away has no rank.
            if left.merge.rank != rank {
                continue;
            }
            let id = left.merge.id;
            nodes[left.next as usize].merge = NO_MERGE;
            let after = nodes[left.next as usize].next;
            let mut merge = NO_MERGE;
            if after != END {
                nodes[after as usize].prev = at;
                merge = self.merge_of(id, nodes[after as usize].id);
                created.extend(merge.queued_at(at).map(Reverse));
            }
            nodes[at as usize] = Node {
                id,
                prev: left.prev,
                next: after,
                merge,
            };
            if left.prev != END {
                let before = &mut nodes[left.prev as usize];
                before.merge = self.merge_of(before.id, id);
                created.extend(before.merge.queued_at(left.prev).map(Reverse));
            }
        }

        let mut at = 0;
        while at != END {
            let node = &nodes[at as usize];
            if node.id < UNLISTED {
                out.push(node.id);
            }
            at = node.next;
        }
    }
}
