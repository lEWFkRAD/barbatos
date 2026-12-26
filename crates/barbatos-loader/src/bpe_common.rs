//! Shared byte-level BPE primitives for `Qwen4Tokenizer` and `DeepSeek41Tokenizer`.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::ops::ControlFlow;

use regex::Regex;

pub(crate) const MAX_VOCAB_ID: u32 = 1_000_000;

/// Standard GPT-2 byte <-> printable Unicode bijection used by byte-level BPE vocabularies.
pub(crate) fn gpt2_bytes_to_unicode() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u32> = Vec::with_capacity(256);
    for b in 33u32..=126 {
        bs.push(b);
    }
    for b in 161u32..=172 {
        bs.push(b);
    }
    for b in 174u32..=255 {
        bs.push(b);
    }
    let mut cs = bs.clone();
    let mut n = 0u32;
    for b in 0u32..=255 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut enc = ['\0'; 256];
    let mut dec = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs) {
        let ch = char::from_u32(c).unwrap();
        enc[b as usize] = ch;
        dec.insert(ch, b as u8);
    }
    (enc, dec)
}

/// O(n log n) greedy lowest-rank, leftmost-tie BPE merge over initial byte/char spans
/// `(start[i], end[i])`.
///
/// `lookup_pair((l_start, l_end), (r_start, r_end))` must return the merge rank or `usize::MAX`
/// when the adjacent pair is not mergeable. `emit(span_start, span_end)` is called in left-to-right
/// order for every surviving merged span.
pub(crate) fn bpe_merge_spans(
    start: &[usize],
    end: &mut [usize],
    lookup_pair: impl FnMut((usize, usize), (usize, usize)) -> usize,
    emit: impl FnMut(usize, usize),
) {
    bpe_merge_spans_until(start, end, lookup_pair, emit, || false);
}

/// [`bpe_merge_spans`] that returns without calling `emit` once `stop` says so.
pub(crate) fn bpe_merge_spans_until(
    start: &[usize],
    end: &mut [usize],
    mut lookup_pair: impl FnMut((usize, usize), (usize, usize)) -> usize,
    mut emit: impl FnMut(usize, usize),
    stop: impl Fn() -> bool,
) {
    let n = start.len();
    debug_assert_eq!(n, end.len());
    if n == 0 {
        return;
    }
    if n == 1 {
        emit(start[0], end[0]);
        return;
    }

    let mut prev = vec![usize::MAX; n];
    let mut next = vec![usize::MAX; n];
    let mut alive = vec![true; n];
    let mut pair_rank = vec![usize::MAX; n];
    for i in 0..n {
        if i > 0 {
            prev[i] = i - 1;
        }
        if i + 1 < n {
            next[i] = i + 1;
        }
    }

    let mut heap: BinaryHeap<Reverse<(usize, usize, usize)>> = BinaryHeap::with_capacity(n);
    for i in 0..(n - 1) {
        if stop() {
            return;
        }
        let r = lookup_pair((start[i], end[i]), (start[i + 1], end[i + 1]));
        if r != usize::MAX {
            pair_rank[i] = r;
            heap.push(Reverse((r, i, end[i + 1] - start[i])));
        }
    }

    while let Some(Reverse((rank, left, span_len))) = heap.pop() {
        if stop() {
            return;
        }
        if !alive[left] || pair_rank[left] != rank {
            continue;
        }
        let right = next[left];
        if right == usize::MAX || !alive[right] || (end[right] - start[left]) != span_len {
            continue;
        }

        // Merge `left` and `right` in O(1).
        end[left] = end[right];
        alive[right] = false;
        let after = next[right];
        next[left] = after;
        if after != usize::MAX {
            prev[after] = left;
        }

        // Update rank of `(left, after)`.
        if after != usize::MAX {
            let r = lookup_pair((start[left], end[left]), (start[after], end[after]));
            pair_rank[left] = r;
            if r != usize::MAX {
                heap.push(Reverse((r, left, end[after] - start[left])));
            }
        } else {
            pair_rank[left] = usize::MAX;
        }

        // Update rank of `(before, left)`.
        let before = prev[left];
        if before != usize::MAX {
            let r = lookup_pair((start[before], end[before]), (start[left], end[left]));
            pair_rank[before] = r;
            if r != usize::MAX {
                heap.push(Reverse((r, before, end[left] - start[before])));
            }
        }
    }

    let mut cur = 0usize;
    while cur != usize::MAX {
        emit(start[cur], end[cur]);
        cur = next[cur];
    }
}

/// Pre-tokenize `text` using `pre_regex` with exact `\s+(?!\S)` lookahead emulation:
/// when a non-newline whitespace run is immediately followed by a non-whitespace character,
/// the final whitespace char is left unconsumed so the next match attaches it to the following word.
pub(crate) fn for_each_pretokenized_chunk<'a>(
    pre_regex: &Regex,
    text: &'a str,
    mut on_chunk: impl FnMut(&'a str),
) {
    let _ = try_for_each_pretokenized_chunk(pre_regex, text, |piece| {
        on_chunk(piece);
        ControlFlow::<()>::Continue(())
    });
}

/// [`for_each_pretokenized_chunk`] that reads no further once `on_chunk` returns `Break`.
pub(crate) fn try_for_each_pretokenized_chunk<'a, B>(
    pre_regex: &Regex,
    text: &'a str,
    mut on_chunk: impl FnMut(&'a str) -> ControlFlow<B>,
) -> ControlFlow<B> {
    let mut pos = 0usize;
    while pos < text.len() {
        let Some(m) = pre_regex.find_at(text, pos) else {
            break;
        };
        let m_start = m.start();
        let m_end = m.end();
        if m_start > pos {
            on_chunk(&text[pos..m_start])?;
        }
        let s = &text[m_start..m_end];
        let chunk_end = if !s.contains('\n')
            && !s.contains('\r')
            && s.chars().all(char::is_whitespace)
            && m_end < text.len()
            && !text[m_end..].starts_with(char::is_whitespace)
        {
            let last_char_len = s.chars().next_back().map(|c| c.len_utf8()).unwrap_or(0);
            if last_char_len > 0 && last_char_len < s.len() {
                m_end - last_char_len
            } else {
                m_end
            }
        } else {
            m_end
        };
        on_chunk(&text[m_start..chunk_end])?;
        pos = if chunk_end > pos {
            chunk_end
        } else {
            let step = text[pos..].chars().next().map(|c| c.len_utf8()).unwrap_or(1);
            pos + step
        };
    }
    ControlFlow::Continue(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_stops_in_the_middle_and_emits_nothing() {
        let start: Vec<usize> = (0..10_000).collect();
        // Stop while the pairs are first looked up, and again later among the merges.
        for allowed in [100, 12_000] {
            let mut end: Vec<usize> = (1..=10_000).collect();
            let lookups = std::cell::Cell::new(0);
            let mut emitted = 0;
            let rank = |_, _| {
                lookups.set(lookups.get() + 1);
                1
            };
            let stop = || lookups.get() >= allowed;
            bpe_merge_spans_until(&start, &mut end, rank, |_, _| emitted += 1, stop);
            assert!(lookups.get() <= allowed + 1, "{} lookups", lookups.get());
            assert_eq!(emitted, 0);
        }
    }

    #[test]
    fn pretokenizer_reads_no_further_after_break() {
        let re = Regex::new(r"\w+|\s+").unwrap();
        let mut seen = Vec::new();
        let flow = try_for_each_pretokenized_chunk(&re, "one two three", |piece| {
            seen.push(piece);
            if piece == "two" {
                ControlFlow::Break("stopped")
            } else {
                ControlFlow::Continue(())
            }
        });
        assert_eq!(flow, ControlFlow::Break("stopped"));
        assert_eq!(seen, ["one", " ", "two"]);
    }
}
