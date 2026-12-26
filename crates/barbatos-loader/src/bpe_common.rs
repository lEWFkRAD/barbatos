//! Shared byte-level BPE primitives for `Qwen4Tokenizer` and `DeepSeek41Tokenizer`.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::ops::ControlFlow;

use regex::{Regex, RegexBuilder};

pub(crate) const MAX_VOCAB_ID: u32 = 1_000_000;

/// Room for the states a pre-tokenizer regex builds as it meets new characters, per search
/// direction and per thread that searches at the same time.
///
/// The regex crate allows 2 MB. Text in many scripts needs more, and once the crate has thrown its
/// states away a few times it falls back to an engine about 200 times slower. The number
/// of states is finite: random text over all of Unicode stops adding any before 10 MB, for the
/// largest pattern here. Memory is only taken for states that text actually needs, so English,
/// code and JSON stay under 1 MB.
const PRETOKENIZER_CACHE_BYTES: usize = 16 << 20;

/// Compile a pre-tokenizer pattern with enough cache for text in any mix of scripts.
pub(crate) fn pretokenizer_regex(pattern: &str) -> Result<Regex, regex::Error> {
    RegexBuilder::new(pattern)
        .dfa_size_limit(PRETOKENIZER_CACHE_BYTES)
        .build()
}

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
            let step = text[pos..]
                .chars()
                .next()
                .map(|c| c.len_utf8())
                .unwrap_or(1);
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

#[cfg(test)]
pub(crate) mod test_support {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;

    use super::*;

    thread_local! {
        static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
    }

    /// The system allocator, counting allocations per thread so parallel tests do not mix.
    struct Counting;

    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let _ = ALLOCATIONS.try_with(|n| n.set(n.get() + 1));
            unsafe { System.alloc(layout) }
        }
        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { System.dealloc(ptr, layout) }
        }
    }

    #[global_allocator]
    static COUNTING: Counting = Counting;

    /// Characters from the whole Basic Multilingual Plane in random company, 400 KB.
    fn every_script() -> String {
        let mut seed = 20_264u64;
        let mut next = move |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) % n
        };
        let between = ["", " ", "\n", "'s", "a", "A", "7", "  ", "/"];
        let mut text = String::new();
        while text.len() < 400_000 {
            for _ in 0..=next(5) {
                text.extend(char::from_u32(next(0x1_0000) as u32));
            }
            text.push_str(between[next(9) as usize]);
        }
        text
    }

    /// A regex that kept all its states has nothing to allocate when it reads the same text again.
    /// One whose cache overflowed builds them anew, which is also what makes it give up.
    pub(crate) fn assert_keeps_every_state(pre_regex: &Regex) {
        let text = every_script();
        for_each_pretokenized_chunk(pre_regex, &text, |_| {});
        let before = ALLOCATIONS.with(Cell::get);
        for_each_pretokenized_chunk(pre_regex, &text, |_| {});
        let rebuilt = ALLOCATIONS.with(Cell::get) - before;
        assert_eq!(rebuilt, 0, "the pre-tokenizer regex ran out of cache");
    }
}
