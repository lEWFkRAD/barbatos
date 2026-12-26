//! Early stop for encoding a prompt that cannot fit, or that nobody waits for any more.

use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};

/// Pieces shorter than this are simply encoded; it takes a few tens of milliseconds at most.
pub(crate) const LONG_PIECE_BYTES: usize = 64 * 1024;
/// Bytes looked at per position by [`MinTokens`] before it assumes the longest token there is.
const MAX_LOOKAHEAD: usize = 16;

static NEVER_CANCELLED: AtomicBool = AtomicBool::new(false);

/// When to give up on an encode.
#[derive(Clone, Copy)]
pub struct EncodeLimit<'a> {
    /// Stop once the text is certain to need at least this many tokens.
    pub max_tokens: usize,
    /// Set by another thread when the result is no longer wanted.
    pub cancelled: &'a AtomicBool,
}

impl EncodeLimit<'static> {
    pub const NONE: Self = Self::tokens(usize::MAX);

    /// A length limit that nothing can cancel.
    pub const fn tokens(max_tokens: usize) -> Self {
        Self {
            max_tokens,
            cancelled: &NEVER_CANCELLED,
        }
    }
}

impl EncodeLimit<'_> {
    #[inline]
    pub(crate) fn check(&self, at_least: usize) -> Result<(), EncodeStop> {
        if at_least >= self.max_tokens {
            return Err(EncodeStop::TooLong { at_least });
        }
        if self.cancelled.load(Ordering::Relaxed) {
            return Err(EncodeStop::Cancelled);
        }
        Ok(())
    }
}

/// Why an encode stopped before the end of its text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncodeStop {
    /// The text needs at least this many tokens, which reaches the limit.
    TooLong {
        at_least: usize,
    },
    Cancelled,
}

impl fmt::Display for EncodeStop {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooLong { at_least } => write!(f, "text needs at least {at_least} tokens"),
            Self::Cancelled => f.write_str("encoding was cancelled"),
        }
    }
}

impl std::error::Error for EncodeStop {}

/// Finds the fewest vocabulary tokens that can cover a text, without running the merges.
///
/// Whatever the merges do, their result is a row of vocabulary tokens, so it can never be
/// shorter than this. The count may be lower than the real one, never higher.
pub(crate) struct MinTokens {
    /// Every token as raw bytes, sorted.
    tokens: Vec<Box<[u8]>>,
    /// `tokens[first[b]..first[b + 1]]` are the tokens that start with byte `b`.
    first: Vec<usize>,
    longest: usize,
    /// False when some byte has no token. The encoder drops such bytes, so nothing can be said.
    complete: bool,
}

impl MinTokens {
    pub(crate) fn new<'v>(
        vocab: impl Iterator<Item = &'v String>,
        byte_encoder: &[char; 256],
    ) -> Self {
        let byte_of: HashMap<char, u8> =
            (0u8..=255).map(|b| (byte_encoder[b as usize], b)).collect();
        // An entry with any other character can never match encoded text.
        let mut tokens: Vec<Box<[u8]>> = vocab
            .filter_map(|t| {
                t.chars()
                    .map(|c| byte_of.get(&c).copied())
                    .collect::<Option<Vec<u8>>>()
            })
            .filter(|t| !t.is_empty())
            .map(Vec::into_boxed_slice)
            .collect();
        tokens.sort_unstable();
        let first: Vec<usize> = (0..=256usize)
            .map(|b| tokens.partition_point(|t| usize::from(t[0]) < b))
            .collect();
        let complete = (0..256).all(|b| tokens.get(first[b]).is_some_and(|t| **t == [b as u8]));
        let longest = tokens.iter().map(|t| t.len()).max().unwrap_or(0);
        Self {
            tokens,
            first,
            longest,
            complete,
        }
    }

    /// Upper bound on the length of a token that starts at the front of `text`.
    fn longest_at(&self, text: &[u8]) -> usize {
        let b = usize::from(text[0]);
        let mut range = &self.tokens[self.first[b]..self.first[b + 1]];
        let mut best = 1;
        for (depth, &byte) in text.iter().enumerate().skip(1) {
            if depth == MAX_LOOKAHEAD {
                return self.longest;
            }
            // The shorter tokens sort first; the rest are ordered by the byte at `depth`.
            let lo = range.partition_point(|t| t.get(depth).is_none_or(|&x| x < byte));
            let hi = lo + range[lo..].partition_point(|t| t[depth] == byte);
            range = &range[lo..hi];
            match range.first() {
                None => break,
                Some(t) if t.len() == depth + 1 => best = depth + 1,
                Some(_) => {}
            }
        }
        best
    }

    /// The fewest tokens that can cover `text`, counted up to `enough`.
    ///
    /// `reach` is the furthest byte that `count` tokens can cover. One more token starts at or
    /// before `reach`, so the furthest end over those starts is the next `reach`.
    pub(crate) fn at_least(&self, text: &[u8], enough: usize, cancelled: &AtomicBool) -> usize {
        if !self.complete || text.is_empty() {
            return 0;
        }
        let (mut count, mut seen, mut reach) = (0, 0, 0);
        while count < enough && reach < text.len() {
            if count % 1024 == 0 && cancelled.load(Ordering::Relaxed) {
                break;
            }
            let mut next = reach;
            // From the far end back, until no earlier start can do better.
            for start in (seen..=reach).rev() {
                if start + self.longest <= next {
                    break;
                }
                next = next.max(start + self.longest_at(&text[start..]));
            }
            seen = reach + 1;
            reach = next;
            count += 1;
        }
        count
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bpe_common::gpt2_bytes_to_unicode;

    fn min_tokens(words: &[&str], drop: Option<u8>) -> MinTokens {
        let (enc, _) = gpt2_bytes_to_unicode();
        let mapped = |w: &[u8]| -> String { w.iter().map(|&b| enc[b as usize]).collect() };
        let mut vocab: Vec<String> = (0..=255u8)
            .filter(|b| Some(*b) != drop)
            .map(|b| mapped(&[b]))
            .collect();
        vocab.extend(words.iter().map(|w| mapped(w.as_bytes())));
        MinTokens::new(vocab.iter(), &enc)
    }

    /// Fewest tokens by trying every split.
    fn exact(words: &[&str], text: &str) -> usize {
        let t = text.as_bytes();
        let mut need = vec![usize::MAX; t.len() + 1];
        need[0] = 0;
        for i in 0..t.len() {
            need[i + 1] = need[i + 1].min(need[i] + 1);
            for w in words {
                if t[i..].starts_with(w.as_bytes()) {
                    let end = i + w.len();
                    need[end] = need[end].min(need[i] + 1);
                }
            }
        }
        need[t.len()]
    }

    #[test]
    fn never_counts_more_tokens_than_the_best_split() {
        let long = "ab".repeat(20);
        let words = ["ab", "abc", "bca", "cab", "aaaa", " a", "é", "cc", &long];
        let m = min_tokens(&words, None);
        let live = AtomicBool::new(false);
        let mut seed = 7u64;
        let mut counted = 0;
        for round in 0..2_000 {
            let mut text = String::new();
            for _ in 0..1 + round % 60 {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                text.push_str(["a", "b", "c", " ", "é", "ab", "abab"][(seed >> 33) as usize % 7]);
            }
            let bound = m.at_least(text.as_bytes(), usize::MAX, &live);
            let best = exact(&words, &text);
            assert!(bound <= best, "{bound} > {best} for {text:?}");
            assert!(bound > 0);
            counted += usize::from(bound == best);
        }
        assert!(
            counted > 500,
            "the bound should often be exact, was {counted} times"
        );
        let run = "ab".repeat(4_000);
        assert!(m.at_least(run.as_bytes(), usize::MAX, &live) <= exact(&words, &run));
    }

    #[test]
    fn stops_counting_at_enough_and_when_cancelled() {
        let m = min_tokens(&[], None);
        let text = vec![b'x'; 100_000];
        assert_eq!(m.at_least(&text, 10, &AtomicBool::new(false)), 10);
        assert_eq!(
            m.at_least(&text, usize::MAX, &AtomicBool::new(false)),
            100_000
        );
        assert_eq!(m.at_least(&text, usize::MAX, &AtomicBool::new(true)), 0);
    }

    #[test]
    fn says_nothing_when_a_byte_has_no_token() {
        let m = min_tokens(&["ab"], Some(b'q'));
        assert_eq!(
            m.at_least(b"abababab", usize::MAX, &AtomicBool::new(false)),
            0
        );
    }
}
