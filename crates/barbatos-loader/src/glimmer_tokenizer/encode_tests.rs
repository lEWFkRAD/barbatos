//! The encoder against the one it replaced, which looked up every pair by text.

use super::*;
use crate::bpe_common::bpe_merge_spans;
use serde_json::json;

const REAL_TOKENIZER: &str = "/data/models/Muse-Glimmer-1.5-30B-NVFP4/tokenizer.json";

/// The former encoder, kept as the reference.
struct TextEncoder {
    vocab: HashMap<String, u32>,
    merges: HashMap<String, usize>,
    byte_encoder: [char; 256],
    special_tokens: Vec<(String, u32)>,
    pre_regex: Regex,
}

impl TextEncoder {
    fn new(json: &str, pre_regex: &Regex) -> Self {
        let root: Value = serde_json::from_str(json).unwrap();
        let mut vocab = HashMap::new();
        for (piece, id) in root["model"]["vocab"].as_object().unwrap() {
            vocab.insert(piece.clone(), id.as_u64().unwrap() as u32);
        }
        let mut merges = HashMap::new();
        for (rank, m) in root["model"]["merges"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
        {
            let (a, b) = match m.as_array() {
                Some(pair) => (pair[0].as_str().unwrap(), pair[1].as_str().unwrap()),
                None => m.as_str().unwrap().split_once(' ').unwrap(),
            };
            merges.insert(format!("{a}\0{b}"), rank);
        }
        let mut special_tokens = Vec::new();
        for a in root["added_tokens"].as_array().unwrap() {
            if a["special"].as_bool().unwrap_or(true) {
                let id = a["id"].as_u64().unwrap() as u32;
                special_tokens.push((a["content"].as_str().unwrap().to_string(), id));
            }
        }
        special_tokens.sort_by_key(|t| std::cmp::Reverse(t.0.len()));
        Self {
            vocab,
            merges,
            byte_encoder: gpt2_bytes_to_unicode().0,
            special_tokens,
            pre_regex: pre_regex.clone(),
        }
    }

    fn encode_piece(&self, piece: &str, out: &mut Vec<u32>) {
        let mapped: String = piece
            .bytes()
            .map(|b| self.byte_encoder[b as usize])
            .collect();
        if let Some(&id) = self.vocab.get(&mapped) {
            out.push(id);
            return;
        }
        let starts: Vec<usize> = mapped.char_indices().map(|(i, _)| i).collect();
        let mut ends: Vec<usize> = mapped
            .char_indices()
            .map(|(i, c)| i + c.len_utf8())
            .collect();
        bpe_merge_spans(
            &starts,
            &mut ends,
            |(ls, le), (rs, re)| match self.merges.get(&format!(
                "{}\0{}",
                &mapped[ls..le],
                &mapped[rs..re]
            )) {
                Some(&rank) if self.vocab.contains_key(&mapped[ls..re]) => rank,
                _ => usize::MAX,
            },
            |s, e| match self.vocab.get(&mapped[s..e]) {
                Some(&id) => out.push(id),
                None => {
                    let singles = mapped[s..e].chars();
                    out.extend(singles.filter_map(|c| self.vocab.get(&c.to_string())));
                }
            },
        );
    }

    fn encode_ordinary(&self, text: &str, out: &mut Vec<u32>) {
        for_each_pretokenized_chunk(&self.pre_regex, text, |p| self.encode_piece(p, out));
    }

    fn encode(&self, text: &str, allow_special: bool) -> Vec<u32> {
        let mut out = Vec::new();
        let (mut pos, mut ordinary_start) = (0, 0);
        while allow_special && pos < text.len() {
            let rest = &text[pos..];
            let special = self
                .special_tokens
                .iter()
                .find(|(t, _)| rest.starts_with("<|") && rest.starts_with(t.as_str()));
            if let Some((token, id)) = special {
                self.encode_ordinary(&text[ordinary_start..pos], &mut out);
                out.push(*id);
                pos += token.len();
                ordinary_start = pos;
            } else {
                pos += rest.chars().next().unwrap().len_utf8();
            }
        }
        self.encode_ordinary(&text[ordinary_start..], &mut out);
        out
    }
}

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as usize % n
    }

    fn pick<'a, T>(&mut self, from: &'a [T]) -> &'a T {
        &from[self.below(from.len())]
    }

    fn char_from(&mut self, first: u32, count: usize) -> char {
        char::from_u32(first + self.below(count) as u32).unwrap_or('\u{fffd}')
    }
}

/// Compares both encoders and counts the tokens compared.
struct Compare {
    new: GlimmerTokenizer,
    old: TextEncoder,
    tokens: usize,
}

impl Compare {
    fn new(json: &str) -> Self {
        let new = GlimmerTokenizer::from_tokenizer_json(json).unwrap();
        let old = TextEncoder::new(json, &new.pre_regex);
        Self {
            new,
            old,
            tokens: 0,
        }
    }

    fn check(&mut self, text: &str) -> Vec<u32> {
        let mut last = Vec::new();
        for allow_special in [false, true] {
            last = self.new.encode(text, allow_special);
            let want = self.old.encode(text, allow_special);
            if last != want {
                let at = last.iter().zip(&want).take_while(|(a, b)| a == b).count();
                let start: String = text.chars().take(80).collect();
                panic!("ids differ at token {at} of {}: {start:?}", want.len());
            }
            self.tokens += last.len();
        }
        last
    }

    fn check_round_trip(&mut self, text: &str) {
        let ids = self.check(text);
        assert!(
            self.new.decode(&ids, false) == text,
            "text changed in the round trip"
        );
    }
}

/// A vocabulary over a few letters with everything a merge list can do wrong: ranks in any order,
/// rules whose parts or result are missing, rules given twice, bytes without an entry.
fn odd_tokenizer(r: &mut Rng) -> String {
    let letters = ["a", "b", "c", "d", "\u{120}", "\u{c3}", "\u{a9}"];
    let mut pieces: Vec<String> = letters.iter().map(|s| s.to_string()).collect();
    let mut merges = Vec::new();
    for _ in 0..r.below(60) {
        let (a, b) = (r.pick(&pieces).clone(), r.pick(&pieces).clone());
        let joined = format!("{a}{b}");
        merges.push([a, b]);
        if r.below(8) > 0 && !pieces.contains(&joined) {
            pieces.push(joined);
        }
    }
    merges.push(["zz".into(), "a".into()]);
    for i in (1..merges.len()).rev() {
        merges.swap(i, r.below(i + 1));
    }
    let again = r.pick(&merges).clone();
    merges.push(again);
    // Letters whose own entry is gone can still be part of a longer piece.
    let gone = r.below(4);
    let mut ids: Vec<usize> = (0..pieces.len()).collect();
    for i in (1..ids.len()).rev() {
        ids.swap(i, r.below(i + 1));
    }
    let vocab: Map<String, Value> = pieces
        .into_iter()
        .zip(ids)
        .skip(gone)
        .map(|(p, id)| (p, json!(id)))
        .collect();
    let special = |id: u32, content: &str| json!({"id": id, "content": content, "special": true});
    json!({
        "model": {"type": "BPE", "vocab": vocab, "merges": merges},
        "added_tokens": [
            special(900, "<|a|>"),
            special(901, "<|a|>b"),
            special(902, "<|ab"),
            special(903, "<|a|>"),
        ],
    })
    .to_string()
}

#[test]
fn ids_match_merging_by_text_on_odd_vocabularies() {
    let mut r = Rng(20_261_225);
    let parts = [
        "a", "b", "c", "d", "ab", " ", "\u{e9}", "aaaa", "<|a|>", "<|a|", "<|ab", "?",
    ];
    for _ in 0..150 {
        let mut both = Compare::new(&odd_tokenizer(&mut r));
        for _ in 0..40 {
            // Both merge loops: pieces of up to 48 bytes and longer ones.
            let longest = *r.pick(&[40, 40, 300]);
            let count = r.below(longest);
            let kinds = 1 + r.below(parts.len());
            let text: String = (0..count).map(|_| *r.pick(&parts[..kinds])).collect();
            both.check(&text);
        }
    }
}

#[test]
fn an_id_shared_by_two_pieces_is_refused() {
    let json = json!({"model": {"type": "BPE", "vocab": {"a": 1, "b": 1}, "merges": []}});
    let err = GlimmerTokenizer::from_tokenizer_json(&json.to_string())
        .err()
        .unwrap();
    assert!(
        err.to_string().contains("id 1 to more than one piece"),
        "{err}"
    );
}

/// Synthetic text of one kind, at least `bytes` long.
fn text_of(kind: &str, bytes: usize, r: &mut Rng) -> String {
    const WORDS: [&str; 16] = [
        "the",
        "of",
        "engine",
        "request",
        "Latency",
        "because",
        "measure",
        "tokens",
        "HTTP",
        "configuration",
        "we",
        "naïve",
        "misaligned",
        "a",
        "refactoring",
        "don't",
    ];
    const SCRIPTS: [(u32, usize); 12] = [
        (0x0430, 32),
        (0x03b1, 24),
        (0x0627, 28),
        (0x05d0, 27),
        (0x0905, 50),
        (0x0e01, 45),
        (0x3041, 80),
        (0xac00, 11_000),
        (0x4e00, 6_000),
        (0x10d0, 33),
        (0x0b85, 40),
        (0x0101, 120),
    ];
    let mut s = String::with_capacity(bytes + 256);
    while s.len() < bytes {
        let (a, b, n) = (*r.pick(&WORDS), *r.pick(&WORDS), r.below(100_000));
        match kind {
            "prose" => s.push_str(&format!("{a} {b}{}", r.pick(&[" ", " ", ", ", ".\n\n"]))),
            "code" => s.push_str(&format!(
                "    let {a}_{b} = self.{b}[{n}]?;\n\tif {a} != 0x{n:x} {{\r\n        return;\n    }}\n"
            )),
            "json" => s.push_str(&format!(
                "{{\"id\": \"{n:08x}\", \"path\": \"/srv/{a}/{b}.rs\", \"n\": {n}, \"v\": [true, null]}},\n"
            )),
            "letters" => s.push(r.char_from('a' as u32, 26)),
            "base64" => s.push(*r.pick(b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/") as char),
            "repeats" => {
                let unit = *r.pick(&["a", " ", "=", "\n", "ab", "-", "\u{4e00}", "\u{1f600}", "!?", "0"]);
                s.push_str(&unit.repeat(1 + r.below(3_000)));
            }
            "scripts" => {
                let (first, count) = *r.pick(&SCRIPTS);
                for _ in 0..1 + r.below(9) {
                    s.push(r.char_from(first, count));
                }
                s.push_str(r.pick(&[" ", " ", ", ", " — ", "\n"]));
            }
            "any" => s.push(r.char_from(0, 0x11_0000)),
            "low" => s.push(r.char_from(0, 0x3000)),
            "markers" => s.push_str(r.pick(&[
                "<|", "|>", "<|start|>", "<|eot|>", "<|eot|", "<|start |>", "<<|eom|>", "< |eom|>",
                "<|message|>", "<|reserved", "<|\u{e9}", "<atem:invoke", "to=self", "'S", "'ll", "\u{1c5}",
                "e\u{301}", "\u{a0}", "\u{3000}", "  \n", "\u{663}\u{664}\u{665}\u{666}", " ", "x",
            ])),
            other => panic!("unknown kind {other}"),
        }
    }
    s
}

const KINDS: [&str; 10] = [
    "prose", "code", "json", "letters", "base64", "repeats", "scripts", "any", "low", "markers",
];

/// `bytes` of every kind as one text, and as many short ones.
fn compare_on_real_vocabulary(bytes: usize) -> Option<usize> {
    let json = std::fs::read_to_string(REAL_TOKENIZER).ok()?;
    let mut both = Compare::new(&json);
    let mut r = Rng(4_242);
    for kind in KINDS {
        both.check_round_trip(&text_of(kind, bytes, &mut r));
        for _ in 0..bytes / 200 {
            let size = 1 + r.below(200);
            both.check_round_trip(&text_of(kind, size, &mut r));
        }
    }
    Some(both.tokens)
}

#[test]
fn ids_match_merging_by_text_on_the_real_vocabulary() {
    compare_on_real_vocabulary(6_000);
}

/// At least 10 million tokens, every vocabulary entry included. Run by hand, in release.
#[test]
#[ignore = "takes minutes; needs the real tokenizer"]
fn ids_match_merging_by_text_on_ten_million_tokens() {
    let mut tokens = compare_on_real_vocabulary(1_500_000).expect("real tokenizer");
    let mut both = Compare::new(&std::fs::read_to_string(REAL_TOKENIZER).unwrap());
    let mut run = String::new();
    for id in 0..both.new.vocab_size() as u32 {
        let text = String::from_utf8_lossy(both.new.token_bytes(id)).into_owned();
        both.check_round_trip(&text);
        run.push_str(&text);
        if id % 3 == 0 {
            run.push(' ');
        }
        if run.len() > 4_000 {
            both.check_round_trip(&std::mem::take(&mut run));
        }
    }
    for c in (0..0x11_0000).filter_map(char::from_u32) {
        run.push(c);
        if run.len() > 4_000 {
            both.check_round_trip(&std::mem::take(&mut run));
        }
    }
    both.check_round_trip(&run);
    // Every byte pair, as raw piece bytes: a text can not hold most of them.
    for pair in 0..=u16::MAX {
        let raw = pair.to_be_bytes();
        let mut ids = Vec::new();
        both.new.bpe.encode_piece(&raw, &mut ids);
        let bytes: Vec<u8> = ids
            .iter()
            .flat_map(|&id| both.new.token_bytes(id))
            .copied()
            .collect();
        assert_eq!(bytes, raw);
    }
    tokens += both.tokens;
    println!("{tokens} tokens compared");
    assert!(tokens >= 10_000_000, "{tokens}");
}

#[test]
fn tool_results_take_the_first_name_given_for_their_id() {
    let calls = |list: Value| GlimmerChatMessage {
        role: "assistant".into(),
        tool_calls: list.as_array().cloned(),
        ..Default::default()
    };
    let result = |id: Option<&str>, name: Option<&str>| GlimmerChatMessage {
        role: "tool".into(),
        tool_call_id: id.map(Into::into),
        name: name.map(Into::into),
        ..Default::default()
    };
    let messages = [
        calls(json!([
            {"id": "x", "function": {"arguments": {}}},
            {"id": "x", "function": {"name": "first"}},
            {"id": "x", "function": {"name": "second"}},
            {"id": "flat", "name": "no_function_object"},
            {"id": "", "function": {"name": "empty_id"}},
            {"id": "blank", "function": {"name": ""}},
            {"id": "number", "function": {"name": 7}},
            {"function": {"name": "no_id"}},
        ])),
        calls(
            json!([{"id": "x", "function": {"name": "third"}}, {"id": "late", "function": {"name": "later"}}]),
        ),
    ];
    let names = tool_call_names(&messages);
    let name =
        |id, given| resolve_tool_message_name(&result(id, given), |id| names.get(id).copied()).ok();
    assert_eq!(name(Some("x"), None).as_deref(), Some("first"));
    assert_eq!(name(Some("x"), Some("")).as_deref(), Some("first"));
    assert_eq!(name(Some("x"), Some("own")).as_deref(), Some("own"));
    assert_eq!(name(Some("late"), None).as_deref(), Some("later"));
    assert_eq!(
        name(Some("flat"), None).as_deref(),
        Some("no_function_object")
    );
    assert_eq!(name(Some(""), None).as_deref(), Some("empty_id"));
    assert_eq!(name(Some("blank"), None).as_deref(), Some(""));
    for id in [Some("number"), Some("unknown"), None] {
        assert_eq!(name(id, None), None, "{id:?}");
    }
}
