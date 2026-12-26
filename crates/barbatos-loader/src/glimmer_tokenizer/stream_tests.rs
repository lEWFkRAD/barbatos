//! The stream parser reads only new text until a marker arrives. These tests hold it to the exact
//! events of `stream_reference`, which reads the whole turn for every piece, and count the work.

use super::stream_reference::ReferenceParser;
use super::{GlimmerStreamParser, Tail};

const RECIPIENTS: [Option<&str>; 6] = [
    None,
    None,
    Some("final"),
    Some("self"),
    Some("read_file"),
    Some("not a name"),
];

const CALL: &str = "<|start|>assistant to=read_file<|message|><atem:function_calls>\n<atem:invoke name=\"read_file\">\n<atem:parameter name=\"path\">a.txt</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>";

fn next_random(seed: &mut u64) -> usize {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    (*seed >> 11) as usize
}

fn one_in(n: usize, seed: &mut u64) -> bool {
    next_random(seed).is_multiple_of(n)
}

struct Pair {
    old: ReferenceParser,
    new: GlimmerStreamParser,
    events: usize,
}

impl Pair {
    fn new() -> Self {
        Self {
            old: ReferenceParser::new_with_recipient(None),
            new: GlimmerStreamParser::new(),
            events: 0,
        }
    }

    /// Back to an empty turn. Building the regexes again for each test turn is slow.
    fn restart(&mut self, recipient: Option<&str>) {
        let recipient = recipient.map(str::to_string);
        self.old.restart(recipient.clone());
        self.new.text.clear();
        self.new.emitted_reasoning.clear();
        self.new.emitted_content.clear();
        self.new.emitted_commentary.clear();
        self.new.emitted_tool_calls = 0;
        self.new.initial_recipient = recipient;
        self.new.tail = Tail::Unknown;
    }

    fn feed(&mut self, piece: &str, turn: &str) {
        let expected = self.old.feed(piece);
        assert_eq!(
            expected,
            self.new.feed(piece),
            "piece {piece:?} of {turn:?}"
        );
        self.events += expected.len();
    }

    fn finish(&mut self, turn: &str) {
        let expected = self.old.finish();
        assert_eq!(expected, self.new.finish(), "end of {turn:?}");
        self.events += expected.len();
    }
}

fn random_turn(seed: &mut u64) -> String {
    const PARTS: [&str; 62] = [
        "<|start|>assistant",
        "<|start|>assistant",
        "<|start|>",
        " to=self",
        " to=user",
        " to=commentary",
        " to=read_file",
        " to=final",
        "<|message|>",
        "<|message|>",
        "<|message|>",
        "<|eom|>",
        "<|eot|>",
        "<|",
        "|>",
        "<|sta",
        "rt|>",
        "<|eo",
        "m|>",
        "<|mess",
        "age|>",
        "<",
        ">",
        " ",
        "  ",
        "\n",
        "\t",
        "\r\n",
        "t",
        "to",
        " to",
        "to=",
        "to=a",
        "=",
        "tomato",
        "hello",
        " wörld",
        "日本語",
        "👩‍💻",
        "🇩🇪",
        "e\u{301}",
        "\u{3000}",
        "\u{a0}",
        "\u{85}",
        "a|>b",
        "x < y",
        " to=a<b",
        " to=日本",
        "<atem:function_calls>\n",
        "<atem:invoke name=\"read_file\">",
        "<atem:invoke>",
        "<atem:invoke name=\"\">",
        "<atem:invoked name=\"x\">",
        "<atem:parameter name=\"path\">",
        "<atem:parameter>",
        "</atem:parameter>",
        "</atem:invoke>",
        "</atem:invoke",
        "</atem:function_calls>",
        "[1, {\"a\": null}]",
        "text text",
        CALL,
    ];
    let mut turn = String::new();
    if one_in(2, seed) {
        turn.push_str(
            [
                " to=user<|message|>",
                " to=self<|message|>",
                " to=x<|message|>",
            ][next_random(seed) % 3],
        );
    }
    for _ in 0..1 + next_random(seed) % 40 {
        turn.push_str(PARTS[next_random(seed) % PARTS.len()]);
        if one_in(60, seed) {
            // A very long line, with and without anything that looks like a header.
            let word = ["x", "ä", "to=", " to", "=", "> ", " "][next_random(seed) % 7];
            turn.push_str(&word.repeat(100 + next_random(seed) % 400));
        }
    }
    turn
}

/// Cut `turn` at random bytes, like tokens do, and give each piece the characters completed by it.
/// A piece that completes no character is empty.
fn random_pieces(turn: &str, seed: &mut u64) -> Vec<String> {
    let longest = [1, 4, 9, 40][next_random(seed) % 4];
    let (mut pieces, mut at, mut done) = (Vec::new(), 0, 0);
    while at < turn.len() {
        at = (at + next_random(seed) % (longest + 1)).min(turn.len());
        let mut end = at;
        while !turn.is_char_boundary(end) {
            end -= 1;
        }
        pieces.push(turn[done..end].to_string());
        done = end;
    }
    pieces
}

fn compare_random_turns(turns: usize) {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut pair = Pair::new();
    for _ in 0..turns {
        let turn = random_turn(&mut seed);
        pair.restart(RECIPIENTS[next_random(&mut seed) % RECIPIENTS.len()]);
        for piece in random_pieces(&turn, &mut seed) {
            pair.feed(&piece, &turn);
            if one_in(200, &mut seed) {
                // Text after `finish` is not expected, but it must not differ either.
                pair.finish(&turn);
            }
        }
        pair.finish(&turn);
    }
    assert!(
        pair.events > turns,
        "only {} events in {turns} turns",
        pair.events
    );
}

#[test]
fn random_turns_give_the_events_of_a_full_read_at_every_step() {
    compare_random_turns(600);
}

/// Same with many more turns. Run it with `--release -- --ignored`.
#[test]
#[ignore = "long; the short version always runs"]
fn random_turns_give_the_events_of_a_full_read_at_every_step_long() {
    compare_random_turns(300_000);
}

fn written_turns() -> Vec<String> {
    let mut turns: Vec<String> = [
        // Partial and false markers, and words that look like the start of a header.
        " to=user<|message|>a <|eo b <|eom| c <|message d < | > |> <|eot|>",
        " to=user<|message|>go to town, to=x, to=<b, to to to t to=read_file",
        " to=user<|message|>line\nto=self\n to=self<|message|>x\n\tto=user<|message|>y",
        // Text that was sent and then turns out to belong to a header.
        " to=user<|message|>a\u{a0}to=user<|message|>\u{a0}b c<|eom|>",
        " to=user<|message|>a\u{3000}<|message|>b c d",
        " to=user<|message|>x\nt<|start|>y<|eom|> to=user<|message|>\nz more",
        // Nested, repeated, bare and unfinished headers.
        " to=self<|message|><|message|>a<|message|>b to=user<|message|><|start|>assistant to=self<|message|>c",
        " to=self<|message|>one<|start|>two<|start|>assistant to=user<|message|>three<|start|>assistant",
        "no header at all, just text <|eom|> and more <|start|>assistant",
        // Malformed and truncated calls, and text after a call.
        " to=f<|message|><atem:invoke name=\"f\"><atem:parameter name=\"p\">1</atem:invoke>x</atem:invoke><|eom|> to=user<|message|>after",
        " to=f<|message|><atem:invoke name=\"f\"></atem:invoke><atem:invoke name=\"g\"><atem:parameter name=\"p\">é",
        " to=f<|message|></atem:invoke><atem:invoke><atem:invoke name=\"h\"></atem:invoke> tail",
        " to=user<|message|>shown: <atem:invoke name=\"f\"></atem:invoke> 👩‍💻 done<|eot|>",
    ]
    .map(str::to_string)
    .to_vec();
    turns.push(format!(" to=self<|message|>plan ü<|eom|>{CALL}{CALL}<|start|>assistant to=user<|message|>Done 🇩🇪.<|eot|>"));
    turns
}

#[test]
fn a_stream_ended_or_cut_in_two_at_any_place_gives_the_events_of_a_full_read() {
    let mut pair = Pair::new();
    for turn in written_turns() {
        let ends: Vec<usize> = (0..=turn.len())
            .filter(|&at| turn.is_char_boundary(at))
            .collect();
        for recipient in [None, Some("final"), Some("read_file")] {
            // The whole turn one character at a time.
            pair.restart(recipient);
            for c in turn.chars() {
                pair.feed(c.encode_utf8(&mut [0; 4]), &turn);
            }
            pair.finish(&turn);
            for (i, &end) in ends.iter().enumerate() {
                // The last characters one at a time, then the stream stops.
                pair.restart(recipient);
                let near = ends[i.saturating_sub(15)];
                pair.feed(&turn[..near], &turn);
                for c in turn[near..end].chars() {
                    pair.feed(c.encode_utf8(&mut [0; 4]), &turn);
                }
                pair.finish(&turn);
                // The same turn in two pieces.
                pair.restart(recipient);
                pair.feed(&turn[..end], &turn);
                pair.feed("", &turn);
                pair.feed(&turn[end..], &turn);
                pair.finish(&turn);
            }
        }
    }
}

#[test]
fn work_grows_with_the_turn_and_not_with_its_square() {
    let call = " to=self<|message|>plan<|eom|><|start|>assistant to=write_file<|message|><atem:invoke name=\"write_file\"><atem:parameter name=\"content\">";
    for (head, piece) in [
        (" to=self<|message|>", " word"),
        (" to=user<|message|>", " größer"),
        (" to=commentary<|message|>", "one-line-without-spaces"),
        (call, " a > b"),
        (call, "日本 </b>"),
        // No open channel: a closed message, and no header at all.
        (" to=user<|message|>done<|eom|>", " word"),
        ("", " word"),
    ] {
        let read_for = |kib: usize| {
            let mut parser = GlimmerStreamParser::new();
            let mut fed = head.len();
            parser.feed(head);
            while fed < kib * 1024 {
                parser.feed(piece);
                fed += piece.len();
            }
            parser.finish();
            parser.bytes_read
        };
        let (small, large) = (read_for(16), read_for(64));
        assert!(
            large < small * 5,
            "{head:?}: {small} bytes read for 16 KiB, {large} for 64 KiB"
        );
        assert!(
            large < 5 * 64 * 1024,
            "{head:?}: {large} bytes read for a 64 KiB turn"
        );
    }
}
