//! Encoding must not allocate for every pair of pieces it looks at.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use barbatos_loader::glimmer_tokenizer::GlimmerTokenizer;
use serde_json::json;

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.with(|n| n.set(n.get() + 1));
        System.alloc(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

#[test]
fn merging_does_not_allocate_per_pair() {
    let json = json!({"model": {
        "type": "BPE",
        "vocab": {"a": 0, "b": 1, "ab": 2, "abab": 3, "ba": 4, "\u{120}": 5},
        "merges": [["a", "b"], ["ab", "ab"], ["b", "a"]],
    }});
    let tok = GlimmerTokenizer::from_tokenizer_json(&json.to_string()).unwrap();
    // 200 pieces that the in-place loop merges, then one long enough for the heap.
    let text = format!(
        "{}{}",
        " abbaababbabaabbabab".repeat(200),
        "ab".repeat(2_000)
    );
    tok.encode(&text, true); // the regex engine sets up its cache on first use
    let before = ALLOCATIONS.with(Cell::get);
    let ids = tok.encode(&text, true);
    let used = ALLOCATIONS.with(Cell::get) - before;
    assert_eq!(tok.decode(&ids, false), text);
    assert!(used < 60, "{used} allocations for {} bytes", text.len());
}
