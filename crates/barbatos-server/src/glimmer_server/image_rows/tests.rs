use super::*;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

/// Stand-in vision sidecar. The first four base64 characters pick the row count and decide the
/// row values, so equal images give equal rows. Checks the real client's request.
struct Sidecar {
    url: String,
    /// Images asked for, in order.
    asked: Arc<Mutex<Vec<String>>>,
    /// Replies wait until this is true.
    open: Arc<AtomicBool>,
    /// What the next requests get instead of a good reply.
    faults: Arc<Mutex<Vec<Fault>>>,
}

#[derive(Clone, Copy, PartialEq)]
enum Fault {
    Status500,
    ShortBody,
    TwoCounts,
    NoRows,
}

fn rows_of(image: &str) -> (usize, Vec<f32>) {
    let seed = image
        .bytes()
        .fold(7u32, |a, b| a.wrapping_mul(31).wrapping_add(b as u32));
    let rows = 1 + (seed % 3) as usize;
    let values = (0..rows * GLIMMER_VISION_HIDDEN)
        .map(|i| (seed.wrapping_add(i as u32) % 1009) as f32 * 0.25 - 100.0)
        .collect();
    (rows, values)
}

fn sidecar() -> Sidecar {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let s = Sidecar {
        url: format!("http://{}", listener.local_addr().unwrap()),
        asked: Arc::default(),
        open: Arc::new(AtomicBool::new(true)),
        faults: Arc::default(),
    };
    let (asked, open, faults) = (s.asked.clone(), s.open.clone(), s.faults.clone());
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = stream.unwrap();
            let (asked, open, faults) = (asked.clone(), open.clone(), faults.clone());
            std::thread::spawn(move || {
                let (mut buf, mut tmp) = (Vec::new(), [0u8; 65536]);
                let body = loop {
                    let n = stream.read(&mut tmp).unwrap();
                    assert!(n > 0, "request cut off");
                    buf.extend_from_slice(&tmp[..n]);
                    let Some(end) = buf.windows(4).position(|w| w == b"\r\n\r\n") else {
                        continue;
                    };
                    let head = String::from_utf8_lossy(&buf[..end]).to_string();
                    let len = head
                        .lines()
                        .find_map(|l| l.strip_prefix("Content-Length: "));
                    if buf.len() == end + 4 + len.unwrap().parse::<usize>().unwrap() {
                        break buf[end + 4..].to_vec();
                    }
                };
                let request: serde_json::Value = serde_json::from_slice(&body).unwrap();
                assert_eq!(request["max_image_tokens"], GLIMMER_VISION_MAX_IMAGE_TOKENS);
                let images = request["images_b64"].as_array().unwrap();
                assert_eq!(images.len(), 1);
                let image = images[0].as_str().unwrap().to_string();
                asked.lock().unwrap().push(image.clone());
                while !open.load(Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(1));
                }
                let fault = faults.lock().unwrap().pop();
                let (rows, values) = rows_of(&image);
                let mut reply: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                let mut counts = rows.to_string();
                let (mut status, len) = ("200 OK", reply.len());
                match fault {
                    Some(Fault::Status500) => status = "500 Broken",
                    Some(Fault::ShortBody) => reply.truncate(len / 2),
                    Some(Fault::TwoCounts) => counts = "1,1".into(),
                    Some(Fault::NoRows) => (counts, reply) = ("0".into(), Vec::new()),
                    None => {}
                }
                let len = if fault == Some(Fault::NoRows) { 0 } else { len };
                let _ = stream.write_all(
                    format!("HTTP/1.1 {status}\r\nX-Vision-Counts: {counts}\r\nContent-Length: {len}\r\n\r\n")
                        .as_bytes(),
                );
                let _ = stream.write_all(&reply);
            });
        }
    });
    s
}

impl Sidecar {
    fn asked(&self) -> Vec<String> {
        self.asked.lock().unwrap().clone()
    }

    async fn wait_for_requests(&self, n: usize) {
        while self.asked().len() < n {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    }
}

fn images(names: &[&str]) -> Vec<Arc<str>> {
    names.iter().map(|n| Arc::from(*n)).collect()
}

/// The rows a chat gets must be exactly what the sidecar sent, whatever the cache did.
fn assert_rows(names: &[&str], got: &(Vec<usize>, GlimmerVisionEmbeddings)) {
    let mut values = Vec::new();
    let mut counts = Vec::new();
    for name in names {
        let (n, v) = rows_of(name);
        counts.push(n);
        values.extend(v);
    }
    let want = GlimmerVisionEmbeddings::new(values, GLIMMER_VISION_HIDDEN).unwrap();
    assert_eq!(got.0, counts);
    assert_eq!(got.1.row_count(), want.row_count());
    for i in 0..want.row_count() {
        assert_eq!(got.1.row(i), want.row(i), "row {i}");
        assert_eq!(got.1.row_hash(i), want.row_hash(i), "hash {i}");
    }
}

fn check_books(cache: &ImageRowCache) {
    let inner = cache.lock();
    let held: usize = inner.ready.values().map(|e| row_bytes(&e.rows)).sum();
    assert_eq!(inner.bytes, held);
    assert!(held <= cache.max_bytes);
    assert_eq!(inner.by_age.len(), inner.ready.len());
    assert!(inner.ready.iter().all(|(k, e)| inner.by_age[&e.used] == *k));
    assert!(inner.fetching.is_empty());
}

#[tokio::test]
async fn a_follow_up_fetches_only_new_images_and_gets_the_same_rows() {
    let (cache, s) = (ImageRowCache::new(MAX_BYTES), sidecar());
    let first = ["AAAA", "BBBB", "CCCC"];
    let a = cache.rows(&s.url, images(&first)).await.unwrap();
    assert_rows(&first, &a);
    // The same picture twice in one request, another order, and a new picture in between.
    let next = ["CCCC", "AAAA", "DDDD", "AAAA", "BBBB", "DDDD"];
    let b = cache.rows(&s.url, images(&next)).await.unwrap();
    assert_rows(&next, &b);
    assert_eq!(s.asked(), ["AAAA", "BBBB", "CCCC", "DDDD"]);
    assert!(
        std::ptr::eq(a.1.row(0), b.1.row(a.0[2])),
        "rows were copied"
    );
    check_books(&cache);
}

#[tokio::test]
async fn the_key_holds_the_url_and_the_whole_image() {
    let (cache, s, t) = (ImageRowCache::new(MAX_BYTES), sidecar(), sidecar());
    for name in ["AAAA", "AAAB", "AAAAAAAA"] {
        assert_rows(&[name], &cache.rows(&s.url, images(&[name])).await.unwrap());
    }
    cache.rows(&t.url, images(&["AAAA"])).await.unwrap();
    assert_eq!((s.asked().len(), t.asked().len()), (3, 1));
    assert_ne!(image_key("http://a", "bc"), image_key("http://ab", "c"));
}

#[tokio::test]
async fn chats_with_the_same_image_share_one_fetch() {
    let (cache, s) = (ImageRowCache::new(MAX_BYTES), sidecar());
    s.open.store(false, Ordering::Release);
    let chats: Vec<_> = (0..8)
        .map(|_| {
            let (cache, url) = (cache.clone(), s.url.clone());
            tokio::spawn(async move { cache.rows(&url, images(&["AAAA", "BBBB"])).await.unwrap() })
        })
        .collect();
    s.wait_for_requests(1).await;
    tokio::time::sleep(Duration::from_millis(50)).await;
    s.open.store(true, Ordering::Release);
    for chat in chats {
        assert_rows(&["AAAA", "BBBB"], &chat.await.unwrap());
    }
    assert_eq!(s.asked(), ["AAAA", "BBBB"]);
    check_books(&cache);
}

#[tokio::test]
async fn a_slow_fetch_does_not_hold_up_other_images() {
    let (cache, s, slow) = (ImageRowCache::new(MAX_BYTES), sidecar(), sidecar());
    cache.rows(&s.url, images(&["AAAA"])).await.unwrap();
    slow.open.store(false, Ordering::Release);
    let (c, url) = (cache.clone(), slow.url.clone());
    let waiting = tokio::spawn(async move { c.rows(&url, images(&["ZZZZ"])).await });
    slow.wait_for_requests(1).await;
    let quick = cache.rows(&s.url, images(&["AAAA", "BBBB"]));
    let got = tokio::time::timeout(Duration::from_secs(20), quick)
        .await
        .unwrap()
        .unwrap();
    assert_rows(&["AAAA", "BBBB"], &got);
    assert!(!waiting.is_finished());
    slow.open.store(true, Ordering::Release);
    assert_rows(&["ZZZZ"], &waiting.await.unwrap().unwrap());
}

#[tokio::test]
async fn a_failed_or_short_reply_is_reported_and_never_kept() {
    let (cache, s) = (ImageRowCache::new(MAX_BYTES), sidecar());
    for (fault, text) in [
        (Fault::Status500, "HTTP 500"),
        (Fault::ShortBody, "body len"),
        (Fault::TwoCounts, "2 counts for one image"),
        (Fault::NoRows, "non-zero multiple"),
    ] {
        s.faults.lock().unwrap().push(fault);
        let e = cache.rows(&s.url, images(&["AAAA"])).await.unwrap_err();
        assert!(e.to_string().contains(text), "{e}");
        assert!(cache.lock().ready.is_empty());
        check_books(&cache);
    }
    assert_rows(
        &["AAAA"],
        &cache.rows(&s.url, images(&["AAAA"])).await.unwrap(),
    );
    assert_eq!(s.asked().len(), 5);

    // Nobody listens: known images still work, unknown ones fail.
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let dead = format!("http://127.0.0.1:{port}");
    assert!(cache.rows(&dead, images(&["AAAA"])).await.is_err());
    check_books(&cache);
}

#[tokio::test]
async fn chats_waiting_for_a_failed_fetch_all_get_the_error_and_the_next_one_works() {
    let (cache, s) = (ImageRowCache::new(MAX_BYTES), sidecar());
    s.open.store(false, Ordering::Release);
    s.faults.lock().unwrap().push(Fault::ShortBody);
    let chats: Vec<_> = (0..4)
        .map(|_| {
            let (cache, url) = (cache.clone(), s.url.clone());
            tokio::spawn(async move { cache.rows(&url, images(&["AAAA"])).await })
        })
        .collect();
    s.wait_for_requests(1).await;
    tokio::time::sleep(Duration::from_millis(50)).await;
    s.open.store(true, Ordering::Release);
    for chat in chats {
        let e = chat.await.unwrap().unwrap_err();
        assert!(e.to_string().contains("body len"), "{e}");
    }
    assert_eq!(s.asked().len(), 1);
    assert_rows(
        &["AAAA"],
        &cache.rows(&s.url, images(&["AAAA"])).await.unwrap(),
    );
}

#[tokio::test]
async fn a_caller_that_leaves_does_not_stop_the_fetch_for_others() {
    let (cache, s) = (ImageRowCache::new(MAX_BYTES), sidecar());
    s.open.store(false, Ordering::Release);
    let start = || {
        let (cache, url) = (cache.clone(), s.url.clone());
        tokio::spawn(async move { cache.rows(&url, images(&["AAAA"])).await })
    };
    let leaves = start();
    s.wait_for_requests(1).await;
    let stays = start();
    leaves.abort();
    assert!(leaves.await.unwrap_err().is_cancelled());
    s.open.store(true, Ordering::Release);
    assert_rows(&["AAAA"], &stays.await.unwrap().unwrap());
    assert_eq!(s.asked().len(), 1);
}

#[tokio::test]
async fn a_fetch_that_dies_frees_its_waiters_and_its_place() {
    let cache = ImageRowCache::new(MAX_BYTES);
    let s = sidecar();
    let key = image_key(&s.url, "AAAA");
    let (sender, receiver) = watch::channel(None);
    cache.lock().fetching.insert(key, receiver);
    let dying = Fetch {
        cache: cache.clone(),
        key,
        state: sender,
        ended: false,
    };
    let (c, url) = (cache.clone(), s.url.clone());
    let waiting = tokio::spawn(async move { c.rows(&url, images(&["AAAA"])).await });
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(!waiting.is_finished());
    drop(dying);
    assert!(waiting
        .await
        .unwrap()
        .unwrap_err()
        .to_string()
        .contains("task failed"));
    assert_rows(
        &["AAAA"],
        &cache.rows(&s.url, images(&["AAAA"])).await.unwrap(),
    );
}

#[tokio::test]
async fn a_full_cache_drops_the_oldest_and_a_chat_that_does_not_fit_keeps_most_hits() {
    let names: Vec<String> = (0..12)
        .map(|i| format!("IMG{}", (b'A' + i) as char))
        .collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let size = |n: &str| rows_of(n).0 * GLIMMER_VISION_HIDDEN * 4;
    let total: usize = names.iter().map(|n| size(n)).sum();
    // The largest picture is three rows, so one round of misses can push out few others.
    let (cache, s) = (ImageRowCache::new(total - 1), sidecar());
    for round in 0..6 {
        let before = s.asked().len();
        assert_rows(&names, &cache.rows(&s.url, images(&names)).await.unwrap());
        check_books(&cache);
        let asked = s.asked().len() - before;
        if round == 0 {
            assert_eq!(asked, names.len());
        } else {
            assert!(asked <= 3, "round {round} asked for {asked} again");
        }
    }

    // Least recently used goes first.
    let room = size("AAAA") + size("BBBB");
    let (cache, s) = (ImageRowCache::new(room), sidecar());
    cache.rows(&s.url, images(&["AAAA"])).await.unwrap();
    cache.rows(&s.url, images(&["BBBB"])).await.unwrap();
    cache.rows(&s.url, images(&["AAAA"])).await.unwrap();
    cache.rows(&s.url, images(&["CCCC"])).await.unwrap();
    assert!(!cache.lock().ready.contains_key(&image_key(&s.url, "BBBB")));

    // Larger than the whole cache: served, not kept.
    let (cache, s) = (ImageRowCache::new(1), sidecar());
    assert_rows(
        &["AAAA"],
        &cache.rows(&s.url, images(&["AAAA"])).await.unwrap(),
    );
    assert!(cache.lock().ready.is_empty());
    check_books(&cache);
}

/// The executor's prefix match must not depend on where the rows came from.
#[tokio::test]
async fn prefix_match_is_the_same_with_kept_rows() {
    use barbatos_core::glimmer::executor::{
        plan_prefix_admit_vision, GlimmerSlotPool, GlimmerSlotState,
    };
    use barbatos_core::glimmer::GlimmerSamplingParams;
    let (cache, s) = (ImageRowCache::new(MAX_BYTES), sidecar());
    let fresh = |names: &[&str]| {
        let values = names.iter().flat_map(|n| rows_of(n).1).collect();
        GlimmerVisionEmbeddings::new(values, GLIMMER_VISION_HIDDEN).unwrap()
    };
    let prompt = |names: &[&str], tail: i32| {
        let mut p = vec![5; 40];
        for n in names {
            p.extend(vec![200092; rows_of(n).0]);
            p.extend([6; 20]);
        }
        p.extend([tail; 8]);
        p
    };
    let seen = ["AAAA", "BBBB"];
    let start = AtomicUsize::new(0);
    for donor_kept in [false, true] {
        let mut pool = GlimmerSlotPool::new(4, 4096);
        let donor = if donor_kept {
            cache.rows(&s.url, images(&seen)).await.unwrap().1
        } else {
            fresh(&seen)
        };
        let p = prompt(&seen, 7);
        pool.admit_at_with_vision(0, &p, GlimmerSamplingParams::greedy(), 8, 0, Some(donor))
            .unwrap();
        pool.slots[0].state = GlimmerSlotState::Finished;
        pool.slots[0].pos = p.len() as i32;
        pool.slots[0].prompt_cursor = p.len();
        for ask in [
            &["AAAA", "BBBB"][..],
            &["AAAA", "CCCC"],
            &["BBBB", "AAAA"],
            &["AAAA", "BBBB", "CCCC"],
        ] {
            let q = prompt(ask, 8);
            let plan = |v: &GlimmerVisionEmbeddings| {
                plan_prefix_admit_vision(&pool, &q, Some(v), true, None, 2048, 6144, 16).unwrap()
            };
            let kept = cache.rows(&s.url, images(ask)).await.unwrap().1;
            let (a, b) = (plan(&fresh(ask)), plan(&kept));
            assert_eq!(a, b, "{ask:?}");
            start.fetch_max(a.start_pos, Ordering::Relaxed);
        }
    }
    // The image part of the prompt was really reused somewhere.
    assert!(start.into_inner() > prompt(&seen, 7).len() - 9);
}
