use super::*;

#[test]
fn batch_reply_guard_wakes_follower_with_error_on_leader_panic() {
    let reply = ReplySlot::new_for_current_thread();
    let req = Qwen4BatchReq {
        slot_ptr: std::ptr::null_mut(),
        history_ptr: std::ptr::null(),
        history_len: 0,
        token: 0,
        max_drafts: 0,
        bypasses: 0,
        zero_draft_bypasses: 0,
        sampling: Qwen4SamplingParams::greedy(),
        passes: 1,
        is_background: false,
        reply: Arc::clone(&reply),
    };
    let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let _guard = BatchReplyGuard(vec![req]);
        panic!("simulated leader panic");
    }));
    assert!(panic_res.is_err());

    assert!(reply.is_ready());
    let res = reply.take_ready();
    assert!(res.is_err());
    assert!(res.err().unwrap().to_string().contains("panicked"));
}

#[test]
fn adaptive_batch_draft_cap_respects_df2_max_batch_and_override() {
    // B=1 always gets full single-lane QDF2_MAX_DRAFTS regardless of df2_max_batch.
    assert_eq!(
        Qwen4PeerRuntime::adaptive_batch_draft_cap(1, 3, None),
        crate::QDF2_MAX_DRAFTS
    );
    assert_eq!(
        Qwen4PeerRuntime::adaptive_batch_draft_cap(1, 5, Some(1)),
        crate::QDF2_MAX_DRAFTS
    );

    // Default Blackwell df2_max_batch=6 matches active batch_draft_limit(b, max_b); B>=7 -> 0.
    let active_max_b = crate::qwen4::qwen4_batch_spec_max_b();
    for b in 2..=6 {
        assert_eq!(
            Qwen4PeerRuntime::adaptive_batch_draft_cap(b, 6, None),
            crate::qwen4::batch_draft_limit(b, active_max_b)
        );
    }
    assert_eq!(
        Qwen4PeerRuntime::adaptive_batch_draft_cap_for(7, 12, None, 6),
        0
    );

    // Lower df2_max_batch=4 disables speculation at B=5..6.
    for b in 2..=4 {
        assert_eq!(
            Qwen4PeerRuntime::adaptive_batch_draft_cap(b, 4, None),
            crate::qwen4::batch_draft_limit(b, active_max_b)
        );
    }
    assert_eq!(Qwen4PeerRuntime::adaptive_batch_draft_cap(5, 4, None), 0);

    // Lower df2_max_batch=3 disables speculation at B=4..6.
    assert_eq!(
        Qwen4PeerRuntime::adaptive_batch_draft_cap(3, 3, None),
        crate::qwen4::batch_draft_limit(3, active_max_b)
    );
    assert_eq!(Qwen4PeerRuntime::adaptive_batch_draft_cap(4, 3, None), 0);

    // Explicit env override can further reduce the effective draft limit.
    assert_eq!(Qwen4PeerRuntime::adaptive_batch_draft_cap(4, 5, Some(1)), 1);
    assert_eq!(Qwen4PeerRuntime::adaptive_batch_draft_cap(6, 5, Some(1)), 0);
    assert_eq!(Qwen4PeerRuntime::adaptive_batch_draft_cap(3, 5, Some(0)), 0);
}

#[test]
fn wide_spec_caps_and_scratch_bounds() {
    use crate::qwen4::{
        batch_draft_limit_for, qwen4_batch_spec_k8_enabled, qwen4_verify32_available,
        verify_row_capacity, verify_row_capacity_for, verify_snap_capacity,
        verify_snap_capacity_for,
    };
    // Exhaustively verify pure policy across all (k8, verify32) combinations!
    for (k8, verify32) in [(false, false), (false, true), (true, false), (true, true)] {
        for max_b in [6, 12, 16, 24] {
            for b in 0..=32 {
                let n = batch_draft_limit_for(b, max_b, k8, verify32);
                let expected = if !(2..=max_b).contains(&b) {
                    0
                } else if !k8 {
                    match b {
                        2..=6 => 3,
                        7..=8 => 2,
                        _ => 1,
                    }
                } else if verify32 {
                    match b {
                        2 => 7,
                        3 => 7,
                        4 => 7,
                        5 => 5,
                        6 => 4,
                        7..=8 => 2,
                        _ => 1,
                    }
                } else {
                    match b {
                        2 => 7,
                        3 => 7,
                        4 => 5,
                        5 => 3,
                        6 => 3,
                        7..=8 => 2,
                        _ => 1,
                    }
                };
                assert_eq!(
                    n, expected,
                    "k8={k8} verify32={verify32} max_b={max_b} b={b}"
                );
                if b < 2 || n == 0 {
                    continue;
                }
                assert!(b * (1 + n) <= verify_row_capacity_for(max_b, k8, verify32));
                assert!(b * n <= verify_snap_capacity_for(max_b, k8, verify32));
                assert!(b <= crate::qwen4::draft_controller::MAX_CTRL_B);
                for gpu_lanes in 1..=b {
                    assert!(
                        crate::qwen4_dflash2::draft_fits_one_launch(gpu_lanes, n, max_b),
                        "draft_fits_one_launch failed for gpu_lanes={gpu_lanes} n={n} max_b={max_b}"
                    );
                }
            }
        }
    }

    // Verify live latched adaptive_batch_draft_cap_for matches active (k8, verify32).
    let k8 = qwen4_batch_spec_k8_enabled();
    let v32 = qwen4_verify32_available();
    for max_b in [6, 12, 16, 24] {
        for b in 0..=32 {
            for configured in 1..=32 {
                for requested in [
                    None,
                    Some(0),
                    Some(1),
                    Some(3),
                    Some(5),
                    Some(7),
                    Some(usize::MAX),
                ] {
                    let n = Qwen4PeerRuntime::adaptive_batch_draft_cap_for(
                        b, configured, requested, max_b,
                    );
                    let cap = batch_draft_limit_for(b, max_b, k8, v32);
                    let expected = if b == 1 {
                        7
                    } else if b >= 2 && b <= configured && cap > 0 {
                        requested.unwrap_or(cap).min(cap)
                    } else {
                        0
                    };
                    assert_eq!(
                        n, expected,
                        "B={b} cap={configured} override={requested:?} max_b={max_b}"
                    );
                    if b < 2 || n == 0 {
                        continue;
                    }
                    assert!(b * (1 + n) <= verify_row_capacity(max_b));
                    assert!(b * (1 + n) <= crate::qwen4::scratch::staged_rows(max_b));
                    assert!(b * n <= verify_snap_capacity(max_b));
                    for gpu_lanes in 1..=b {
                        assert!(crate::qwen4_dflash2::draft_fits_one_launch(
                            gpu_lanes, n, max_b
                        ));
                    }
                }
            }
        }
    }
}

#[test]
fn wide_spec_runtime_gate() {
    let wide = cfg!(target_os = "linux")
        && std::env::var("BARBATOS_QWEN4_WIDE_SPEC_BATCH").as_deref() == Ok("1");
    let extended = wide && std::env::var("BARBATOS_QWEN4_SPEC16").as_deref() == Ok("1");
    let spec24 = extended && std::env::var("BARBATOS_QWEN4_SPEC24").as_deref() == Ok("1");
    let max_b = if spec24 {
        24
    } else if extended {
        16
    } else if wide {
        12
    } else {
        6
    };
    assert_eq!(crate::qwen4::qwen4_batch_spec_max_b(), max_b);
    for b in [7, 8] {
        assert_eq!(
            Qwen4PeerRuntime::adaptive_batch_draft_cap(b, 8, Some(3)),
            if wide { 2 } else { 0 }
        );
        assert_eq!(Qwen4PeerRuntime::adaptive_batch_draft_cap(b, 6, None), 0);
        assert_eq!(
            crate::qwen4_dflash2::draft_fits_one_launch(b, 2, max_b),
            wide
        );
    }
    for b in 9..=12 {
        assert_eq!(
            Qwen4PeerRuntime::adaptive_batch_draft_cap(b, 12, Some(3)),
            usize::from(wide)
        );
        assert_eq!(Qwen4PeerRuntime::adaptive_batch_draft_cap(b, 8, None), 0);
        assert_eq!(
            crate::qwen4_dflash2::draft_fits_one_launch(b, 1, max_b),
            wide
        );
    }
    for b in 13..=16 {
        assert_eq!(
            Qwen4PeerRuntime::adaptive_batch_draft_cap(b, 16, Some(3)),
            usize::from(extended)
        );
        assert_eq!(Qwen4PeerRuntime::adaptive_batch_draft_cap(b, 12, None), 0);
        assert_eq!(
            crate::qwen4_dflash2::draft_fits_one_launch(b, 1, max_b),
            extended
        );
    }
    for b in 17..=24 {
        assert_eq!(
            Qwen4PeerRuntime::adaptive_batch_draft_cap(b, 24, Some(3)),
            usize::from(spec24)
        );
        assert_eq!(Qwen4PeerRuntime::adaptive_batch_draft_cap(b, 16, None), 0);
        assert_eq!(
            crate::qwen4_dflash2::draft_fits_one_launch(b, 1, max_b),
            spec24
        );
    }
    assert!(!crate::qwen4_dflash2::draft_fits_one_launch(17, 1, 16));
    assert!(crate::qwen4_dflash2::draft_fits_one_launch(17, 1, 24));
    assert!(crate::qwen4_dflash2::draft_fits_one_launch(24, 1, 24));
    assert!(!crate::qwen4_dflash2::draft_fits_one_launch(25, 1, 24));
    assert!(!crate::qwen4_dflash2::draft_fits_one_launch(17, 2, 24));
    assert!(!crate::qwen4_dflash2::draft_fits_one_launch(12, 3, 16));
    assert!(crate::qwen4_dflash2::draft_fits_one_launch(4, 7, 6));
    assert!(crate::qwen4_dflash2::draft_fits_one_launch(5, 5, 6));
    assert!(crate::qwen4_dflash2::draft_fits_one_launch(6, 4, 6));
    assert!(!crate::qwen4_dflash2::draft_fits_one_launch(9, 4, 16));
}

#[test]
fn spec16_and_spec24_preserve_smaller_shapes_and_row_storage() {
    use crate::qwen4::{
        batch_draft_limit_for, spec_lane_cap, verify_row_capacity_for, verify_snap_capacity_for,
    };
    // Legacy K4 storage & row bounds (BARBATOS_QWEN4_BATCH_SPEC_K8=0)
    for (wide, extended, spec24, expected, exp_rows, exp_snaps) in [
        (false, false, false, 6, 24, 18),
        (false, true, false, 6, 24, 18),
        (false, false, true, 6, 24, 18),
        (false, true, true, 6, 24, 18),
        (true, false, false, 12, 24, 18),
        (true, false, true, 12, 24, 18),
        (true, true, false, 16, 32, 18),
        (true, true, true, 24, 48, 24),
    ] {
        let max_b = spec_lane_cap(wide, extended, spec24);
        assert_eq!(max_b, expected);
        assert_eq!(verify_row_capacity_for(max_b, false, false), exp_rows);
        assert_eq!(verify_snap_capacity_for(max_b, false, false), exp_snaps);
    }
    // K8 with verify32 available: >= 32 rows and 28 snaps (covers B=4, K=8 -> 32r / 28s)
    assert_eq!(verify_row_capacity_for(6, true, true), 32);
    assert_eq!(verify_row_capacity_for(12, true, true), 32);
    assert_eq!(verify_row_capacity_for(16, true, true), 32);
    assert_eq!(verify_row_capacity_for(24, true, true), 48);
    for max_b in [6, 12, 16, 24] {
        assert_eq!(verify_snap_capacity_for(max_b, true, true), 28);
    }
    // K8 without verify32: 24r / 21s for max_b<=12, 32r / 21s for max_b=16, 48r / 24s for max_b=24
    assert_eq!(verify_row_capacity_for(6, true, false), 24);
    assert_eq!(verify_snap_capacity_for(6, true, false), 21);
    assert_eq!(verify_snap_capacity_for(24, true, false), 24);

    for (k8, v32) in [(false, false), (true, false), (true, true)] {
        for b in 2..=12 {
            assert_eq!(
                batch_draft_limit_for(b, 16, k8, v32),
                batch_draft_limit_for(b, 12, k8, v32)
            );
            assert_eq!(
                batch_draft_limit_for(b, 24, k8, v32),
                batch_draft_limit_for(b, 12, k8, v32)
            );
        }
        for b in 13..=16 {
            assert_eq!(
                batch_draft_limit_for(b, 24, k8, v32),
                batch_draft_limit_for(b, 16, k8, v32)
            );
            assert_eq!(batch_draft_limit_for(b, 24, k8, v32), 1);
        }
        for b in 17..=24 {
            assert_eq!(batch_draft_limit_for(b, 16, k8, v32), 0);
            assert_eq!(batch_draft_limit_for(b, 24, k8, v32), 1);
        }
        assert_eq!(batch_draft_limit_for(usize::MAX, usize::MAX, k8, v32), 0);
        assert_eq!(batch_draft_limit_for(25, usize::MAX, k8, v32), 0);
    }
}

#[test]
fn mixed_spec_eligibility_and_fallback() {
    use crate::qwen4::speculative::mixed_spec_draft_count;

    // Opt-in flag OFF always falls back to K=1 mixed path.
    assert_eq!(
        mixed_spec_draft_count(false, 4, 256, 16, 16, 2048, 3, None, true, true),
        0
    );
    // Precondition failures cleanly fall back to 0.
    assert_eq!(
        mixed_spec_draft_count(true, 4, 256, 16, 16, 2048, 3, None, false, true),
        0
    );
    assert_eq!(
        mixed_spec_draft_count(true, 4, 256, 16, 16, 2048, 3, None, true, false),
        0
    );
    assert_eq!(
        mixed_spec_draft_count(true, 4, 256, 16, 16, 2048, 0, None, true, true),
        0
    );
    assert_eq!(
        mixed_spec_draft_count(true, 0, 256, 16, 16, 2048, 3, None, true, true),
        0
    );
    assert_eq!(
        mixed_spec_draft_count(true, 4, 0, 16, 16, 2048, 3, None, true, true),
        0
    );
    assert_eq!(
        mixed_spec_draft_count(true, 17, 256, 16, 16, 2048, 3, None, true, true),
        0
    );
    assert_eq!(
        mixed_spec_draft_count(true, 13, 256, 12, 16, 2048, 3, None, true, true),
        0
    );

    // Eligible B=1..=24 tiers match policy caps.
    assert_eq!(
        mixed_spec_draft_count(true, 1, 512, 6, 6, 2048, 7, None, true, true),
        crate::qwen4::qwen4_batch_spec_max_k() - 1
    );
    assert_eq!(
        mixed_spec_draft_count(true, 1, 512, 6, 6, 2048, 2, None, true, true),
        2
    );
    for b in 2..=6 {
        assert_eq!(
            mixed_spec_draft_count(true, b, 512, 6, 6, 2048, 3, None, true, true),
            3
        );
    }
    for b in 7..=8 {
        assert_eq!(
            mixed_spec_draft_count(true, b, 512, 12, 12, 2048, 3, None, true, true),
            2
        );
    }
    for b in 9..=12 {
        assert_eq!(
            mixed_spec_draft_count(true, b, 512, 12, 12, 2048, 3, None, true, true),
            1
        );
    }
    for b in 13..=16 {
        assert_eq!(
            mixed_spec_draft_count(true, b, 512, 16, 16, 2048, 3, None, true, true),
            1
        );
    }
    for b in 17..=24 {
        assert_eq!(
            mixed_spec_draft_count(true, b, 512, 24, 24, 2048, 3, None, true, true),
            1
        );
    }
    // Env override further caps drafts.
    assert_eq!(
        mixed_spec_draft_count(true, 4, 512, 6, 6, 2048, 3, Some(1), true, true),
        1
    );
    assert_eq!(
        mixed_spec_draft_count(true, 4, 512, 6, 6, 2048, 3, Some(0), true, true),
        0
    );

    // Row ceiling gracefully steps down drafts, then falls back to 0 when P + B*2 > max_exec_rows.
    // B=4, max_exec_rows=2048: n=3 -> 16 rows, n=2 -> 12 rows, n=1 -> 8 rows.
    assert_eq!(
        mixed_spec_draft_count(true, 4, 2032, 6, 6, 2048, 3, None, true, true),
        3
    );
    assert_eq!(
        mixed_spec_draft_count(true, 4, 2036, 6, 6, 2048, 3, None, true, true),
        2
    );
    assert_eq!(
        mixed_spec_draft_count(true, 4, 2040, 6, 6, 2048, 3, None, true, true),
        1
    );
    assert_eq!(
        mixed_spec_draft_count(true, 4, 2041, 6, 6, 2048, 3, None, true, true),
        0
    );
}

#[test]
fn eviction_victim_score_protects_hot_large_conversations() {
    let tiny_old = Qwen4PeerRuntime::eviction_victim_score(796, 1200, 0, true);
    let tiny_new = Qwen4PeerRuntime::eviction_victim_score(1247, 30, 0, true);
    let stale_mid = Qwen4PeerRuntime::eviction_victim_score(30_000, 900, 0, true);
    let warm_small = Qwen4PeerRuntime::eviction_victim_score(16_000, 240, 0, true);
    let hot_huge = Qwen4PeerRuntime::eviction_victim_score(150_000, 5, 0, true);
    // Oldest tiny slot evicted first, then newer tiny, then stale large, then older small active,
    // and hot 150K conversation protected last.
    assert!(tiny_old < tiny_new);
    assert!(tiny_new < stale_mid);
    assert!(stale_mid < warm_small);
    assert!(warm_small < hot_huge);
}

#[test]
fn prefill_reply_guard_wakes_submitter_on_leader_panic() {
    let reply = ReplySlot::new_for_current_thread();
    let req = Qwen4PrefillChunkReq {
        slot_ptr: std::ptr::null_mut(),
        tokens_ptr: std::ptr::null(),
        tokens_len: 0,
        passes: 1,
        is_background: false,
        reply: Arc::clone(&reply),
    };
    let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let _guard = PrefillReplyGuard(Some(req));
        panic!("simulated leader panic during piggyback");
    }));
    assert!(panic_res.is_err());

    assert!(reply.is_ready());
    let res = reply.take_ready();
    assert!(res.is_err());
    assert!(res.err().unwrap().to_string().contains("panicked"));
}

#[test]
fn prefill_reply_guard_unparks_blocked_worker_thread_on_leader_panic() {
    let (tx, rx) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        let reply = ReplySlot::<()>::new_for_current_thread();
        let req = Qwen4PrefillChunkReq {
            slot_ptr: std::ptr::null_mut(),
            tokens_ptr: std::ptr::null(),
            tokens_len: 0,
            passes: 1,
            is_background: false,
            reply: Arc::clone(&reply),
        };
        tx.send(req).unwrap();
        reply.wait()
    });
    let req = rx.recv().unwrap();
    // Give the worker thread a moment to park before simulating leader panic.
    std::thread::sleep(std::time::Duration::from_millis(2));
    let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let _guard = PrefillReplyGuard(Some(req));
        panic!("simulated cross-thread leader panic");
    }));
    assert!(panic_res.is_err());
    let worker_res = worker.join().unwrap();
    assert!(worker_res.is_err());
    assert!(worker_res.unwrap_err().to_string().contains("panicked"));
}

/// Lightweight CPU harness mirroring `Qwen4PeerRuntime`'s dedicated `"qwen4-batch-driver"`
/// state machine (`ReplySlot` park/unpark + selective `wake_target` + lock-free adaptive spin +
/// `catch_unwind` recovery + clean `Drop` join) so 64-thread concurrency, panic recovery,
/// thread-leak-free shutdown, and scheduling latency can be verified without loading a 35B model.
struct MockAsyncBatchDriver {
    q: Arc<std::sync::Mutex<MockDriverQueue>>,
    cv: Arc<std::sync::Condvar>,
    queued_len: Arc<std::sync::atomic::AtomicUsize>,
    decoding_turns: Arc<std::sync::atomic::AtomicUsize>,
    shutdown: Arc<std::sync::atomic::AtomicBool>,
    driver_exited: Arc<std::sync::atomic::AtomicBool>,
    steps_executed: Arc<std::sync::atomic::AtomicUsize>,
    handle: parking_lot::Mutex<Option<std::thread::JoinHandle<()>>>,
}

struct MockDriverReq {
    lane_id: u32,
    token: u32,
    reply: Arc<ReplySlot<u32>>,
}

struct MockReplyGuard(Vec<MockDriverReq>);
impl Drop for MockReplyGuard {
    fn drop(&mut self) {
        for req in self.0.drain(..) {
            req.reply
                .complete(Err("qwen4 batch leader panicked".to_string()));
        }
    }
}

struct MockDriverQueue {
    driver_idle: bool,
    driver_coalescing: bool,
    wake_target: usize,
    shutdown: bool,
    queue: std::collections::VecDeque<MockDriverReq>,
}

impl MockAsyncBatchDriver {
    fn new(max_b: usize, panic_on_step: Arc<std::sync::atomic::AtomicUsize>) -> Self {
        let q = Arc::new(std::sync::Mutex::new(MockDriverQueue {
            driver_idle: false,
            driver_coalescing: false,
            wake_target: 0,
            shutdown: false,
            queue: std::collections::VecDeque::with_capacity(max_b),
        }));
        let cv = Arc::new(std::sync::Condvar::new());
        let queued_len = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let decoding_turns = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let shutdown = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let driver_exited = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let steps_executed = Arc::new(std::sync::atomic::AtomicUsize::new(0));

        let q_d = Arc::clone(&q);
        let cv_d = Arc::clone(&cv);
        let qlen_d = Arc::clone(&queued_len);
        let dec_d = Arc::clone(&decoding_turns);
        let shut_d = Arc::clone(&shutdown);
        let exited_d = Arc::clone(&driver_exited);
        let steps_d = Arc::clone(&steps_executed);
        let handle = std::thread::Builder::new()
            .name("qwen4-mock-driver".to_string())
            .spawn(move || {
                use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
                let mut last_b = 0usize;
                loop {
                    if last_b >= 2 && !shut_d.load(Acquire) {
                        let spin_deadline =
                            std::time::Instant::now() + std::time::Duration::from_micros(80);
                        loop {
                            if shut_d.load(Acquire) {
                                break;
                            }
                            let dec_cur = dec_d.load(Acquire);
                            if dec_cur < 2 {
                                break;
                            }
                            let target = dec_cur.clamp(1, max_b);
                            if qlen_d.load(Acquire) >= target {
                                break;
                            }
                            if std::time::Instant::now() >= spin_deadline {
                                break;
                            }
                            std::hint::spin_loop();
                        }
                    }

                    let batch = {
                        let mut st = q_d.lock().unwrap_or_else(|e| e.into_inner());
                        while !st.shutdown && st.queue.is_empty() {
                            st.driver_idle = true;
                            st = cv_d.wait(st).unwrap_or_else(|e| e.into_inner());
                        }
                        st.driver_idle = false;
                        if st.shutdown {
                            for r in st.queue.drain(..) {
                                r.reply.complete(Err("shutdown".to_string()));
                            }
                            qlen_d.store(0, Release);
                            break;
                        }
                        let dec_now = dec_d.load(Acquire).clamp(1, max_b);
                        if st.queue.len() < dec_now {
                            let deadline = std::time::Instant::now()
                                + std::time::Duration::from_micros(1500);
                            loop {
                                let target = dec_d.load(Acquire).clamp(1, max_b);
                                if st.queue.len() >= target || st.shutdown {
                                    break;
                                }
                                let now = std::time::Instant::now();
                                if now >= deadline {
                                    break;
                                }
                                st.driver_coalescing = true;
                                st.wake_target = target;
                                let (new_st, res) = cv_d
                                    .wait_timeout(st, deadline - now)
                                    .unwrap_or_else(|e| e.into_inner());
                                st = new_st;
                                if res.timed_out() {
                                    break;
                                }
                            }
                            st.driver_coalescing = false;
                        }
                        let take_n = st.queue.len().min(max_b);
                        let b: Vec<MockDriverReq> = st.queue.drain(..take_n).collect();
                        qlen_d.store(st.queue.len(), Release);
                        b
                    };

                    let step_idx = steps_d.fetch_add(1, Relaxed) + 1;
                    let b_len = batch.len();
                    let should_panic = panic_on_step.load(Acquire) == step_idx;
                    let res =
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                            let mut guard = MockReplyGuard(batch);
                            if should_panic {
                                panic!("simulated driver step panic at step {step_idx}");
                            }
                            for req in guard.0.drain(..) {
                                let out = req.token.wrapping_mul(31).wrapping_add(req.lane_id);
                                req.reply.complete(Ok(out));
                            }
                        }));
                    last_b = if res.is_ok() { b_len } else { 0 };
                }
                exited_d.store(true, Release);
            })
            .unwrap();

        Self {
            q,
            cv,
            queued_len,
            decoding_turns,
            shutdown,
            driver_exited,
            steps_executed,
            handle: parking_lot::Mutex::new(Some(handle)),
        }
    }

    fn submit(&self, lane_id: u32, token: u32) -> Result<u32> {
        use std::sync::atomic::Ordering::Release;
        let reply = ReplySlot::new_for_current_thread();
        {
            let mut st = self.q.lock().unwrap_or_else(|e| e.into_inner());
            if st.shutdown {
                return Err(anyhow::anyhow!("shutdown"));
            }
            st.queue.push_back(MockDriverReq {
                lane_id,
                token,
                reply: Arc::clone(&reply),
            });
            let qlen = st.queue.len();
            self.queued_len.store(qlen, Release);
            if st.driver_idle || (st.driver_coalescing && qlen >= st.wake_target) {
                self.cv.notify_one();
            }
        }
        reply.wait()
    }
}

impl Drop for MockAsyncBatchDriver {
    fn drop(&mut self) {
        self.shutdown
            .store(true, std::sync::atomic::Ordering::Release);
        {
            let mut st = self.q.lock().unwrap_or_else(|e| e.into_inner());
            st.shutdown = true;
            for r in st.queue.drain(..) {
                r.reply.complete(Err("shutdown".to_string()));
            }
            self.queued_len
                .store(0, std::sync::atomic::Ordering::Release);
            self.cv.notify_all();
        }
        if let Some(h) = self.handle.lock().take() {
            if h.thread().id() != std::thread::current().id() {
                let _ = h.join();
            }
        }
    }
}

#[test]
fn async_driver_64_threads_zero_deadlock_and_exact_per_lane_replies() {
    const N_LANES: usize = 64;
    const STEPS: u32 = 80;
    let driver = Arc::new(MockAsyncBatchDriver::new(
        N_LANES,
        Arc::new(std::sync::atomic::AtomicUsize::new(0)),
    ));
    driver
        .decoding_turns
        .store(N_LANES, std::sync::atomic::Ordering::Release);
    let barrier = Arc::new(std::sync::Barrier::new(N_LANES));

    let mut handles = Vec::with_capacity(N_LANES);
    for lane in 0..N_LANES as u32 {
        let drv = Arc::clone(&driver);
        let bar = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            bar.wait();
            let mut tok = lane + 100;
            for _ in 0..STEPS {
                let expected = tok.wrapping_mul(31).wrapping_add(lane);
                let got = drv.submit(lane, tok).expect("batch step must succeed");
                assert_eq!(got, expected);
                tok = got;
            }
            drv.decoding_turns
                .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
            let _g = drv.q.lock().unwrap_or_else(|e| e.into_inner());
            drv.cv.notify_all();
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    assert!(
        driver
            .steps_executed
            .load(std::sync::atomic::Ordering::Relaxed)
            >= STEPS as usize
    );
}

#[test]
fn async_driver_recovers_from_leader_panic_and_wakes_all_64_waiters() {
    const N_LANES: usize = 64;
    let panic_step = Arc::new(std::sync::atomic::AtomicUsize::new(1));
    let driver = Arc::new(MockAsyncBatchDriver::new(N_LANES, Arc::clone(&panic_step)));
    driver
        .decoding_turns
        .store(N_LANES, std::sync::atomic::Ordering::Release);
    let bar1 = Arc::new(std::sync::Barrier::new(N_LANES));
    let bar2 = Arc::new(std::sync::Barrier::new(N_LANES));
    let err_count = Arc::new(std::sync::atomic::AtomicUsize::new(0));

    let mut handles = Vec::with_capacity(N_LANES);
    for lane in 0..N_LANES as u32 {
        let drv = Arc::clone(&driver);
        let b1 = Arc::clone(&bar1);
        let b2 = Arc::clone(&bar2);
        let ec = Arc::clone(&err_count);
        handles.push(std::thread::spawn(move || {
            b1.wait();
            // Round 1: step 1 panics; every follower in step 1 must wake with error (no hang!).
            let r1 = drv.submit(lane, 7);
            if let Err(e) = r1 {
                assert!(e.to_string().contains("panicked"));
                ec.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            // Wait for all 64 threads to clear round 1, then verify round 2 succeeds cleanly!
            b2.wait();
            let r2 = drv
                .submit(lane, 42)
                .expect("driver must recover after panic");
            assert_eq!(r2, 42u32.wrapping_mul(31).wrapping_add(lane));
            drv.decoding_turns
                .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
            let _g = drv.q.lock().unwrap_or_else(|e| e.into_inner());
            drv.cv.notify_all();
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    assert!(
        err_count.load(std::sync::atomic::Ordering::Relaxed) >= 1,
        "at least one lane must observe the simulated step-1 panic"
    );
}

#[test]
fn async_driver_clean_drop_shutdown_joins_without_thread_leak() {
    for round in 0..8 {
        let driver =
            MockAsyncBatchDriver::new(64, Arc::new(std::sync::atomic::AtomicUsize::new(0)));
        let exited = Arc::clone(&driver.driver_exited);
        if round % 2 == 1 {
            driver
                .decoding_turns
                .store(1, std::sync::atomic::Ordering::Release);
            assert_eq!(driver.submit(3, 10).unwrap(), 10 * 31 + 3);
            driver
                .decoding_turns
                .store(0, std::sync::atomic::Ordering::Release);
        }
        drop(driver);
        assert!(
            exited.load(std::sync::atomic::Ordering::Acquire),
            "driver thread must exit and be joined cleanly on Drop (round {round})"
        );
    }
}

#[test]
fn bench_64_thread_scheduler_roundtrip_overhead() {
    const N_LANES: usize = 64;
    const STEPS: u32 = 120;

    // 1. Legacy baseline: shared `batch_cv.notify_all()` on every enqueue + caller-elected
    //    `LeaderGuard` re-election on every step + all 63 followers re-acquiring `batch_q`.
    struct LegacyReq {
        lane_id: u32,
        token: u32,
        reply: Arc<(std::sync::atomic::AtomicBool, std::sync::Mutex<Option<u32>>)>,
    }
    struct LegacyQueue {
        leader_active: bool,
        queue: std::collections::VecDeque<LegacyReq>,
    }
    let legacy_q = Arc::new(std::sync::Mutex::new(LegacyQueue {
        leader_active: false,
        queue: std::collections::VecDeque::with_capacity(N_LANES),
    }));
    let legacy_cv = Arc::new(std::sync::Condvar::new());
    let legacy_dec = Arc::new(std::sync::atomic::AtomicUsize::new(N_LANES));
    let bar_leg = Arc::new(std::sync::Barrier::new(N_LANES));
    let t_leg_start = std::time::Instant::now();
    {
        let mut hs = Vec::with_capacity(N_LANES);
        for lane in 0..N_LANES as u32 {
            let q = Arc::clone(&legacy_q);
            let cv = Arc::clone(&legacy_cv);
            let dec = Arc::clone(&legacy_dec);
            let bar = Arc::clone(&bar_leg);
            hs.push(std::thread::spawn(move || {
                bar.wait();
                let mut tok = lane;
                for _ in 0..STEPS {
                    let reply = Arc::new((
                        std::sync::atomic::AtomicBool::new(false),
                        std::sync::Mutex::new(None),
                    ));
                    let mut st = q.lock().unwrap();
                    st.queue.push_back(LegacyReq {
                        lane_id: lane,
                        token: tok,
                        reply: Arc::clone(&reply),
                    });
                    cv.notify_all();
                    loop {
                        if reply.0.load(std::sync::atomic::Ordering::Acquire) {
                            drop(st);
                            tok = reply.1.lock().unwrap().take().unwrap();
                            break;
                        }
                        if !st.leader_active {
                            st.leader_active = true;
                            let target = dec
                                .load(std::sync::atomic::Ordering::Relaxed)
                                .clamp(1, N_LANES);
                            let deadline =
                                std::time::Instant::now() + std::time::Duration::from_millis(2);
                            while st.queue.len() < target {
                                let now = std::time::Instant::now();
                                if now >= deadline {
                                    break;
                                }
                                let (nst, res) = cv.wait_timeout(st, deadline - now).unwrap();
                                st = nst;
                                if res.timed_out() {
                                    break;
                                }
                            }
                            let batch: Vec<LegacyReq> = st.queue.drain(..).collect();
                            drop(st);
                            for r in batch {
                                let out = r.token.wrapping_mul(31).wrapping_add(r.lane_id);
                                *r.reply.1.lock().unwrap() = Some(out);
                                r.reply.0.store(true, std::sync::atomic::Ordering::Release);
                            }
                            st = q.lock().unwrap();
                            st.leader_active = false;
                            cv.notify_all();
                        } else {
                            st = cv.wait(st).unwrap();
                        }
                    }
                }
                dec.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
                cv.notify_all();
            }));
        }
        for h in hs {
            h.join().unwrap();
        }
    }
    let legacy_us_per_step = t_leg_start.elapsed().as_secs_f64() * 1e6 / (STEPS as f64);

    // 2. New dedicated batch driver + per-request `ReplySlot` park/unpark + selective wakeup.
    let driver = Arc::new(MockAsyncBatchDriver::new(
        N_LANES,
        Arc::new(std::sync::atomic::AtomicUsize::new(0)),
    ));
    driver
        .decoding_turns
        .store(N_LANES, std::sync::atomic::Ordering::Release);
    let bar_new = Arc::new(std::sync::Barrier::new(N_LANES));
    let t_new_start = std::time::Instant::now();
    {
        let mut hs = Vec::with_capacity(N_LANES);
        for lane in 0..N_LANES as u32 {
            let drv = Arc::clone(&driver);
            let bar = Arc::clone(&bar_new);
            hs.push(std::thread::spawn(move || {
                bar.wait();
                let mut tok = lane;
                for _ in 0..STEPS {
                    tok = drv.submit(lane, tok).unwrap();
                }
                drv.decoding_turns
                    .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
                let _g = drv.q.lock().unwrap_or_else(|e| e.into_inner());
                drv.cv.notify_all();
            }));
        }
        for h in hs {
            h.join().unwrap();
        }
    }
    let new_us_per_step = t_new_start.elapsed().as_secs_f64() * 1e6 / (STEPS as f64);
    let speedup = legacy_us_per_step / new_us_per_step.max(1e-3);
    eprintln!(
        "[qwen4-sched-bench C={N_LANES} steps={STEPS}] legacy={legacy_us_per_step:.1} us/step vs async_driver={new_us_per_step:.1} us/step ({speedup:.2}x faster)"
    );
    // Dedicated driver + per-request park/unpark must avoid the O(B^2) condvar stampede.
    assert!(
        new_us_per_step < legacy_us_per_step,
        "expected async_driver ({new_us_per_step:.1} us/step) < legacy ({legacy_us_per_step:.1} us/step)"
    );
}

#[test]
fn batch_step_handle_drop_waits_for_driver_completion_when_callback_panics() {
    let reply = ReplySlot::<Qwen4BatchReply>::new_for_current_thread();
    let driver_done = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let reply_bg = Arc::clone(&reply);
    let done_bg = Arc::clone(&driver_done);

    // Simulate a GPU batch driver that finishes 8ms after enqueue, while the worker's
    // overlapping `on_delta` callback panics immediately.
    let bg = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(8));
        done_bg.store(true, std::sync::atomic::Ordering::Release);
        reply_bg.complete(Ok(Qwen4BatchReply::SingleTok(77)));
    });

    let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let _handle = BatchStepHandle::async_ready(reply);
        panic!("simulated on_delta callback panic during overlap");
    }));
    assert!(panic_res.is_err());
    // `BatchStepHandle::drop` MUST have waited for the driver to finish before unwinding!
    assert!(
        driver_done.load(std::sync::atomic::Ordering::Acquire),
        "BatchStepHandle::drop must block until GPU driver completes before releasing slot/history borrows"
    );
    bg.join().unwrap();
}
