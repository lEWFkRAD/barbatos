//! The live worker loop over real HTTP, on a made-up model instead of a GPU.

use super::*;
use barbatos_core::glimmer::executor::plan_prefix_admit;
use barbatos_core::glimmer::{
    commit_step, GlimmerSlotPool, GlimmerSlotRuntime, GlimmerSlotState, GlimmerStopConfig,
    GLIMMER_MIN_PREFIX_REUSE,
};
use tokio::net::TcpStream;

const CTX: usize = 32_768;

/// Picks the next token from everything in the slot's cache and the number of tokens generated
/// so far, so a wrongly reused cache can change the answer.
type Model = Box<dyn Fn(&[i32], usize) -> i32 + Send>;

/// Runs the real slot pool, step planner and prefix reuse.
struct FakeExecutor {
    pool: GlimmerSlotPool,
    cache: Vec<Vec<i32>>,
    model: Model,
    step_time: Duration,
    fail_next_step: Arc<AtomicBool>,
    /// Let a turn wait for a running one that reads the start of the same prompt.
    share_prefill: bool,
    memory: Arc<FakeMemory>,
}

/// GPU memory for the KV cache, as far as the worker sees it.
#[derive(Default)]
struct FakeMemory {
    /// No prompt can start beside a running turn.
    full: AtomicBool,
    /// The next step ends the last turn that is writing, for lack of memory.
    starve: AtomicBool,
}

impl TurnExecutor for FakeExecutor {
    fn has_slot(&self) -> bool {
        self.pool.free_slot().is_some()
    }

    fn has_room(&self, _prompt_tokens: usize) -> bool {
        !self.memory.full.load(Ordering::Relaxed)
    }

    fn admit(&mut self, req: GlimmerEngineRequest) -> Result<(usize, usize)> {
        let prompt = &req.prompt_tokens;
        let min = GLIMMER_MIN_PREFIX_REUSE;
        let plan = plan_prefix_admit(&self.pool, prompt, false, true, None, 2048, 6144, min)?;
        if let Some(donor) = plan.donor {
            self.cache[plan.slot] = self.cache[donor.slot][..plan.start_pos].to_vec();
        }
        let greedy = CoreSamplingParams::greedy();
        self.pool
            .admit_at(plan.slot, prompt, greedy, req.max_tokens, plan.start_pos)?;
        Ok((plan.slot, plan.start_pos))
    }

    fn should_wait(&self, req: &GlimmerEngineRequest) -> bool {
        self.share_prefill
            && self
                .pool
                .should_wait_for_shared_prefill(&req.prompt_tokens, 256, 2048, 6144)
    }

    fn step(&mut self) -> Result<GlimmerStepOutput> {
        std::thread::sleep(self.step_time);
        if self.fail_next_step.swap(false, Ordering::Relaxed) {
            bail!("made-up failure");
        }
        let mut starved = Vec::new();
        if self.memory.starve.swap(false, Ordering::Relaxed) {
            let writing = |s: &&GlimmerSlotRuntime| s.state == GlimmerSlotState::Decode;
            starved.extend(self.pool.slots.iter().rfind(writing).map(|s| s.slot_id));
            starved.iter().for_each(|&slot| self.cancel(slot));
        }
        let batch = self.pool.plan_with_max_chunk(256, 64, 64);
        let mut sampled = Vec::new();
        for row in &batch.rows {
            let cache = &mut self.cache[row.slot];
            cache.truncate(row.pos as usize);
            assert_eq!(cache.len(), row.pos as usize, "hole in the cache");
            cache.push(row.token);
            if row.sample {
                let generated = self.pool.slots[row.slot].generated.len();
                sampled.push((self.model)(cache, generated));
            }
        }
        let stop = GlimmerStopConfig::from_geometry(&GlimmerGeometry {
            eom_token_id: 200_007, // as in the live model pack
            ..sample_geometry()
        });
        let outputs = commit_step(&mut self.pool.slots, &batch, &sampled, &stop, CTX)?;
        Ok(GlimmerStepOutput {
            outputs,
            starved,
            ..Default::default()
        })
    }

    fn cancel(&mut self, slot: usize) {
        self.pool.finish(slot, GlimmerStopReason::Cancelled);
    }

    fn release(&mut self, slot: usize) {
        self.pool.release(slot);
        self.cache[slot].clear();
    }

    fn probe(&mut self, _tokens: &[i32], _top_k: usize) -> Result<GlimmerHiddenProbeSummary> {
        bail!("no probe")
    }

    fn load_overlay(&mut self, _path: &Path) -> Result<DenseOverlayInfo> {
        bail!("no overlays")
    }

    fn publish(&self, counters: &GlimmerLiveCounters) {
        let st = self.pool.stats();
        counters.active_turns.store(st.active, Ordering::Relaxed);
        counters
            .prefilling_turns
            .store(st.prefill, Ordering::Relaxed);
        counters.decoding_turns.store(st.decode, Ordering::Relaxed);
        counters.kv_paged.store(true, Ordering::Relaxed);
    }

    fn shutdown(&mut self) {}
}

struct Rig {
    engine: Arc<LiveGlimmerEngine>,
    addr: SocketAddr,
    fail_next_step: Arc<AtomicBool>,
    memory: Arc<FakeMemory>,
    worker: std::sync::Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl Rig {
    fn new(
        tokenizer: &Arc<GlimmerTokenizer>,
        slots: usize,
        step_ms: u64,
        model: impl Fn(&[i32], usize) -> i32 + Send + 'static,
    ) -> Self {
        Self::with(tokenizer, slots, step_ms, model, false)
    }

    fn with(
        tokenizer: &Arc<GlimmerTokenizer>,
        slots: usize,
        step_ms: u64,
        model: impl Fn(&[i32], usize) -> i32 + Send + 'static,
        share_prefill: bool,
    ) -> Self {
        let fail_next_step = Arc::new(AtomicBool::new(false));
        let memory = Arc::new(FakeMemory::default());
        let exec = FakeExecutor {
            pool: GlimmerSlotPool::new(slots, CTX),
            cache: vec![Vec::new(); slots],
            model: Box::new(model),
            step_time: Duration::from_millis(step_ms),
            fail_next_step: Arc::clone(&fail_next_step),
            share_prefill,
            memory: Arc::clone(&memory),
        };
        let counters = Arc::new(GlimmerLiveCounters::default());
        let (job_tx, job_rx) = std::sync::mpsc::channel();
        let (tok, worker_counters) = (Arc::clone(tokenizer), Arc::clone(&counters));
        let worker =
            std::thread::spawn(move || run_live_glimmer_worker(exec, tok, job_rx, worker_counters));
        let engine = Arc::new(LiveGlimmerEngine {
            model_id: "fake".to_string(),
            max_slots: slots,
            max_ctx: CTX,
            prefill_chunk: 64,
            kv_format: String::new(),
            graphs_enabled: false,
            dflash2_configured: false,
            ablation_enabled: false,
            ablation_rank: 0,
            ablation_recipe: String::new(),
            tokenizer: Arc::clone(tokenizer),
            job_tx,
            counters,
            overlay_registry: Arc::new(DenseOverlayRegistry::new()),
            started_at: Instant::now(),
            saving_worker: None,
        });
        let (addr, _) = spawn_server(build_glimmer_router(engine.clone()));
        Self {
            engine,
            addr,
            fail_next_step,
            memory,
            worker: std::sync::Mutex::new(Some(worker)),
        }
    }

    fn sessions(&self) -> GlimmerSessionsTelemetry {
        self.engine.telemetry().sessions
    }

    async fn wait_until(&self, what: &str, done: impl Fn(&GlimmerSessionsTelemetry) -> bool) {
        let start = Instant::now();
        while !done(&self.sessions()) {
            let now = self.sessions();
            assert!(start.elapsed().as_secs() < 10, "still not {what}: {now:?}");
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    }

    /// Send a chat request and leave the connection open.
    async fn open(&self, body: &Value) -> TcpStream {
        let mut client = TcpStream::connect(self.addr).await.unwrap();
        let body = body.to_string();
        let len = body.len();
        let request = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\
             Content-Type: application/json\r\nContent-Length: {len}\r\n\r\n{body}"
        );
        client.write_all(request.as_bytes()).await.unwrap();
        client
    }

    async fn ask(&self, body: &Value) -> Answer {
        let raw = http_post_raw(self.addr, "/v1/chat/completions", &body.to_string()).await;
        Answer::read(&raw, body["stream"] == true)
    }
}

/// The parts of a reply that streaming and plain requests have in common.
#[derive(Debug, Default, PartialEq)]
struct Answer {
    content: String,
    reasoning: String,
    finish: String,
    completion_tokens: u64,
    cached_tokens: u64,
    error: bool,
}

impl Answer {
    fn read(raw: &str, stream: bool) -> Self {
        let (status, payload) = strip_http_headers_and_unchunk(raw);
        let parts = if stream {
            parse_sse_payloads(&payload)
        } else {
            vec![serde_json::from_str(&payload).unwrap()]
        };
        let mut a = Answer {
            error: status != 200,
            ..Default::default()
        };
        for part in parts {
            a.error |= !part["error"].is_null();
            let choice = &part["choices"][0];
            let text = &choice[if stream { "delta" } else { "message" }];
            a.content += text["content"].as_str().unwrap_or("");
            a.reasoning += text["reasoning_content"].as_str().unwrap_or("");
            a.finish += choice["finish_reason"].as_str().unwrap_or("");
            let usage = &part["usage"];
            a.completion_tokens += usage["completion_tokens"].as_u64().unwrap_or(0);
            let details = &usage["prompt_tokens_details"];
            a.cached_tokens += details["cached_tokens"].as_u64().unwrap_or(0);
        }
        a
    }
}

fn chat(content: &str, stream: bool) -> Value {
    json!({
        "messages": [{ "role": "user", "content": content }],
        "stream": stream,
        "stream_options": { "include_usage": true },
        "reasoning_effort": "none",
        "max_tokens": 20_000,
    })
}

/// A model that says `text` and ends its turn.
fn says(tokenizer: &GlimmerTokenizer, text: &str) -> impl Fn(&[i32], usize) -> i32 + Clone {
    let reply = tokenizer.encode(&format!("{text}<|eot|>"), true);
    move |_: &[i32], generated: usize| reply[generated] as i32
}

/// A model that says `len` words and ends its turn. Each word depends on all the text before
/// it. That also keeps the words from repeating, which would make the engine end the turn.
fn babbles(tokenizer: &GlimmerTokenizer, len: usize) -> impl Fn(&[i32], usize) -> i32 {
    let words = tokenizer.encode(" red blue green gold grey pink teal plum lime rust", true);
    let end = tokenizer.encode("<|eot|>", true)[0] as i32;
    move |cache: &[i32], generated: usize| {
        if generated == len {
            return end;
        }
        let mix = |h: usize, &t: &i32| (h ^ t as usize).wrapping_mul(0x0100_0000_01b3);
        let hash = cache.iter().fold(0xcbf2_9ce4_8422_2325, mix);
        words[(hash >> 7) % words.len()] as i32
    }
}

/// More words than any test here waits for.
const ENDLESS: usize = usize::MAX;

#[tokio::test(flavor = "multi_thread")]
async fn a_client_that_leaves_frees_its_slot() {
    let Some(tok) = test_tokenizer() else {
        return;
    };
    let rig = Rig::new(&tok, 1, 1, babbles(&tok, ENDLESS));
    for stream in [true, false] {
        // While it reads the prompt, while it writes, and while it waits for a slot.
        let reading = rig.open(&chat(&"tell me ".repeat(9_000), stream)).await;
        rig.wait_until("reading", |s| s.prefilling_turns == 1).await;
        drop(reading);
        rig.wait_until("idle", |s| s.active_turns == 0).await;

        let writing = rig.open(&chat("hi", stream)).await;
        rig.wait_until("writing", |s| s.decoding_turns == 1).await;
        let queued = rig.open(&chat("hello", stream)).await;
        rig.wait_until("queued", |s| s.waiting_turns == 1).await;
        drop(queued);
        rig.wait_until("off the queue", |s| s.waiting_turns == 0)
            .await;
        assert_eq!(rig.sessions().active_turns, 1, "only the queued one left");
        drop(writing);
        rig.wait_until("idle", |s| s.active_turns == 0).await;
    }
    let s = rig.sessions();
    assert_eq!((s.cancelled_turns, s.completed_turns), (6, 0));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_cancelled_prompt_asked_again_gives_the_same_answer() {
    let Some(tok) = test_tokenizer() else {
        return;
    };
    let question = chat(&"why is the sea salty? ".repeat(400), true);
    let cold = Rig::new(&tok, 2, 0, babbles(&tok, 200));
    let cold = cold.ask(&question).await;
    assert_eq!((cold.finish.as_str(), cold.cached_tokens), ("stop", 0));

    for reading in [true, false] {
        let rig = Rig::new(&tok, 2, 4, babbles(&tok, 200));
        let client = rig.open(&question).await;
        if reading {
            rig.wait_until("reading", |s| s.prefilling_turns == 1).await;
            tokio::time::sleep(Duration::from_millis(40)).await;
        } else {
            rig.wait_until("writing", |s| s.decoding_turns == 1).await;
        }
        drop(client);
        rig.wait_until("idle", |s| s.active_turns == 0).await;
        assert_eq!(rig.sessions().cancelled_turns, 1);

        let again = rig.ask(&question).await;
        assert!(again.cached_tokens > 0, "nothing was reused");
        assert_eq!(again.content, cold.content);
        assert_eq!(again.completion_tokens, cold.completion_tokens);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stop_string_ends_the_answer_everywhere() {
    let Some(tok) = test_tokenizer() else {
        return;
    };
    let mut count = "one two three four five six seven eight nine ten eleven twelve".to_string();
    count.extend((13..300).map(|n| format!(" {n}")));
    let text = format!(
        "<|start|>assistant to=self<|message|>count to seven<|eom|>\
         <|start|>assistant to=user<|message|>{count}"
    );
    let whole = tok.encode(&format!("{text}<|eot|>"), true).len() as u64;
    for stream in [true, false] {
        for (stop, want) in [
            (json!(["seven"]), "one two three four five six "),
            (json!("x seven ei"), "one two three four five si"),
            // Never reached. The answer has the start of one in the middle, and of one at its end.
            (json!(["", "twelve!", "299!"]), &count),
        ] {
            let rig = Rig::new(&tok, 1, 1, says(&tok, &text));
            let mut body = chat("count", stream);
            body["stop"] = stop;
            body["reasoning_effort"] = json!("low");
            let a = rig.ask(&body).await;
            assert_eq!(a.content, want, "stream={stream}");
            assert_eq!(a.reasoning, "count to seven", "reasoning is not searched");
            assert_eq!(a.finish, "stop");
            let generated = rig.engine.telemetry().tokens.generated_total;
            assert_eq!(a.completion_tokens, generated, "real token counts");
            assert_eq!(generated == whole, want == count, "stopped early");
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn more_requests_than_slots_all_get_their_own_answer() {
    let Some(tok) = test_tokenizer() else {
        return;
    };
    let alone = Rig::new(&tok, 1, 0, babbles(&tok, 40));
    let busy = Arc::new(Rig::new(&tok, 4, 2, babbles(&tok, 40)));
    let asks: Vec<_> = (0..40)
        .map(|i| {
            let (busy, question) = (Arc::clone(&busy), chat(&format!("job {i}"), i % 2 == 0));
            tokio::spawn(async move { (busy.ask(&question).await, question) })
        })
        .collect();
    busy.wait_until("queueing", |s| s.waiting_turns > 8).await;
    for ask in asks {
        let (got, question) = ask.await.unwrap();
        let want = alone.ask(&question).await;
        assert_eq!(
            (got.content, got.finish),
            (want.content, "stop".to_string())
        );
    }
    let s = busy.sessions();
    let left = (s.active_turns, s.waiting_turns, s.cancelled_turns);
    assert_eq!((s.completed_turns, left), (40, (0, 0, 0)));
}

#[tokio::test(flavor = "multi_thread")]
async fn turns_that_start_alike_read_the_shared_part_once() {
    let Some(tok) = test_tokenizer() else {
        return;
    };
    let shared = "the quick brown fox jumps over the lazy dog ".repeat(120);
    let shared_tokens = tok.encode(&shared, true).len() as u64;
    assert!(shared_tokens > 600, "{shared_tokens}");
    let question = |i: usize| chat(&format!("{shared}question {i}"), i % 2 == 0);
    let alone = Rig::new(&tok, 1, 0, babbles(&tok, 12));
    for share in [false, true] {
        let rig = Arc::new(Rig::with(&tok, 4, 2, babbles(&tok, 12), share));
        let asks: Vec<_> = (0..4)
            .map(|i| {
                let (rig, body) = (Arc::clone(&rig), question(i));
                tokio::spawn(async move { (rig.ask(&body).await, i) })
            })
            .collect();
        let mut cached = Vec::new();
        for ask in asks {
            let (got, i) = ask.await.unwrap();
            let want = alone.ask(&question(i)).await;
            assert_eq!(
                (got.content, got.finish),
                (want.content, "stop".to_string())
            );
            cached.push(got.cached_tokens);
        }
        let copied = cached.iter().filter(|&&c| c + 16 >= shared_tokens).count();
        if share {
            assert_eq!(
                copied, 3,
                "all but the first copy the shared part: {cached:?}"
            );
        }
        assert_eq!(rig.sessions().completed_turns, 4);
    }
}

#[test]
fn the_share_prefill_setting_reads_off_on_and_a_number() {
    let parse = parse_shared_prefill_min_gain;
    for off in [None, Some(""), Some("0"), Some("off"), Some("nonsense")] {
        assert_eq!(parse(off), None, "{off:?}");
    }
    assert_eq!(parse(Some("1")), Some(GLIMMER_SHARED_PREFILL_MIN_GAIN));
    assert_eq!(parse(Some(" 4096 ")), Some(4096));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_failed_step_is_reported_and_frees_its_slots() {
    let Some(tok) = test_tokenizer() else {
        return;
    };
    let rig = Arc::new(Rig::new(&tok, 2, 1, babbles(&tok, ENDLESS)));
    let asks = [true, false].map(|stream| {
        let rig = Arc::clone(&rig);
        tokio::spawn(async move { rig.ask(&chat("a", stream)).await })
    });
    rig.wait_until("both writing", |s| s.decoding_turns == 2)
        .await;
    rig.fail_next_step.store(true, Ordering::Relaxed);
    for ask in asks {
        assert!(ask.await.unwrap().error);
    }

    let mut short = chat("c", false);
    short["max_tokens"] = json!(5);
    for _ in 0..3 {
        let a = rig.ask(&short).await;
        assert!(!a.error, "{a:?}");
        assert_eq!((a.finish.as_str(), a.completion_tokens), ("length", 5));
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_prompt_without_room_waits_but_never_forever() {
    let Some(tok) = test_tokenizer() else {
        return;
    };
    let rig = Rig::new(&tok, 3, 1, babbles(&tok, ENDLESS));
    rig.memory.full.store(true, Ordering::Relaxed);
    // Alone, a prompt starts anyway: nothing would ever make more room for it.
    let first = rig.open(&chat("a", true)).await;
    rig.wait_until("writing", |s| s.decoding_turns == 1).await;
    let second = rig.open(&chat("b", true)).await;
    rig.wait_until("queued", |s| s.waiting_turns == 1).await;
    tokio::time::sleep(Duration::from_millis(50)).await;
    let s = rig.sessions();
    assert_eq!((s.active_turns, s.waiting_turns), (1, 1), "a slot was free");

    // It starts when the running turn ends, or when there is room beside it.
    drop(first);
    rig.wait_until("started", |s| s.waiting_turns == 0 && s.decoding_turns == 1)
        .await;
    let third = rig.open(&chat("c", true)).await;
    rig.wait_until("queued", |s| s.waiting_turns == 1).await;
    rig.memory.full.store(false, Ordering::Relaxed);
    rig.wait_until("both writing", |s| s.decoding_turns == 2)
        .await;
    drop((second, third));
}

#[tokio::test(flavor = "multi_thread")]
async fn turns_that_start_alike_can_wait_for_memory_too() {
    let Some(tok) = test_tokenizer() else {
        return;
    };
    let shared = "the quick brown fox jumps over the lazy dog ".repeat(120);
    let shared_tokens = tok.encode(&shared, true).len() as u64;
    let question = |i: usize| {
        let mut body = chat(&format!("{shared}question {i}"), i % 2 == 0);
        body["max_tokens"] = json!(12);
        body
    };
    let alone = Rig::new(&tok, 1, 0, babbles(&tok, ENDLESS));
    for room_comes_back in [false, true] {
        let rig = Arc::new(Rig::with(&tok, 4, 2, babbles(&tok, ENDLESS), true));
        rig.memory.full.store(true, Ordering::Relaxed);
        let mut running = Some(rig.open(&chat("something else", true)).await);
        rig.wait_until("writing", |s| s.decoding_turns == 1).await;
        let asks = [0, 1, 2].map(|i| {
            let (rig, body) = (Arc::clone(&rig), question(i));
            tokio::spawn(async move { rig.ask(&body).await })
        });
        rig.wait_until("queued", |s| s.waiting_turns == 3).await;
        if room_comes_back {
            // One reads the shared part while the others wait for it.
            rig.memory.full.store(false, Ordering::Relaxed);
        } else {
            // One after the other.
            running = None;
        }
        let mut cached = Vec::new();
        for (i, ask) in asks.into_iter().enumerate() {
            let got = ask.await.unwrap();
            let want = alone.ask(&question(i)).await;
            assert_eq!(
                (got.content, got.finish),
                (want.content, "length".to_string())
            );
            cached.push(got.cached_tokens);
        }
        let copied = cached.iter().filter(|&&c| c + 16 >= shared_tokens).count();
        assert_eq!(copied, 2, "all but the first copy: {cached:?}");
        assert_eq!(rig.sessions().waiting_turns, 0);
        drop(running);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_chat_that_runs_out_of_memory_ends_alone() {
    let Some(tok) = test_tokenizer() else {
        return;
    };
    for stream in [true, false] {
        let rig = Arc::new(Rig::new(&tok, 2, 1, babbles(&tok, ENDLESS)));
        let other = rig.open(&chat("a", true)).await;
        rig.wait_until("writing", |s| s.decoding_turns == 1).await;
        let asking = Arc::clone(&rig);
        let ask = tokio::spawn(async move { asking.ask(&chat("b", stream)).await });
        rig.wait_until("both writing", |s| s.decoding_turns == 2)
            .await;
        rig.memory.starve.store(true, Ordering::Relaxed);
        assert!(ask.await.unwrap().error, "stream={stream}");

        let s = rig.sessions();
        assert_eq!(
            (s.decoding_turns, s.cancelled_turns),
            (1, 0),
            "the other one"
        );
        let mut short = chat("c", stream);
        short["max_tokens"] = json!(5);
        let a = rig.ask(&short).await;
        assert_eq!((a.error, a.completion_tokens), (false, 5), "{a:?}");
        drop(other);
    }
}

#[test]
fn turns_back_from_a_tool_call_go_first_and_the_queue_is_bounded() {
    let mut exec = FakeExecutor {
        pool: GlimmerSlotPool::new(1, CTX),
        cache: vec![Vec::new()],
        model: Box::new(|_, _| 0),
        step_time: Duration::ZERO,
        fail_next_step: Arc::default(),
        share_prefill: false,
        memory: Arc::default(),
    };
    let counters = GlimmerLiveCounters::default();
    let mut waiting = VecDeque::new();
    let mut replies = Vec::new();
    let mut add = |id: usize, extra_tokens: Option<Vec<i32>>, waiting: &mut VecDeque<_>| {
        let (tx, rx) = mpsc::unbounded_channel();
        replies.push(rx);
        let req = GlimmerEngineRequest {
            prompt_tokens: Vec::new(),
            max_tokens: id,
            sampling: GlimmerSamplingParams::default(),
            stop: Vec::new(),
            reasoning_effort: String::new(),
            thinking: false,
            pre_opened_recipient: None,
            vision_embeddings: None,
            overlay_id: 0,
            overlay_tag: None,
            end_turn: Arc::default(),
        };
        let job = LiveTurnJob {
            req,
            extra_tokens,
            tx,
            submitted_at: Instant::now(),
        };
        take_live_worker_job(&mut exec, waiting, LiveWorkerJob::Turn(job), &counters);
        replies.last_mut().unwrap().try_recv().is_ok()
    };
    for (id, back) in [(1, false), (2, true), (3, false), (4, true)] {
        assert!(!add(id, back.then(Vec::new), &mut waiting));
    }
    let order: Vec<_> = waiting.iter().map(|job| job.req.max_tokens).collect();
    assert_eq!(order, [2, 4, 1, 3]);

    let refused = (4..MAX_WAITING_TURNS + 10)
        .filter(|&id| add(id, None, &mut waiting))
        .count();
    assert_eq!((waiting.len(), refused), (MAX_WAITING_TURNS, 10));
    assert!(!add(0, Some(Vec::new()), &mut waiting), "already under way");
}

#[tokio::test(flavor = "multi_thread")]
async fn health_reports_the_time_to_the_first_text() {
    let Some(tok) = test_tokenizer() else {
        return;
    };
    let rig = Rig::new(&tok, 1, 5, babbles(&tok, 8));
    let ttft_ms = || async {
        let raw = http_get_raw(rig.addr, "/health").await;
        let (_, payload) = strip_http_headers_and_unchunk(&raw);
        serde_json::from_str::<Value>(&payload).unwrap()["ttft_ms"].as_f64()
    };
    assert_eq!(ttft_ms().await, None);
    for stream in [true, false] {
        assert!(!rig.ask(&chat("hi", stream)).await.error);
    }
    // A step takes 5 ms.
    let ms = ttft_ms().await.unwrap();
    assert!((5.0..5_000.0).contains(&ms), "{ms}");
}

#[tokio::test(flavor = "multi_thread")]
async fn health_reports_paged_memory_before_the_first_request() {
    let Some(tok) = test_tokenizer() else {
        return;
    };
    let rig = Rig::new(&tok, 1, 0, babbles(&tok, 1));
    let start = Instant::now();
    loop {
        let raw = http_get_raw(rig.addr, "/health").await;
        let (_, payload) = strip_http_headers_and_unchunk(&raw);
        let health: Value = serde_json::from_str(&payload).unwrap();
        if health["kv_mapped_mib"] == 0 {
            break;
        }
        assert!(start.elapsed().as_secs() < 10, "{health}");
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
}

#[test]
fn speeds_come_from_the_right_stretch_of_time() {
    let counters = GlimmerLiveCounters::default();
    let ago = |secs| Instant::now() - Duration::from_secs(secs);
    assert_eq!(counters.sample_rates(100, 1), (0.0, vec![], None));
    assert_eq!(counters.sample_rates(900, 1).0, 0.0, "too soon to tell");

    counters.rate.lock().unwrap().last_sample = Some((ago(20), 100));
    let tok_s = counters.sample_rates(1_100, 1).0;
    assert!((49.0..=50.0).contains(&tok_s), "{tok_s}");
    assert_eq!(counters.sample_rates(1_500, 1).0, tok_s, "next one in 10 s");
    assert_eq!(counters.sample_rates(1_500, 0).0, 0.0, "idle");

    for _ in 0..61 {
        counters.rate.lock().unwrap().minute_start = Some((ago(60), 500));
        counters.sample_rates(1_100, 1);
    }
    let history = counters.sample_rates(1_100, 1).1;
    assert_eq!(history.len(), 60);
    assert!(
        history.iter().all(|v| (9.9..=10.0).contains(v)),
        "{history:?}"
    );

    for (sent, ms) in [(400, 9_000.0), (200, 80.0), (100, 20.0), (1, 60.0)] {
        let sample = (ago(sent), ms);
        counters.ttft_samples.lock().unwrap().push_back(sample);
    }
    let ttft_ms = counters.sample_rates(0, 0).2;
    assert_eq!(ttft_ms, Some(60.0), "without the one from 400 s ago");
}

/// Chats are saved when the worker ends, so an idle one must not sleep through the stop.
#[tokio::test]
async fn an_idle_worker_ends_when_the_engine_stops() {
    let Some(tok) = test_tokenizer() else {
        return;
    };
    let rig = Rig::new(&tok, 1, 1, says(&tok, "hi"));
    let worker = rig.worker.lock().unwrap().take().unwrap();
    // A worker that sees the flag before it first sleeps ends at once.
    wait_for_worker(&worker, Duration::from_millis(300)).await;
    rig.engine.counters.shutdown.store(true, Ordering::Release);
    wait_for_worker(&worker, Duration::from_millis(100)).await;
    assert!(!worker.is_finished(), "nothing woke it");
    rig.engine.job_tx.send(LiveWorkerJob::Stop).unwrap();
    wait_for_worker(&worker, Duration::from_secs(5)).await;
    assert!(worker.is_finished());
}
