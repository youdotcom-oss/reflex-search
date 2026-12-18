//! Mutation-tested S1 admission tests (v0.5.10 follow-up).
//!
//! Each test names the core behaviour it guards; deleting/stubbing the corresponding line in
//! `src/runtime.rs` makes it fail. Requires cached v0.5.0 weights (skips otherwise, like the other
//! weight-gated integration tests).

use reflex_search::runtime::{
    DEFAULT_S1_MAX_CONCURRENCY, ExecuteRequest, ReflexRuntime, RuntimeConfig,
    parse_s1_acquire_timeout_ms, parse_s1_workers,
};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

fn weights_dir() -> Option<PathBuf> {
    if std::env::var("REFLEX_SKIP_WEIGHT_TESTS").as_deref() == Ok("1") {
        return None;
    }
    let dir = std::env::var("S1_ARTIFACT_DIR")
        .ok()
        .map(PathBuf::from)
        .unwrap_or_else(reflex_search::weights::default_artifact_cache_dir);
    dir.join("model.safetensors").is_file().then_some(dir)
}

fn search_args(n_subs: usize) -> Value {
    let subs: Vec<Value> = (0..n_subs)
        .map(|i| json!({"query": format!("Switzerland SNB CPI inflation 2022 facet {i}")}))
        .collect();
    json!({
        "intent": "What was Switzerland annual CPI inflation in 2022?",
        "round": 1,
        "sub_queries": subs,
    })
}

fn search_args_round2_hard(n_subs: usize) -> Value {
    let subs: Vec<Value> = (0..n_subs)
        .map(|i| json!({"query": format!("Switzerland SNB CPI inflation 2022 facet {i}")}))
        .collect();
    json!({
        "intent": "What was Switzerland annual CPI inflation in 2022?",
        "round": 2,
        "perceived_difficulty": "hard",
        "sub_queries": subs,
    })
}

fn extract_args() -> Value {
    json!({
        "round": 2,
        "requests": [
            {"url": "https://www.snb.ch/en/publications/annual-report-2022", "document_intent": "Switzerland annual CPI inflation 2022"}
        ]
    })
}

const SEARCH_BODY: &str = r#"{"results":{"web":[{"url":"https://www.snb.ch/en/a","title":"SNB A","snippets":["Switzerland CPI 2022 was 2.8%."]},{"url":"https://www.snb.ch/en/b","title":"SNB B","snippets":["Annual inflation 2.8 percent in 2022."]},{"url":"https://www.bfs.admin.ch/c","title":"FSO C","snippets":["CPI annual average 2.8% in 2022."]}],"news":[],"knowledge":[]}}"#;
const EXTRACT_BODY: &str = r##"{"url":"https://www.snb.ch/en/publications/annual-report-2022","title":"SNB 2022","contents":{"full_page":{"markdown":"# SNB 2022\nSwitzerland annual average CPI inflation in 2022 was 2.8%."}}}"##;

/// Mock upstream. `block` gates responses until released; `in_flight` counts received requests.
struct Mock {
    base: String,
    in_flight: Arc<AtomicUsize>,
    release: Arc<AtomicBool>,
}

async fn spawn_mock(block: bool) -> Mock {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let in_flight = Arc::new(AtomicUsize::new(0));
    let release = Arc::new(AtomicBool::new(!block));
    let inf = in_flight.clone();
    let rel = release.clone();
    tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            let inf = inf.clone();
            let rel = rel.clone();
            tokio::spawn(async move {
                let mut buf = Vec::new();
                let mut tmp = [0u8; 4096];
                let mut header_end = None;
                let mut content_len = 0usize;
                let mut path = String::new();
                loop {
                    let Ok(n) = sock.read(&mut tmp).await else {
                        return;
                    };
                    if n == 0 {
                        return;
                    }
                    buf.extend_from_slice(&tmp[..n]);
                    if header_end.is_none()
                        && let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n")
                    {
                        let end = pos + 4;
                        header_end = Some(end);
                        let hdr = String::from_utf8_lossy(&buf[..end]);
                        path = hdr
                            .lines()
                            .next()
                            .unwrap_or("")
                            .split_whitespace()
                            .nth(1)
                            .unwrap_or("")
                            .to_string();
                        for line in hdr.lines() {
                            if let Some((k, v)) = line.split_once(':')
                                && k.trim().eq_ignore_ascii_case("content-length")
                            {
                                content_len = v.trim().parse().unwrap_or(0);
                            }
                        }
                    }
                    if let Some(end) = header_end
                        && buf.len() >= end + content_len
                    {
                        break;
                    }
                }
                inf.fetch_add(1, Ordering::SeqCst);
                while !rel.load(Ordering::SeqCst) {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
                let body = if path.contains("extract") {
                    EXTRACT_BODY
                } else {
                    SEARCH_BODY
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            });
        }
    });
    Mock {
        base: format!("http://{addr}"),
        in_flight,
        release,
    }
}

fn cfg(mock: &Mock, dir: PathBuf, workers: usize, budget_ms: u64) -> RuntimeConfig {
    RuntimeConfig {
        model_dir: Some(dir),
        disable_s1: false,
        search_url: format!("{}/v1/search", mock.base),
        extract_url: format!("{}/v1/extract", mock.base),
        default_api_key: Some("ydc-test".to_string()),
        client_info: "admission-spec".to_string(),
        timeout_ms: 15_000,
        default_adapter_token: None,
        default_adapter_preset: None,
        default_zdr_bypass: false,
        s1_max_concurrency: workers,
        s1_acquire_timeout_ms: budget_ms,
    }
}

async fn runtime(mock: &Mock, dir: PathBuf, workers: usize, budget_ms: u64) -> ReflexRuntime {
    let c = cfg(mock, dir, workers, budget_ms);
    tokio::task::spawn_blocking(move || ReflexRuntime::new(c))
        .await
        .unwrap()
        .unwrap()
}

#[tokio::test]
async fn resident_startup_rejects_disabled_or_missing_engine() {
    let mock = spawn_mock(false).await;
    let mut config = cfg(
        &mock,
        PathBuf::from("nonexistent-reflex-artifacts"),
        1,
        30_000,
    );
    config.disable_s1 = true;
    let err = ReflexRuntime::start_resident(config.clone())
        .await
        .err()
        .unwrap();
    assert!(err.to_string().contains("requires S1"));
    config.disable_s1 = false;
    let err = ReflexRuntime::start_resident(config).await.err().unwrap();
    assert!(err.to_string().contains("missing artifact"));
}

#[tokio::test]
async fn resident_runtime_shares_warm_engine_and_admission_across_callers() {
    let Some(dir) = weights_dir() else { return };
    let mock = spawn_mock(true).await;
    let configured = cfg(&mock, dir, 1, 30_000);
    let started = Instant::now();
    let runtime = ReflexRuntime::start_resident(configured).await.unwrap();
    let ready = started.elapsed();
    assert_eq!(mock.in_flight.load(Ordering::SeqCst), 0);
    let other = runtime.clone();
    assert!(Arc::ptr_eq(
        runtime.s1_engine().unwrap(),
        other.s1_engine().unwrap()
    ));
    let held = runtime.test_drain_s1_permits(1);
    assert_eq!(other.s1_available_permits(), 0);
    drop(held);
    let search = |rt: ReflexRuntime, model: &'static str| {
        tokio::spawn(async move {
            let mut req = ExecuteRequest::new("you-search", search_args(1));
            req.context = Some(reflex_search::runtime::ExecuteContext {
                caller_model: Some(model.into()),
                ..Default::default()
            });
            rt.execute(req).await
        })
    };
    let a = search(runtime.clone(), "glm-5.4");
    let b = search(other, "mercury-3");
    tokio::time::timeout(Duration::from_secs(10), async {
        while mock.in_flight.load(Ordering::SeqCst) < 2 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("both HTTP calls must overlap with only one S1 permit");
    assert_eq!(runtime.s1_available_permits(), 1);
    mock.release.store(true, Ordering::SeqCst);
    for (task, model) in [(a, "glm-5.4"), (b, "mercury-3")] {
        let result = task.await.unwrap();
        assert!(!result.is_error);
        assert_eq!(result.structured_content.unwrap()["adapter_applied"], model);
        let stats = result.telemetry.s1_reduce.unwrap().stats;
        assert_eq!((stats.state_passes, stats.prompt_passes), (3, 0));
    }
    let engine = Arc::downgrade(runtime.s1_engine().unwrap());
    drop(runtime);
    assert!(engine.upgrade().is_none());
    eprintln!("resident ready after {ready:?}");
}

/// FINDING 1 invariant: while upstream requests are in flight, ALL S1 permits are free.
/// Fails if a permit is held across the HTTP fan-out (the v0.5.9 bug / finding-1 mutation).
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn permits_free_during_upstream_flight() {
    let Some(dir) = weights_dir() else { return };
    let mock = spawn_mock(true).await;
    let workers = DEFAULT_S1_MAX_CONCURRENCY; // 4
    let rt = runtime(&mock, dir, workers, 30_000).await;
    let calls = workers + 4; // 8 concurrent calls, more than permits

    let mut tasks = Vec::new();
    for _ in 0..calls {
        let rt = rt.clone();
        tasks.push(tokio::spawn(async move {
            rt.execute(ExecuteRequest::new("you-search", search_args(2)))
                .await
        }));
    }

    // Wait until every call's fan-out is in flight (2 sub-queries each).
    let want = calls * 2;
    let deadline = Instant::now() + Duration::from_secs(20);
    while mock.in_flight.load(Ordering::SeqCst) < want && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(
        mock.in_flight.load(Ordering::SeqCst) >= want,
        "all fan-outs should be in flight"
    );

    // CORE INVARIANT: no permit held during network wait.
    assert_eq!(
        rt.s1_available_permits(),
        workers,
        "all S1 permits must be free while upstream requests are in flight"
    );

    mock.release.store(true, Ordering::SeqCst);
    let mut ok = 0;
    let mut degraded = 0;
    for t in tasks {
        let r = t.await.unwrap();
        if !r.is_error {
            ok += 1;
        }
        if r.telemetry.s1_degraded_concurrency {
            degraded += 1;
        }
    }
    assert_eq!(ok, calls);
    assert_eq!(degraded, 0, "network wait must not degrade ranking");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn budget_exceeded_returns_error_not_unranked_evidence() {
    let Some(dir) = weights_dir() else { return };
    let mock = spawn_mock(false).await;
    let rt = runtime(&mock, dir, 2, 150).await;
    // Saturate both permits so the reduce stage cannot be admitted within the 150ms budget.
    let _held = rt.test_drain_s1_permits(2);
    assert_eq!(rt.s1_available_permits(), 0);

    let t0 = Instant::now();
    let r = rt
        .execute(ExecuteRequest::new("you-search", search_args(2)))
        .await;
    let elapsed = t0.elapsed();
    assert!(r.is_error, "saturation must not return unranked evidence");
    assert!(r.content[0].contains("Reflex Search admission timeout"));
    assert_eq!(r.telemetry.searches_used, 2);
    assert_eq!(r.telemetry.answered_searches, 2);
    assert!(r.telemetry.s1_reduce.is_none());
    assert!(r.structured_content.is_none());
    assert!(
        elapsed < Duration::from_secs(5),
        "returns within budget+compute, got {elapsed:?}"
    );
}

/// A zero budget takes a free slot or fails immediately.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn zero_budget_never_waits_but_takes_free_permit() {
    let Some(dir) = weights_dir() else { return };
    let mock = spawn_mock(false).await;

    // Free permits + zero budget: a free permit is taken at zero cost, S1 ranks.
    let rt = runtime(&mock, dir.clone(), 2, 0).await;
    let r = rt
        .execute(ExecuteRequest::new("you-search", search_args(2)))
        .await;
    assert!(!r.is_error);
    assert!(
        !r.telemetry.s1_degraded_concurrency,
        "a free permit must be used even at zero budget"
    );
    assert!(
        r.telemetry.s1_reduce.is_some(),
        "S1 ranked with a free permit at zero budget"
    );

    // Drained permits + zero budget: error immediately.
    let rt2 = runtime(&mock, dir, 2, 0).await;
    let _held = rt2.test_drain_s1_permits(2);
    assert_eq!(rt2.s1_available_permits(), 0);
    let t0 = Instant::now();
    let r = rt2
        .execute(ExecuteRequest::new("you-search", search_args(2)))
        .await;
    assert!(r.is_error && r.structured_content.is_none());
    assert!(r.telemetry.s1_reduce.is_none());
    assert!(
        t0.elapsed() < Duration::from_secs(3),
        "zero budget must not wait"
    );
}

/// REGRESSION 1: network time is NOT charged to the wait budget. With a slow upstream (~1 s) and a
/// 300 ms budget but free permits, reduce still ranks with S1 (flag false). Fails if the budget is a
/// wall-clock deadline set at call start (the v0.5.11 bug).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn slow_upstream_free_permits_still_ranks_with_s1() {
    let Some(dir) = weights_dir() else { return };
    let mock = spawn_mock(true).await; // block responses
    let rt = runtime(&mock, dir, 4, 300).await;
    let rt2 = rt.clone();
    let handle = tokio::spawn(async move {
        rt2.execute(ExecuteRequest::new("you-search", search_args(2)))
            .await
    });

    // Wait for the fan-out (2 sub-queries) to be in flight.
    let deadline = Instant::now() + Duration::from_secs(10);
    while mock.in_flight.load(Ordering::SeqCst) < 2 && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(
        mock.in_flight.load(Ordering::SeqCst) >= 2,
        "fan-out in flight"
    );
    assert_eq!(
        rt.s1_available_permits(),
        4,
        "all permits free during upstream flight"
    );

    // Hold upstream ~1 s (far longer than the 300 ms budget), then release.
    tokio::time::sleep(Duration::from_millis(1000)).await;
    mock.release.store(true, Ordering::SeqCst);
    let r = handle.await.unwrap();
    assert!(!r.is_error);
    assert!(
        !r.telemetry.s1_degraded_concurrency,
        "network wait must not shed S1 when permits are free"
    );
    assert!(
        r.telemetry.s1_reduce.is_some(),
        "S1 ranked despite upstream slower than the wait budget"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn four_busy_slots_queue_both_deepseek_siblings_past_ten_seconds() {
    let Some(dir) = weights_dir() else { return };
    let mock = spawn_mock(false).await;
    let rt = runtime(&mock, dir, 4, parse_s1_acquire_timeout_ms(None).unwrap()).await;
    let held = rt.test_drain_s1_permits(4);
    let run = |tool, args| {
        let mut req = ExecuteRequest::new(tool, args);
        req.context = Some(reflex_search::runtime::ExecuteContext {
            caller_model: Some("deepseek-v4.1-flash".into()),
            ..Default::default()
        });
        rt.execute(req)
    };
    let release = async {
        tokio::time::sleep(Duration::from_millis(10_500)).await;
        drop(held);
    };
    let (search, extract, ()) = tokio::join!(
        run("you-search", search_args(2)),
        run("you-extract", extract_args()),
        release
    );
    for r in [search, extract] {
        assert!(!r.is_error);
        assert!(r.telemetry.s1_queue_ms > 0);
        assert_eq!(r.meta.unwrap()["you/reflex"]["used_s1"], true);
        assert_eq!(
            r.structured_content.unwrap()["adapter_applied"],
            "deepseek-v4.1-flash"
        );
        assert!(!r.telemetry.s1_degraded_concurrency);
    }
    assert_eq!(rt.s1_available_permits(), 4);
}

/// A timed-out plan must not dispatch unpruned queries.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn plan_timeout_stops_before_http() {
    let Some(dir) = weights_dir() else { return };
    let mock = spawn_mock(false).await;
    let rt = runtime(&mock, dir, 1, 300).await;
    let _held = rt.test_drain_s1_permits(1);
    assert_eq!(rt.s1_available_permits(), 0);

    let t0 = Instant::now();
    // Over-ceiling Gate 1 needs a permit before dispatch.
    let r = rt
        .execute(ExecuteRequest::new("you-search", search_args(8)))
        .await;
    let elapsed = t0.elapsed();
    assert!(r.is_error && r.telemetry.s1_plan_admission_degraded);
    assert_eq!(mock.in_flight.load(Ordering::SeqCst), 0);
    assert!(r.telemetry.s1_reduce.is_none());
    assert!(
        elapsed >= Duration::from_millis(280),
        "plan must have waited ~budget, got {elapsed:?}"
    );
    assert!(
        elapsed < Duration::from_millis(500),
        "reduce must not get a fresh budget (total ~300 ms), got {elapsed:?}"
    );
}

/// Caller ceilings apply before reduction, including when reduction times out.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn policy_model_keeps_artifact_ceiling_through_runtime() {
    use reflex_search::runtime::ExecuteContext;
    let Some(dir) = weights_dir() else { return };
    let mock = spawn_mock(false).await;

    for (model, expected) in [
        ("qwen3.8-flash", 8usize),
        ("muse-wonder-1.0", 8),
        ("ergo-1.0", 8),
        ("deepseek-v4.1-flash", 8),
    ] {
        // S1 on (free permits).
        let rt = runtime(&mock, dir.clone(), 4, 30_000).await;
        let mut req = ExecuteRequest::new("you-search", search_args_round2_hard(8));
        req.context = Some(ExecuteContext {
            caller_model: Some(model.to_string()),
            ..Default::default()
        });
        let r = rt.execute(req).await;
        assert!(!r.is_error, "{model} S1-on");
        assert_eq!(
            r.telemetry.searches_used, expected,
            "{model}: artifact ceiling with S1 on"
        );

        // Timeout preserves accounting but never manufactures evidence.
        let rt2 = runtime(&mock, dir.clone(), 2, 0).await;
        let _held = rt2.test_drain_s1_permits(2);
        let mut req2 = ExecuteRequest::new("you-search", search_args_round2_hard(8));
        req2.context = Some(ExecuteContext {
            caller_model: Some(model.to_string()),
            ..Default::default()
        });
        let r2 = rt2.execute(req2).await;
        assert!(r2.is_error && r2.structured_content.is_none(), "{model}");
        assert_eq!(
            r2.telemetry.searches_used, expected,
            "{model}: ceiling must not depend on admission"
        );
    }
}

/// ZDR and no-engine paths: no wait, flag false. Fails if either path waits or sets the flag.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn zdr_and_no_engine_no_wait_no_flag() {
    let Some(dir) = weights_dir() else { return };
    let mock = spawn_mock(false).await;

    // No engine: disable_s1.
    let mut c = cfg(&mock, dir.clone(), 2, 0);
    c.disable_s1 = true;
    let rt_no = tokio::task::spawn_blocking(move || ReflexRuntime::new(c))
        .await
        .unwrap()
        .unwrap();
    let _held = rt_no.test_drain_s1_permits(2);
    let t0 = Instant::now();
    let r = rt_no
        .execute(ExecuteRequest::new("you-search", search_args(2)))
        .await;
    assert!(!r.is_error);
    assert!(
        !r.telemetry.s1_degraded_concurrency,
        "no-engine is not admission-degraded"
    );
    assert!(t0.elapsed() < Duration::from_secs(3));

    // ZDR with engine + drained permits + zero budget: must NOT wait or flag.
    let rt = runtime(&mock, dir, 2, 0).await;
    let _held = rt.test_drain_s1_permits(2);
    let mut req = ExecuteRequest::new("you-search", search_args(2));
    req.context = Some(reflex_search::runtime::ExecuteContext {
        zdr_bypass: Some(true),
        ..Default::default()
    });
    let t0 = Instant::now();
    let r = rt.execute(req).await;
    assert!(!r.is_error);
    assert!(
        !r.telemetry.s1_degraded_concurrency,
        "ZDR is not admission-degraded"
    );
    assert!(r.telemetry.s1_reduce.is_none());
    assert!(
        t0.elapsed() < Duration::from_secs(3),
        "ZDR must not wait for a permit"
    );
}

/// Only extract reduction waits; preserve the page charge on timeout.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn extract_plan_takes_no_permit() {
    let Some(dir) = weights_dir() else { return };
    let mock = spawn_mock(false).await;
    let rt = runtime(&mock, dir, 2, 0).await;
    let _held = rt.test_drain_s1_permits(2);
    assert_eq!(rt.s1_available_permits(), 0);

    let t0 = Instant::now();
    let r = rt
        .execute(ExecuteRequest::new("you-extract", extract_args()))
        .await;
    assert!(r.is_error && r.structured_content.is_none());
    assert_eq!(r.telemetry.extract_urls_used, 1);
    assert!(r.telemetry.s1_plan.is_none());
    assert!(
        t0.elapsed() < Duration::from_secs(3),
        "extract plan must not wait for a permit"
    );
}

/// CHANGE D: extract_reduce scoring does NOT hold the page_cache lock. Holding the lock externally
/// while a no-cache-write extract_reduce runs must still complete (scoring is lock-free). Fails
/// (deadlock/timeout) if scoring is performed under the cache mutex.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[allow(clippy::await_holding_lock)] // intentionally holds the std cache lock across the call to prove scoring is lock-free
async fn extract_reduce_scoring_does_not_hold_cache_lock() {
    use reflex_search::page_cache::PublicPageLru;
    use reflex_search::pipeline::{
        ExtractPlanOutcome, PlanContext, UpstreamExtractSlotResponse, extract_plan,
        extract_reduce_shared,
    };
    let Some(dir) = weights_dir() else { return };
    let eng = reflex_search::s1_engine::S1Engine::load(&dir).unwrap();

    let cache = Arc::new(std::sync::Mutex::new(PublicPageLru::default()));
    let plan = extract_plan(
        Some(&eng),
        &mut cache.lock().unwrap(),
        extract_args(),
        PlanContext::default(),
    );
    let ExtractPlanOutcome::Ready { state } = plan else {
        panic!("plan ready")
    };

    // upstream_zdr=true => no cache write; scoring still runs. Hold the lock for the whole call.
    let resp = vec![UpstreamExtractSlotResponse {
        slot_idx: state
            .slots
            .iter()
            .find(|s| s.pre_resolved.is_none())
            .map(|s| s.slot_idx)
            .unwrap_or(0),
        raw_json: Some(serde_json::from_str(EXTRACT_BODY).unwrap()),
        billed: None,
        upstream_zdr: true,
        http_status_error: None,
        transport_error: None,
    }];
    let guard = cache.lock().unwrap(); // held across the call
    let cache2 = cache.clone();
    let handle = tokio::task::spawn_blocking(move || {
        extract_reduce_shared(Some(&eng), &cache2, *state, &resp)
    });
    // If scoring locked the cache, this would deadlock; it must finish while we hold the lock.
    let res = tokio::time::timeout(Duration::from_secs(30), handle)
        .await
        .expect("scoring must not deadlock on cache lock")
        .unwrap();
    drop(guard);
    assert!(!res.is_error);
}

/// BACKWARD COMPAT: the pre-v0.5.10 `extract_reduce(&mut PublicPageLru)` signature still works (the
/// runtime uses `extract_reduce_shared(&Mutex)` for lock-free scoring). Fails if the old `&mut`
/// signature is removed.
#[test]
fn extract_reduce_old_mut_signature_still_works() {
    use reflex_search::page_cache::PublicPageLru;
    use reflex_search::pipeline::{
        ExtractPlanOutcome, PlanContext, UpstreamExtractSlotResponse, extract_plan, extract_reduce,
    };
    let Some(dir) = weights_dir() else { return };
    let eng = reflex_search::s1_engine::S1Engine::load(&dir).unwrap();
    let mut cache = PublicPageLru::default();
    let plan = extract_plan(
        Some(&eng),
        &mut cache,
        extract_args(),
        PlanContext::default(),
    );
    let ExtractPlanOutcome::Ready { state } = plan else {
        panic!("plan ready")
    };
    let resp = vec![UpstreamExtractSlotResponse {
        slot_idx: state
            .slots
            .iter()
            .find(|s| s.pre_resolved.is_none())
            .map(|s| s.slot_idx)
            .unwrap_or(0),
        raw_json: Some(serde_json::from_str(EXTRACT_BODY).unwrap()),
        billed: None,
        upstream_zdr: false, // exercises the &mut cache-write path
        http_status_error: None,
        transport_error: None,
    }];
    let res = extract_reduce(Some(&eng), &mut cache, *state, &resp);
    assert!(!res.is_error);
    let docs = res.structured_content.unwrap()["results"]
        .as_array()
        .unwrap()
        .len();
    assert_eq!(docs, 1);
}

/// STATS: exact pass/token counts for a fixed input, identical across 16 concurrent calls, and
/// fewer prompt passes on a warm cache. Fails if stats are missing, non-deterministic, or prompt
/// caching regresses.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn stats_exact_concurrent_identical_and_warm() {
    let Some(dir) = weights_dir() else { return };
    let mock = spawn_mock(false).await;
    let rt = runtime(&mock, dir, 4, 30_000).await;

    // Cold reference call (warms the per-engine prompt cache).
    let cold = rt
        .execute(ExecuteRequest::new("you-search", search_args(2)))
        .await
        .telemetry
        .s1_reduce
        .expect("cold reduce perf")
        .stats;
    assert!(cold.state_passes > 0 && cold.state_tokens > 0);
    assert!(cold.prompt_passes > 0, "cold call encodes prompts");

    // 16 concurrent calls on the now-warm engine: per-call accounting must be identical (each
    // call's thread-local stats reflect its own work, uncontaminated by the others).
    let mut tasks = Vec::new();
    for _ in 0..16 {
        let rt = rt.clone();
        tasks.push(tokio::spawn(async move {
            rt.execute(ExecuteRequest::new("you-search", search_args(2)))
                .await
        }));
    }
    let mut first: Option<reflex_search::s1_engine::S1StageStats> = None;
    for t in tasks {
        let r = t.await.unwrap();
        assert!(!r.is_error);
        let stats = r.telemetry.s1_reduce.expect("reduce perf present").stats;
        assert!(stats.state_passes > 0, "state passes recorded");
        assert!(stats.state_tokens > 0, "state tokens recorded");
        match &first {
            None => first = Some(stats.clone()),
            Some(f) => assert_eq!(&stats, f, "stats identical across 16 concurrent calls"),
        }
    }
    let warm = first.unwrap();
    assert_eq!(
        warm.state_passes, cold.state_passes,
        "state passes stable cold vs warm"
    );
    assert_eq!(warm.state_tokens, cold.state_tokens, "state tokens stable");
    assert!(
        warm.prompt_passes < cold.prompt_passes,
        "warm cache reduces prompt passes (cold={}, warm={})",
        cold.prompt_passes,
        warm.prompt_passes
    );
}

/// CHANGE A predicate parity: search_plan_needs_s1 matches whether search_plan actually runs the
/// encoder (via thread-local stats), for the default context AND every model in the artifact
/// calibration, across well-formed / over-budget / off-intent / round-2-hard inputs. Fails if the
/// predicate resolves adapters with a different calibration than the planner (e.g. None).
#[test]
fn search_plan_needs_s1_matches_actual_encoder_usage() {
    use reflex_search::pipeline::{
        PlanContext, SearchPlanOutcome, search_plan, search_plan_needs_s1,
    };
    use reflex_search::s1_engine::{S1Engine, reset_s1_stage_stats, take_s1_stage_stats};
    let Some(dir) = weights_dir() else { return };
    let eng = S1Engine::load(&dir).unwrap();
    let cal = Arc::new(eng.artifact_calibration().clone());
    let models: Vec<String> = cal
        .get("model_adapters")
        .and_then(Value::as_object)
        .map(|m| m.keys().cloned().collect())
        .unwrap_or_default();
    assert!(
        !models.is_empty(),
        "calibration must catalog model adapters"
    );

    let cases = vec![
        search_args(2),             // well-formed, within ceiling -> fast-path
        search_args(4),             // at ceiling
        search_args(8),             // over round-1 ceiling -> encoder
        search_args_round2_hard(8), // over policy round-2-hard ceiling (7) -> encoder
        search_args_round2_hard(6), // within policy ceiling -> fast-path
        json!({"intent": "What was Switzerland annual CPI inflation in 2022?", "round": 1,
               "sub_queries": [{"query": "completely unrelated cooking recipes pasta"}]}), // off-intent
    ];

    let mut contexts: Vec<(String, PlanContext)> = vec![(
        "default".to_string(),
        PlanContext {
            artifact_cal: Some(cal.clone()),
            ..Default::default()
        },
    )];
    for m in &models {
        contexts.push((
            m.clone(),
            PlanContext {
                caller_model: Some(m.clone()),
                artifact_cal: Some(cal.clone()),
                ..Default::default()
            },
        ));
    }

    for (label, ctx) in contexts {
        for args in &cases {
            let predicted = search_plan_needs_s1(args.clone(), ctx.clone());
            reset_s1_stage_stats();
            let out = search_plan(Some(&eng), args.clone(), ctx.clone());
            let actual = take_s1_stage_stats().total_passes() > 0;
            if matches!(out, SearchPlanOutcome::Ready { .. }) {
                assert_eq!(
                    predicted, actual,
                    "predicate must match actual encoder usage for {label}"
                );
            }
        }
    }
}

/// In-budget plans still dispatch before requesting a reduce permit.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn well_formed_search_plan_skips_admission() {
    let Some(dir) = weights_dir() else { return };
    let mock = spawn_mock(false).await;
    let rt = runtime(&mock, dir, 2, 0).await;
    let _held = rt.test_drain_s1_permits(2);
    assert_eq!(rt.s1_available_permits(), 0);
    let r = rt
        .execute(ExecuteRequest::new("you-search", search_args(2)))
        .await;
    assert!(r.is_error && r.structured_content.is_none());
    assert!(!r.telemetry.s1_plan_admission_degraded);
    assert_eq!(r.telemetry.searches_used, 2);
}

/// CHANGE E: invalid env values are rejected by the parse helpers (and surfaced via warnings).
#[test]
fn env_invalid_values_rejected() {
    assert!(parse_s1_workers(Some("abc")).is_err());
    assert!(parse_s1_workers(Some("0")).is_err());
    assert!(parse_s1_workers(Some("-3")).is_err());
    assert_eq!(parse_s1_workers(Some("8")).unwrap(), 8);
    assert_eq!(parse_s1_workers(None).unwrap(), DEFAULT_S1_MAX_CONCURRENCY);
    assert!(parse_s1_acquire_timeout_ms(Some("xyz")).is_err());
    assert!(parse_s1_acquire_timeout_ms(Some("-1")).is_err());
    assert_eq!(parse_s1_acquire_timeout_ms(Some("0")).unwrap(), 0);
    assert_eq!(parse_s1_acquire_timeout_ms(Some("250")).unwrap(), 250);
}
