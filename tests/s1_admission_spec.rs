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

fn search_args() -> Value {
    json!({"intent":"Find the Swiss inflation rate","query":"Swiss CPI inflation 2022"})
}
fn extract_args() -> Value {
    json!({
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
                    "HTTP/1.1 200 OK\r\nX-YDC-Usage: {{\"v\":1,\"usage\":[{{\"sku\":\"page\",\"count\":1}}]}}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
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

#[tokio::test]
async fn atomic_search_skips_admission_but_extraction_still_requires_the_resident_model() {
    let Some(dir) = weights_dir() else { return };
    let mock = spawn_mock(false).await;
    let original = runtime(&mock, dir, 1, 0).await;
    let atomic = original.clone();
    let permits = original.test_drain_s1_permits(1);
    let result = atomic
        .execute(ExecuteRequest::new(
            "you-search",
            json!({"query":"Swiss CPI", "intent":"Find inflation figures"}),
        ))
        .await;
    assert!(!result.is_error, "{:?}", result.content);
    assert_eq!(result.telemetry.searches_used, 1);
    assert!(result.telemetry.s1_plan.is_none() && result.telemetry.s1_reduce.is_none());
    assert_eq!(result.meta.unwrap()["you/reflex"]["used_s1"], false);
    let request = || {
        ExecuteRequest::new(
            "you-extract",
            json!({"requests": extract_args()["requests"]}),
        )
    };
    let blocked = atomic.execute(request()).await;
    assert!(blocked.is_error && blocked.telemetry.s1_degraded_concurrency);
    assert_eq!(
        blocked.meta.unwrap()["you/usage"]["billed"]["usage"][0]["count"],
        1
    );
    let cal = atomic.calibrate(json!({})).await;
    assert!(cal.is_error && cal.telemetry.s1_degraded_concurrency);
    drop(permits);
    let mut read = request();
    read.context = Some(reflex_search::runtime::ExecuteContext {
        adapter_token: Some("invalid".into()),
        ..Default::default()
    });
    let extracted = atomic.execute(read).await;
    assert_eq!(extracted.meta.unwrap()["you/reflex"]["used_s1"], true);
    assert!(
        !extracted.structured_content.unwrap()["warnings"]
            .as_array()
            .unwrap()
            .is_empty()
    );
    for (url, split, expected) in [
        (
            "https://EXAMPLE.org:443/p#two",
            "validation",
            "document crosses splits",
        ),
        ("https://example.org/p", "fit", "document crosses groups"),
        ("not a url", "fit", "invalid document URL"),
    ] {
        let case = |url: &str, group: &str, split: &str| json!({"group_id":group,"split":split,"doc_kind":"extracted_doc","outcome":true,"text":json!({"url":url,"title":"Report","markdown":"Annual totals and summary","document_intent":format!("Find totals for {group}"),"extracted":true}).to_string()});
        let out=atomic.calibrate(json!({"caller_model":"glm-5.4","target":"extract_relevance","cases":[case("https://example.org/p#one","a","fit"),case(url,"b",split)]})).await;
        assert!(
            out.is_error && out.content.join("").contains(expected),
            "{:?}",
            out.content
        );
    }
}

#[tokio::test]
async fn one_fetch_for_multiple_intents_preserves_citations_and_cache_identity() {
    let mock = spawn_mock(false).await;
    let rt = ReflexRuntime::with_engine(cfg(&mock, PathBuf::new(), 1, 0), None).unwrap();
    let base = "https://www.snb.ch/en/publications/annual-report-2022";
    let requests = json!([
        {"url":format!("{base}#inflation"),"document_intent":"Find inflation"},
        {"url":base,"document_intent":"Check year"},
        {"url":format!("{base}#prices"),"document_intent":"Find prices"}
    ]);
    for expected_fetches in [1, 0] {
        let out = rt
            .execute(ExecuteRequest::new(
                "you-extract",
                json!({"requests": requests}),
            ))
            .await;
        assert_eq!(mock.in_flight.load(Ordering::SeqCst), 1);
        assert_eq!(out.telemetry.extract_urls_used, expected_fetches);
        let docs = out.structured_content.unwrap();
        assert_eq!(docs["documents_requested"], 3);
        for i in 0..3 {
            assert_eq!(
                docs["results"][i]["document_intent"],
                requests[i]["document_intent"]
            );
            assert_eq!(docs["results"][i]["url"], requests[i]["url"]);
            assert_eq!(
                out.telemetry.citations[i].url.as_deref(),
                requests[i]["url"].as_str()
            );
        }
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
            let mut req = ExecuteRequest::new("you-search", search_args());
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
        assert!(result.telemetry.s1_reduce.is_none());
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
            rt.execute(ExecuteRequest::new("you-search", search_args()))
                .await
        }));
    }

    let want = calls;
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
async fn budget_exceeded_returns_extraction_error_not_unscored_evidence() {
    let Some(dir) = weights_dir() else { return };
    let mock = spawn_mock(false).await;
    let rt = runtime(&mock, dir, 2, 150).await;
    // Saturate both permits so the reduce stage cannot be admitted within the 150ms budget.
    let _held = rt.test_drain_s1_permits(2);
    assert_eq!(rt.s1_available_permits(), 0);

    let t0 = Instant::now();
    let r = rt
        .execute(ExecuteRequest::new("you-extract", extract_args()))
        .await;
    let elapsed = t0.elapsed();
    assert!(r.is_error, "saturation must not return unranked evidence");
    assert!(r.content[0].contains("Reflex Search admission timeout"));
    assert!(r.telemetry.s1_degraded_concurrency);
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
        .execute(ExecuteRequest::new("you-extract", extract_args()))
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
        .execute(ExecuteRequest::new("you-extract", extract_args()))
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
async fn slow_upstream_free_permits_still_score_extraction() {
    let Some(dir) = weights_dir() else { return };
    let mock = spawn_mock(true).await; // block responses
    let rt = runtime(&mock, dir, 4, 300).await;
    let rt2 = rt.clone();
    let handle = tokio::spawn(async move {
        rt2.execute(ExecuteRequest::new("you-extract", extract_args()))
            .await
    });

    let deadline = Instant::now() + Duration::from_secs(10);
    while mock.in_flight.load(Ordering::SeqCst) < 1 && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(
        mock.in_flight.load(Ordering::SeqCst) >= 1,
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
        run("you-search", search_args()),
        run("you-extract", extract_args()),
        release
    );
    assert!(!search.is_error && search.telemetry.s1_reduce.is_none());
    assert_eq!(search.telemetry.s1_queue_ms, 0);
    {
        let r = extract;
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

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn no_engine_no_wait_no_flag() {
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
        .execute(ExecuteRequest::new("you-search", search_args()))
        .await;
    assert!(!r.is_error);
    assert!(
        !r.telemetry.s1_degraded_concurrency,
        "no-engine is not admission-degraded"
    );
    assert!(t0.elapsed() < Duration::from_secs(3));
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

    let mut state = state;
    for slot in &mut state.slots {
        slot.can_use_lru = false;
    }
    let resp = vec![UpstreamExtractSlotResponse {
        slot_idx: state
            .slots
            .iter()
            .find(|s| s.pre_resolved.is_none())
            .map(|s| s.slot_idx)
            .unwrap_or(0),
        raw_json: Some(serde_json::from_str(EXTRACT_BODY).unwrap()),
        billed: None,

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

/// Concurrent searches must not enqueue any neural work.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn stats_exact_concurrent_identical_and_warm() {
    let Some(dir) = weights_dir() else { return };
    let mock = spawn_mock(false).await;
    let rt = runtime(&mock, dir, 4, 30_000).await;

    let mut tasks = Vec::new();
    for _ in 0..16 {
        let rt = rt.clone();
        tasks.push(tokio::spawn(async move {
            rt.execute(ExecuteRequest::new("you-search", search_args()))
                .await
        }));
    }
    for t in tasks {
        let r = t.await.unwrap();
        assert!(!r.is_error);
        assert!(r.telemetry.s1_plan.is_none() && r.telemetry.s1_reduce.is_none());
        assert_eq!(r.telemetry.s1_queue_ms, 0);
        assert_eq!(r.telemetry.searches_used, 1);
    }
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
