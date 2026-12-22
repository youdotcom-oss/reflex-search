use reflex_search::{
    page_cache::PublicPageLru,
    pipeline::{
        ExtractPlanOutcome, ExtractPlanState, PlanContext, UpstreamExtractSlotResponse,
        extract_plan, extract_reduce,
    },
};
use serde_json::{Value, json};

fn plan(cache: &mut PublicPageLru, requests: Value) -> ExtractPlanState {
    let ExtractPlanOutcome::Ready { state } = extract_plan(
        None,
        cache,
        json!({"requests":requests}),
        PlanContext::default(),
    ) else {
        panic!("invalid fixture");
    };
    *state
}

#[test]
fn malformed_options_reject_the_batch_instead_of_changing_the_read() {
    let mut cache = PublicPageLru::default();
    let item = json!({"url":"https://example.com", "document_intent":"Find the date"});
    for (field, value) in [
        ("formats", json!(["html", 42])),
        ("formats", json!([])),
        ("formats", json!(["html", "html"])),
        ("formats", json!({"item":"html"})),
        ("timeout", json!(1)),
        ("timeout", json!(101)),
        ("timeout", json!("2.8")),
    ] {
        let mut bad = item.clone();
        bad[field] = value;
        let args = json!({"requests":[item,bad]});
        assert!(
            matches!(
                extract_plan(None, &mut cache, args, PlanContext::default()),
                ExtractPlanOutcome::Error { .. }
            ),
            "accepted {bad}"
        );
    }
    for timeout in [2, 100] {
        let mut valid = item.clone();
        valid["timeout"] = json!(timeout);
        let state = plan(&mut cache, json!([valid]));
        assert_eq!(
            state.slots[0].primary_body.as_ref().unwrap()["timeout"],
            timeout
        );
    }
}

#[test]
fn incompatible_fetches_and_blocked_slots_cannot_share_content() {
    let mut cache = PublicPageLru::default();
    let mut requests =
        json!([{"url":"https://example.org/A?q=B", "document_intent":"first intent"}]);
    for (key, value) in [
        ("formats", json!(["html"])),
        ("extraction_source", json!("fetch")),
        ("extraction_source", json!("cache")),
        ("parse_effort", json!("lite")),
        ("timeout", json!(9)),
    ] {
        let mut next = requests[0].clone();
        next[key] = value;
        requests.as_array_mut().unwrap().push(next);
    }
    assert_eq!(plan(&mut cache, requests).fetch_slots().count(), 6);
    cache.put(
        "https://example.org/A?q=B",
        &["markdown"],
        String::new(),
        "private to this key".into(),
        None,
    );
    let urls = [
        "https://example.org/a?q=B",
        "https://example.org/A?q=b",
        "http://example.org/A?q=B",
        "https://example.org:8443/A?q=B",
        "https://example.org/A?q=B#/view",
        "http://127.0.0.1/",
    ];
    let state = plan(
        &mut cache,
        json!(urls.map(|url| json!({"url":url,"document_intent":"check source"}))),
    );
    assert_eq!(state.cache_hits, 0);
    assert_eq!(state.fetch_slots().count(), 5);
    assert!(state.slots[5].pre_resolved.as_ref().unwrap().ssrf_blocked);
}

#[test]
fn a_failed_fetch_reports_each_intent_without_polluting_the_cache() {
    let mut cache = PublicPageLru::default();
    let requests = json!([{"url":"https://example.org/page", "document_intent":"first"}, {"url":"https://example.org/page#part", "document_intent":"second"}]);
    let state = plan(&mut cache, requests.clone());
    let reply = UpstreamExtractSlotResponse {
        slot_idx: 0,
        raw_json: None,
        billed: None,

        http_status_error: Some(503),
        transport_error: None,
    };
    let wire = extract_reduce(None, &mut cache, state, &[reply]);
    let results = &wire.structured_content.unwrap()["results"];
    for i in 0..2 {
        assert_eq!(results[i]["extracted"], false);
        assert_eq!(results[i]["url"], requests[i]["url"]);
        assert!(results[i]["error"].as_str().unwrap().contains("503"));
    }
    assert_eq!(plan(&mut cache, requests).cache_hits, 0);
}

#[test]
fn shared_response_is_billed_once_and_windowed_per_intent() {
    let mut cache = PublicPageLru::default();
    let requests = json!([
        {"url":"https://example.org/guide#first", "document_intent":"alpine winter snowfall"},
        {"url":"https://example.org/guide#last", "document_intent":"coastal summer rainfall"}
    ]);
    let state = plan(&mut cache, requests.clone());
    let fetches: Vec<_> = state.fetch_slots().collect();
    assert_eq!(fetches.len(), 1);
    assert_eq!(
        fetches[0].primary_body.as_ref().unwrap()["url"],
        "https://example.org/guide"
    );
    let body = format!(
        "Alpine winter snowfall is 85 cm.\n\n{}\n\nCoastal summer rainfall is 46 mm.",
        "An unrelated paragraph.\n\n".repeat(1600)
    );
    let reply = UpstreamExtractSlotResponse {
        slot_idx: 0,
        raw_json: Some(
            json!({"url":"https://example.org/guide", "contents":{"full_page":{"markdown":body}}}),
        ),
        billed: Some(json!({"usage":[{"sku":"extract_page","count":1}]})),

        http_status_error: None,
        transport_error: None,
    };
    let wire = extract_reduce(None, &mut cache, state, &[reply]);
    let meta = wire.meta.unwrap();
    assert_eq!(meta["you/reflex"]["coalesced_requests"], 1);
    assert_eq!(meta["you/reflex"]["cache_hits"], 0);
    assert_eq!(meta["you/usage"]["billed"]["usage"][0]["count"], 1);
    let results = &wire.structured_content.unwrap()["results"];
    for (i, marker) in ["85 cm", "46 mm"].iter().enumerate() {
        assert_eq!(results[i]["url"], requests[i]["url"]);
        assert_eq!(
            results[i]["document_intent"],
            requests[i]["document_intent"]
        );
        assert!(results[i]["markdown"].as_str().unwrap().contains(marker));
    }
    assert_ne!(results[0]["markdown"], results[1]["markdown"]);
    assert_eq!(
        plan(&mut cache, requests).cache_hits,
        2,
        "both anchors resolve to the cached source"
    );
}
