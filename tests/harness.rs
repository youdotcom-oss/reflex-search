use reflex_search::ffi::{reflex_search_buf_free, reflex_search_call};
use serde_json::{Value, json};
#[test]
fn whole_request_reservations_are_independent_and_atomic() {
    let mut state = json!({"searches":2,"pages":1});
    for (name, ok) in [
        ("you-search", false),
        ("you-extract", true),
        ("you-extract", false),
        ("you-search", true),
        ("you-search", false),
    ]
    .into_iter()
    .enumerate()
    .map(|(i, (name, ok))| ((i, name), ok))
    {
        let args = if name.0 == 0 {
            json!({"sub_queries":[1,2,3]})
        } else {
            json!({"sub_queries":[1,2],"requests":[{}]})
        };
        let out =
            call(json!({"state":state,"op":"prepare","turn":1,"name":name.1,"arguments":args}));
        assert_eq!(out.get("params").is_some(), ok);
        state = out["state"].clone();
    }
}
#[test]
fn history_is_only_visible_after_commit_in_dispatch_order() {
    let mut state = json!({});
    for i in [2, 1] {
        let out = call(
            json!({"state":state,"op":"stage","index":i,"response":{"seen_query_hashes":[i.to_string()],"seen_extract_urls":["a"]}}),
        );
        state = out["state"].clone();
    }
    let prep = |s: Value| {
        call(
            json!({"state":s,"op":"prepare","name":"you-search","turn":2,"arguments":{"seen_query_hashes":["3"]}}),
        )
    };
    assert_eq!(
        prep(state.clone())["params"]["arguments"]["seen_query_hashes"],
        json!(["3"])
    );
    let done = call(json!({"state":state,"op":"commit"}));
    let out = prep(done["state"].clone());
    assert_eq!(
        out["params"]["arguments"]["seen_query_hashes"],
        json!(["1", "2", "3"])
    );
    assert_eq!(
        out["params"]["arguments"]["seen_extract_urls"],
        json!(["a"])
    );
}
#[test]
fn late_waves_survive_serialization_and_share_progress() {
    let mut state = json!({});
    for turn in 1..=30 {
        for requested in [turn, 1] {
            let out = call(
                json!({"op":"prepare","state":state,"turn":turn,"name":"you-search","arguments":{"round":requested}}),
            );
            assert_eq!(out["params"]["arguments"]["round"], turn);
            assert_eq!(out["params"]["_meta"]["you/host_round"], turn);
            state = out["state"].clone();
        }
    }
}
#[test]
fn render_uses_registered_item_indices_not_array_positions() {
    let out = call(
        json!({"state":{},"op":"render","response":{"results":[{"extracted":false},{"extracted":true,"markdown":"text"}]},"citations":[[1,7]]}),
    );
    let docs = &out["params"]["results"];
    assert_eq!(docs[1]["citation"], "[[7]]");
    assert!(docs[0].get("citation").is_none());
    assert_eq!(docs[1]["markdown"], "text");
}
fn call(request: Value) -> Value {
    let bytes = serde_json::to_vec(&request).unwrap();
    let mut len = 0;
    unsafe {
        let p = reflex_search_call(
            std::ptr::null_mut(),
            b"harness".as_ptr(),
            7,
            bytes.as_ptr(),
            bytes.len() as u64,
            &mut len,
        );
        assert!(!p.is_null(), "SDK must implement the harness operation");
        let v = serde_json::from_slice(std::slice::from_raw_parts(p, len as usize)).unwrap();
        reflex_search_buf_free(p, len);
        v
    }
}
#[test]
fn sibling_search_requests_advance_once_per_assistant_turn() {
    let mut state = json!({});
    for (turn, requested, expected, wave) in [
        (1, 1, 1, 1),
        (1, 1, 1, 1),
        (3, 1, 2, 2),
        (3, 5, 5, 2),
        (4, 1, 3, 3),
    ] {
        let out = call(
            json!({"state":state,"op":"prepare","turn":turn,"name":"you-search","arguments":{"round":requested}}),
        );
        assert_eq!(out["params"]["arguments"]["round"], expected);
        assert_eq!(out["params"]["_meta"]["you/host_round"], wave);
        state = out["state"].clone();
    }
}
