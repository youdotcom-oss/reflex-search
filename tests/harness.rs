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
fn tools_request_url_attribution_without_numbered_rendering() {
    use reflex_search::tool_specs::{ToolProjection, project_tool_contracts};
    for tool in project_tool_contracts(ToolProjection::Mcp, false)
        .as_array()
        .unwrap()
    {
        assert!(
            tool["description"]
                .as_str()
                .unwrap()
                .starts_with("Cite supporting URLs beside claims.")
        );
    }
    assert!(try_call(json!({"state":{},"op":"render","response":{},"citations":[]})).is_none());
}
fn call(request: Value) -> Value {
    try_call(request).expect("valid harness operation")
}
#[test]
fn embedded_skills_are_available_without_a_runtime() {
    let files = ffi_call("read_skill", json!({})).unwrap();
    for name in ["you-calibrate", "you-web"] {
        let uri = format!("skill://{name}/SKILL.md");
        let entry = files
            .as_array()
            .unwrap()
            .iter()
            .find(|f| f["uri"] == uri)
            .expect("listed skill");
        let file = ffi_call("read_skill", json!({"uri":uri})).unwrap();
        assert_eq!(file["content"], entry["content"]);
        assert!(
            file["content"]
                .as_str()
                .unwrap()
                .starts_with(&format!("---\nname: {name}\n"))
        );
    }
}
fn try_call(request: Value) -> Option<Value> {
    ffi_call("harness", request)
}
fn ffi_call(op: &str, request: Value) -> Option<Value> {
    let bytes = serde_json::to_vec(&request).unwrap();
    let mut len = 0;
    unsafe {
        let p = reflex_search_call(
            std::ptr::null_mut(),
            op.as_ptr(),
            op.len() as u64,
            bytes.as_ptr(),
            bytes.len() as u64,
            &mut len,
        );
        if p.is_null() {
            return None;
        }
        let v = serde_json::from_slice(std::slice::from_raw_parts(p, len as usize)).unwrap();
        reflex_search_buf_free(p, len);
        Some(v)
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
