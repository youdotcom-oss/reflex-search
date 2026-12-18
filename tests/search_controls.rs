use reflex_search::pipeline::{
    PlanContext, SearchPlanOutcome, UpstreamSearchBranchResponse, search_plan, search_reduce,
};
use serde_json::json;

fn plan(controls: serde_json::Value, sub: serde_json::Value) -> SearchPlanOutcome {
    let ctx = serde_json::from_value(json!({"search_overrides":controls})).unwrap();
    search_plan(
        None,
        json!({"intent":"Find filings","sub_queries":[sub]}),
        ctx,
    )
}

#[test]
fn reject_invalid_effective_settings_before_dispatch() {
    for controls in [
        json!({"language":"xx"}),
        json!({"country":"xx"}),
        json!({"count":0}),
        json!({"count":51}),
        json!({"crawl_timeout":61}),
        json!({"knowledge":{"count":26}}),
        json!({"include_domains":["a.com"],"boost_domains":["b.com"]}),
        json!({"include_domains":["a.com"],"exclude_domains":["b.com"]}),
        json!({"include_domains":vec!["a.com";501]}),
    ] {
        assert!(
            matches!(
                plan(controls.clone(), json!({"query":"filings"})),
                SearchPlanOutcome::Error { .. }
            ),
            "{controls}"
        );
    }
    assert!(matches!(
        plan(
            json!({"boost_domains":["b.com"]}),
            json!({"query":"site:a.com filings"})
        ),
        SearchPlanOutcome::Error { .. }
    ));
    let SearchPlanOutcome::Ready { state } = plan(
        json!({"exclude_domains":["a.com"],"boost_domains":["b.com"],"extraction":"none","count":100}),
        json!({"query":"filings","extraction":"full_page","extraction_source":"cache","crawl_timeout":5,"exclude_domains":["b.com"],"knowledge":{"mode":"off"}}),
    ) else {
        panic!()
    };
    assert_eq!(
        state.branches[0].primary_body,
        json!({"language":"EN","query":"filings","count":100,"exclude_domains":["a.com"],"boost_domains":["b.com"]})
    );
}

#[test]
fn privacy_wins_over_pro_on_primary_and_retry() {
    let ctx = serde_json::from_value(
        json!({"zdr_bypass":true,"search_overrides":{"knowledge":{"mode":"pro","count":2}}}),
    )
    .unwrap();
    let SearchPlanOutcome::Ready { state } = search_plan(
        None,
        json!({"intent":"Find records","sub_queries":[{"query":"\"example\" jobs"}]}),
        ctx,
    ) else {
        panic!()
    };
    let b = &state.branches[0];
    for body in [&b.primary_body, b.relaxed_fallback_body.as_ref().unwrap()] {
        assert!(body.get("knowledge").is_none());
    }
}

#[test]
fn host_controls_reach_every_primary_and_relaxed_request() {
    let ctx=serde_json::from_value(json!({"search_overrides":{"language":"EN-GB","country":"GB","include_domains":["example.org"],"count":60,"extraction":"full_page","extraction_source":"blend","crawl_timeout":22,"knowledge":{"mode":"pro"},"safesearch":"strict"}})).unwrap();
    let args = json!({"intent":"Find Oslo firms", "sub_queries":[{"query":"\"firm one\" site:other.org lang:fr loc:us","count":1,"knowledge":{"count":2},"safesearch":"off"},{"query":"\"firm two\"","knowledge":{"mode":"off","count":2}}]});
    let SearchPlanOutcome::Ready { state } = search_plan(None, args, ctx) else {
        panic!("invalid plan")
    };
    assert_eq!(state.branches.len(), 2);
    for b in &state.branches {
        for body in [&b.primary_body, b.relaxed_fallback_body.as_ref().unwrap()] {
            assert_eq!(body["count"], 60);
            assert_eq!(body["language"], "EN-GB");
            assert_eq!(body["country"], "GB");
            assert_eq!(body["include_domains"], json!(["example.org"]));
            assert_eq!(body["knowledge"], json!({"mode":"pro","count":2}));
            assert_eq!(body["safesearch"], "strict");
            assert_eq!(body["extraction"]["extraction_source"], "blend");
            assert_eq!(body["crawl_timeout"], 22);
        }
    }
}

#[test]
fn effective_controls_distinguish_same_text_and_respect_host_policy() {
    let args = json!({"intent":"Compare markets", "sub_queries":[{"query":"Acme loc:de"},{"query":"Acme loc:us"},{"query":"Acme loc:us"}]});
    let SearchPlanOutcome::Ready { state } =
        search_plan(None, args.clone(), PlanContext::default())
    else {
        panic!()
    };
    assert_eq!(state.branches.len(), 2);
    assert_ne!(state.branches[0].q_hash, state.branches[1].q_hash);
    let ctx = serde_json::from_value(json!({"search_overrides":{"country":"FR"}})).unwrap();
    let SearchPlanOutcome::Ready { state } = search_plan(None, args, ctx) else {
        panic!()
    };
    assert_eq!(state.branches.len(), 1);
}

#[test]
fn pro_lists_survive_the_first_search_and_reduction() {
    let args = json!({"intent":"Find people and companies in Oslo", "sub_queries":[{"query":"engineers in Oslo", "knowledge":{"mode":"pro","count":2}}]});
    let SearchPlanOutcome::Ready { state } = search_plan(None, args, PlanContext::default()) else {
        panic!("Pro must work on round one")
    };
    assert_eq!(
        state.branches[0].primary_body["knowledge"],
        json!({"mode":"pro","count":2})
    );
    let data = json!({"rows":[{"name":"Example","city":"Oslo"}],"total_rows":3,"truncated":true});
    let response = UpstreamSearchBranchResponse {
        branch_idx: state.branches[0].branch_idx,
        executed_query: None,
        used_relaxed_retry: false,
        calls_made: 1,
        billed: None,
        recoverable_error: None,
        fatal_error: None,
        data: json!({"results":{"knowledge":[
            {"type":"people","title":"Oslo","data":data},
            {"type":"companies","title":"Oslo","data":data},
            {"type":"companies","title":"Oslo","data":{"rows":[{"name":"Other"}],"total_rows":1,"truncated":false}},
            {"type":"people","title":"Oslo","data":data}
        ]}}),
    };
    let wire = search_reduce(None, *state, &[response]);
    let text: serde_json::Value = serde_json::from_str(&wire.content[0]).unwrap();
    let result = wire.structured_content.unwrap();
    for (i, card) in text["evidence"].as_array().unwrap().iter().enumerate() {
        assert_eq!(card["kind"], "knowledge");
        for key in [
            "data",
            "type",
            "attribution",
            "as_of",
            "description",
            "title",
        ] {
            assert_eq!(card[key], result["evidence"][i][key]);
        }
        assert!(card.get("matched_query").is_none());
    }
    assert_eq!(text["evidence"].as_array().unwrap().len(), 3);
    let items = result["evidence"].as_array().unwrap();
    assert_eq!(
        items.len(),
        3,
        "Deduplicate identical cards, not different lists sharing a title"
    );
    for kind in ["people", "companies"] {
        assert!(
            items.iter().any(|r| r["type"] == kind && r["data"] == data),
            "{result}"
        );
    }
}
