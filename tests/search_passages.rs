use reflex_search::pipeline::{
    PlanContext, SearchPlanOutcome, ToolWireResponse, UpstreamSearchBranchResponse, search_plan,
    search_reduce,
};
use serde_json::{Value, json};

#[test]
fn distinct_case_sensitive_urls_and_routes_never_share_passages() {
    let rows = [
        ("?q=A", "Uppercase example facts."),
        ("?q=a", "Lowercase example facts."),
        ("#/one", "First route evidence."),
        ("#/two", "Second route evidence."),
        ("#section", "Section evidence."),
        ("#more", "More evidence."),
    ];
    let result=search(rows.iter().map(|(suffix,passage)| json!([{"url":format!("https://example.org/path{suffix}"),"title":"Example","contents":{"highlights":[passage]}}])).collect());
    let value = result.structured_content.unwrap();
    let evidence = value["evidence"].as_array().unwrap();
    assert_eq!(evidence.len(), 5);
    assert_eq!(
        evidence
            .iter()
            .map(|e| e["source_id"].as_str().unwrap())
            .collect::<std::collections::HashSet<_>>()
            .len(),
        5
    );
    for (i, item) in evidence.iter().enumerate().take(4) {
        assert_eq!(item["highlights"], rows[i].1);
    }
}

fn search(web: Vec<Value>) -> ToolWireResponse {
    search_for("Aster northern depot identifier", web)
}

fn search_for(intent: &str, web: Vec<Value>) -> ToolWireResponse {
    let items: Vec<_> = web
        .into_iter()
        .flat_map(|v| v.as_array().unwrap().clone())
        .collect();
    let SearchPlanOutcome::Ready { state } = search_plan(
        None,
        json!({"intent":intent,"query":"Aster depot inventory"}),
        PlanContext::default(),
    ) else {
        panic!("expected plan")
    };
    assert_eq!(state.branches.len(), 1);
    let responses: Vec<_> = state
        .branches
        .iter()
        .map(|branch| UpstreamSearchBranchResponse {
            branch_idx: branch.branch_idx,
            executed_query: None,
            used_relaxed_retry: false,
            calls_made: 1,
            data: json!({"results":{"web":items}}),
            billed: None,
            fatal_error: None,
            recoverable_error: None,
        })
        .collect();
    search_reduce(None, *state, &responses)
}

#[test]
fn compact_text_keeps_evidence_dates_but_not_progress_or_private_ranking_fields() {
    let fact = "Aster northern depot identifier: ZV76K39.";
    let context = "Identifier assigned in 2025.";
    let r = search(vec![
        json!([{"url":"https://example.org/aster","title":"Aster","page_age":"2025-05-03T00:00:00","thumbnail_url":"https://img.example.org","contents":{"highlights":[context,fact,fact]}}]),
    ]);
    let host = r.structured_content.unwrap();
    let text: Value = serde_json::from_str(&r.content[0]).unwrap();
    let item = &text["evidence"][0];
    assert_eq!(
        item,
        &json!({"url":"https://example.org/aster","title":"Aster","page_age":"2025-05-03T00:00:00","highlights":[fact,context]})
    );
    assert!(host["evidence"][0]["source_id"].is_string());
    assert_eq!(
        host["evidence"][0]["highlights"],
        format!("{fact}\n\n{context}")
    );
    for k in [
        "seen_query_hashes",
        "next_step",
        "next_step_reason",
        "next_turn",
        "next_round",
        "recommended_extract_urls",
    ] {
        assert!(text.get(k).is_none() && host.get(k).is_none());
    }
    assert!(text.get("intent").is_none());
    for key in ["branch_hits", "relevance_score", "worth_reading_prob"] {
        assert!(host["evidence"][0].get(key).is_none(), "unexpected {key}");
    }
}

#[test]
fn oversized_passage_is_readable_by_url_not_a_misleading_partial_answer() {
    let url = "https://example.org/aster";
    let r = search(vec![
        json!([{"url":url,"title":"Depot", "contents":{"highlights":["庫".repeat(9000)]}}]),
    ]);
    let text: Value = serde_json::from_str(&r.content[0]).unwrap();
    assert_eq!(text["evidence"][0]["highlights"], json!([]));
    assert_eq!(text["evidence"][0]["url"], url);
    assert!(
        text["warnings"][0]
            .as_str()
            .unwrap()
            .contains("you-extract")
    );
}

#[test]
fn complementary_snippet_and_later_date_survive_url_fusion() {
    let url = "https://example.org/aster";
    let r = search(vec![
        json!([{"url":url,"title":"Aster","contents":{"highlights":["Aster depot warehouse."]},"description":"Aster depot warehouse overview.","snippets":["Northern identifier is ZV76K39.","Visit our sponsors!"]}]),
        json!([{"url":url,"page_age":"2025-06-10","contents":{"highlights":["Aster depot warehouse."]}}]),
    ]);
    let text: Value = serde_json::from_str(&r.content[0]).unwrap();
    let row = &text["evidence"][0];
    let parts = row["highlights"].as_array().unwrap();
    assert!(parts.contains(&json!("Northern identifier is ZV76K39.")));
    assert!(parts.contains(&json!("Aster depot warehouse.")));
    assert_eq!(parts.len(), 2);
    assert_eq!(row["page_age"], "2025-06-10");
}

#[test]
fn source_can_borrow_space_without_losing_the_other_sources_fact() {
    let long = format!(
        "Aster depot records: {}ZV76K39",
        "inventory entry ".repeat(70)
    );
    let short = "Northern identifier updated in May.";
    let r = search(vec![json!([
        {"url":"https://example.org/report","contents":{"highlights":[long]}},
        {"url":"https://example.org/updates","contents":{"highlights":[short]}}
    ])]);
    let text: Value = serde_json::from_str(&r.content[0]).unwrap();
    assert_eq!(text["evidence"][0]["highlights"], json!([long]));
    assert_eq!(text["evidence"][1]["highlights"], json!([short]));
}

#[test]
fn separate_sources_can_repeat_query_terms_without_repeating_passages() {
    let first = format!("Aster northern depot: 41. {}", "x".repeat(610));
    let second = format!("Aster northern depot: 95. {}", "y".repeat(610));
    let noise = format!("Identifier guidelines: {}", "z".repeat(610));
    let r = search(vec![json!([
        {"url":"https://example.org/a","contents":{"highlights":[first]}},
        {"url":"https://example.org/b","contents":{"highlights":[noise,second]}}
    ])]);
    let text: Value = serde_json::from_str(&r.content[0]).unwrap();
    assert_eq!(text["evidence"][0]["highlights"], json!([first]));
    assert_eq!(text["evidence"][1]["highlights"], json!([second]));
}

#[test]
fn syndicated_passages_do_not_crowd_out_distinct_facts() {
    let wire = format!("Aster northern depot identifier: A. {}", "x".repeat(650));
    let fact = format!("Aster location: B. {}", "y".repeat(800));
    let r = search(vec![json!([
        {"url":"https://example.org/first","contents":{"highlights":[wire]}},
        {"url":"https://example.net/second","contents":{"highlights":[wire]}},
        {"url":"https://example.com/third","contents":{"highlights":[fact]}}
    ])]);
    let text: Value = serde_json::from_str(&r.content[0]).unwrap();
    let rows = text["evidence"].as_array().unwrap();
    assert_eq!(rows.len(), 3);
    assert_eq!(
        rows.iter()
            .filter(|r| r["highlights"] == json!([wire]))
            .count(),
        1
    );
    assert!(rows.iter().any(|r| r["highlights"] == json!([fact])));
    assert!(rows.iter().any(|r| r["highlights"] == json!([])));
}

#[test]
fn requested_labels_prefer_nearby_values_over_mentions() {
    for (label, value) in [
        ("lumora", "was 37"),
        ("farbton", ": violett"),
        ("材質", "：竹"),
    ] {
        let intro = format!("{label} reference guide. {}", "x".repeat(550));
        let fact = format!("{label} {value}. {}", "y".repeat(550));
        let r = search_for(
            &format!("{label}?"),
            vec![json!([{
                "url":"https://example.org/reference", "contents":{"highlights":[intro,fact]}
            }])],
        );
        let text: Value = serde_json::from_str(&r.content[0]).unwrap();
        assert_eq!(text["evidence"][0]["highlights"], json!([fact]));
    }
}

#[test]
fn later_hit_can_win_without_splitting_a_passage() {
    let intro = "General warehouse news. ".repeat(28);
    let fact = format!(
        "Aster northern depot identifier: {}\n\n会場  ZV76K39",
        "inventory entry ".repeat(30)
    );
    let hit = |h: Value| json!([{"url":"https://example.org/aster","title":"Aster","contents":{"highlights":h}}]);
    let r = search(vec![hit(json!([intro])), hit(json!([intro, fact, fact]))]);
    let full = r.structured_content.unwrap();
    assert_eq!(full["evidence"][0]["highlights"], fact);
}
