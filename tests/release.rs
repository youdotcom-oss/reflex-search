use reflex_search::adapter::resolve_inbound_reflex_adapter_with_artifact as resolve;
use reflex_search::pipeline::{PlanContext, SearchPlanOutcome, search_plan};
use serde_json::json;

#[test]
fn cached_model_token_is_verified_after_signing_key_rotation() {
    use reflex_search::adapter::*;
    let wire=serde_json::from_value(json!({"v":1,"kid":"k1","encoder_fingerprint":CURRENT_ENCODER_FINGERPRINT,"preset_slug":"identity"})).unwrap();
    let token = sign_reflex_adapter_token(&wire, "first").unwrap();
    assert!(matches!(
        verify_reflex_adapter_token(&token, "first", "k1"),
        VerifyAdapterOutcome::Ok(_)
    ));
    assert!(matches!(
        verify_reflex_adapter_token(&token, "second", "k1"),
        VerifyAdapterOutcome::Invalid { .. }
    ));
}

#[test]
fn bundled_skill_documents_the_actual_calibration_contract() {
    use reflex_search::skills::read_skill_file;
    let contract = read_skill_file("skill://you-calibrate/references/contract.md")
        .expect("Reflex Search reference");
    for term in ["d0-v1", "candidate_id", "DocToScore", "group_id"] {
        assert!(contract.contains(term));
    }
    assert!(read_skill_file("skill://you-calibrate/scripts/audit.py").is_some());
    let example = contract
        .split("```json\n")
        .nth(1)
        .unwrap()
        .split("```")
        .next()
        .unwrap();
    let input: reflex_search::schemas::CalibrateInput = serde_json::from_str(example).unwrap();
    assert_eq!(input.caller_model.as_deref(), Some("reader-v1"));
    assert_eq!(
        input.cases[1].split,
        reflex_search::schemas::CalibrationSplit::Validation
    );
    for case in input.cases {
        let doc: reflex_search::judge::DocToScore = serde_json::from_str(&case.text).unwrap();
        assert!(doc.extracted && !doc.markdown.is_empty());
    }
}

#[test]
fn web_skill_examples_use_atomic_inputs() {
    use reflex_search::{
        schemas::{FanoutExtractInput, FanoutSearchInput},
        skills::read_skill_file,
    };
    let skill = read_skill_file("skill://you-web/SKILL.md").unwrap();
    let mut examples = skill
        .split("```json\n")
        .skip(1)
        .map(|s| s.split("```").next().unwrap());
    let search: FanoutSearchInput = serde_json::from_str(examples.next().unwrap()).unwrap();
    assert!(!search.search.query.is_empty() && !search.intent.is_empty());
    let extract: FanoutExtractInput = serde_json::from_str(examples.next().unwrap()).unwrap();
    assert_eq!(extract.requests.len(), 1);
    assert!(!extract.requests[0].document_intent.is_empty());
    assert!(examples.next().is_none());
}

#[test]
fn calibration_advertises_only_model_cases_and_nullable_output() {
    let c = reflex_search::tool_specs::canonical_calibrate_contract();
    assert_eq!(c.input_schema["required"], json!(["target", "cases"]));
    let properties = &c.input_schema["properties"];
    assert_eq!(properties["caller_model"]["type"], "string");
    assert_eq!(
        properties["cases"]["items"]["properties"]["split"]["enum"],
        json!(["fit", "validation"])
    );
    assert_eq!(
        c.input_schema["properties"]["target"]["enum"],
        json!(["worth_reading", "extract_relevance"])
    );
    assert_eq!(
        c.output_schema["properties"]["schema_version"]["const"],
        "d0-v1"
    );
    assert_eq!(
        c.output_schema["properties"]["adapter_token"]["type"],
        json!(["string", "null"])
    );
}

#[test]
fn download_plan_contains_the_complete_model_bundle() {
    let dir = reflex_search::weights::default_artifact_cache_dir();
    assert!(dir.ends_with("youdotcom/reflex-search/v1.0.0"));
    let mut names = reflex_search::weights::REFLEX_FILES
        .iter()
        .map(|x| x.0)
        .collect::<Vec<_>>();
    names.sort();
    assert_eq!(
        names,
        [
            "calibration.json",
            "config.json",
            "cons.json",
            "cons_heads.safetensors",
            "heads.json",
            "heads.safetensors",
            "lora2.json",
            "lora2.safetensors",
            "model.safetensors",
            "tokenizer.json"
        ]
    );
}

#[test]
fn single_query_defaults_and_retry_budget_agree_across_entry_points() {
    let raw = json!({"query":"\"exact phrase\" source"});
    let prep = reflex_search::search::prepare_fanout_sub_query(
        &serde_json::from_value(raw.clone()).unwrap(),
    )
    .unwrap();
    assert_eq!(prep.body["count"], 5);
    for limit in [1, 2] {
        let mut args = raw.clone();
        args["intent"] = json!("verify the exact phrase");
        let SearchPlanOutcome::Ready { state } = search_plan(
            None,
            args,
            PlanContext {
                max_branches: Some(limit),
                ..Default::default()
            },
        ) else {
            panic!("plan rejected")
        };
        let [query] = state.branches.as_slice() else {
            panic!("expected one query")
        };
        assert_eq!(query.primary_body, prep.body);
        assert_eq!(query.relaxed_fallback_body.is_some(), limit == 2);
    }
}

#[test]
fn retired_search_progress_is_rejected() {
    for key in [
        "round",
        "turn",
        "turns_remaining",
        "seen_query_hashes",
        "perceived_difficulty",
        "sub_queries",
    ] {
        let mut args = json!({"intent":"Rust compiler versions","query":"rust releases"});
        args[key] = json!(1);
        assert!(
            matches!(
                search_plan(None, args, PlanContext::default()),
                SearchPlanOutcome::Error { .. }
            ),
            "{key}"
        );
    }
}

#[test]
fn non_model_catalog_cannot_reactivate_old_policy_or_resign_it() {
    use reflex_search::adapter::*;
    let cal = json!({"encoder_fingerprint":"old", "model_adapters":{"mercury-3":{"v":1,"kid":"k1","encoder_fingerprint":"old","preset_slug":"mercury-3","policy":{"doc_meets_intent_floor":0.43}}}});
    assert!(resolve_artifact_model_adapter(Some(&cal), "mercury-3").is_none());
    assert!(
        read_reflex_adapter_resource_with_artifact(
            Some(&cal),
            "reflex://adapters/model/mercury-3",
            "test",
            "k1"
        )
        .is_none()
    );
}

#[test]
fn muse_callers_default_to_identity_even_with_a_nonidentity_consensus() {
    let fp = reflex_search::adapter::CURRENT_ENCODER_FINGERPRINT;
    let cal = json!({"encoder_fingerprint":fp,"consensus_shift":{
        "v":1,"kid":"k1","encoder_fingerprint":fp,"preset_slug":"shared",
        "extract_relevance":{"delta_b":0.08}
    }});
    let route = |name| resolve(Some(&cal), Some(name), None, None, None, "test", "k1");
    assert!(!route("unknown").adapter.unwrap().is_identity());
    for name in [
        "muse-ember-1.0",
        "muse-ember-1.1",
        "muse-spark-1.3",
        "muse-wonder-1.0",
        "you/muse-ember-1.1",
    ] {
        let r = route(name);
        assert!(r.explicit && !r.stale && r.warning.is_none(), "{name}");
        assert!(r.adapter.unwrap().is_identity(), "{name}");
    }
}

#[test]
fn explicit_identity_overrides_an_automatically_selected_caller() {
    let fp = reflex_search::adapter::CURRENT_ENCODER_FINGERPRINT;
    let cal = json!({"encoder_fingerprint":fp, "model_adapters":{
        "mercury-3":{"v":1,"kid":"k1","encoder_fingerprint":fp,"preset_slug":"mercury-3","policy":{"doc_meets_intent_floor":0.43}}
    }});
    let route = |preset| {
        resolve(
            Some(&cal),
            Some("mercury-3"),
            None,
            preset,
            None,
            "test",
            "k1",
        )
        .adapter
        .unwrap()
    };
    assert_eq!(route(None).policy.doc_meets_intent_floor, Some(0.43));
    assert!(route(Some("identity")).is_identity());
}
