use reflex_search::adapter::resolve_adapter as resolve;
use reflex_search::pipeline::{PlanContext, SearchPlanOutcome, search_plan};
use serde_json::json;

#[test]
fn portable_correction_is_request_scoped_and_does_not_claim_an_issuer() {
    use base64::{Engine, engine::general_purpose::URL_SAFE_NO_PAD};
    use reflex_search::adapter::*;
    let mut direction = vec![0.; 768];
    direction[0] = 0.75;
    let (q, scale) = encode_int8_vec(&direction);
    let data = json!({"encoder_fingerprint": CURRENT_ENCODER_FINGERPRINT,
        "target":"extract_relevance", "q_i8": q, "q_scale": scale, "temp_scale":1.0,
        "doc_meets_intent_floor":0.52});
    let token = format!("rxp1.{}", URL_SAFE_NO_PAD.encode(data.to_string()));
    let route = |direct, meta| resolve(None, None, direct, Some("identity"), meta);
    for result in [route(Some(&token), None), route(None, Some(&token))] {
        assert!(result.explicit && !result.stale && result.warning.is_none());
        let ad = result.adapter.unwrap();
        assert_eq!(ad.preset_slug, "custom");

        assert_eq!(ad.policy.doc_meets_intent_floor, Some(0.52));
        let p = apply_adapter_prob_shift(
            0.5,
            Some(&direction),
            ad.extract_relevance.as_ref(),
            Some(&ad),
        );
        assert!((p - 0.63703).abs() < 0.0001);
    }
    assert!(route(None, None).adapter.unwrap().is_identity());

    let misplaced = resolve(None, None, None, Some(&token), None);
    assert!(!misplaced.explicit);
    let warning = misplaced.warning.expect("unrecognized preset");
    assert!(!warning.contains(&token));
    assert_eq!(Some(warning), route(Some("unknown"), None).warning);
}

#[test]
fn portable_inputs_are_bounded_and_cannot_select_privileged_fields() {
    use base64::{Engine, engine::general_purpose::URL_SAFE_NO_PAD};
    use reflex_search::adapter::*;
    let (q, scale) = encode_int8_vec(&[0.01; 768]);
    let data = json!({"encoder_fingerprint": CURRENT_ENCODER_FINGERPRINT,
        "target":"extract_relevance", "q_i8":q, "q_scale":scale, "temp_scale":1.0});
    let encode = |d: &serde_json::Value| format!("rxp1.{}", URL_SAFE_NO_PAD.encode(d.to_string()));
    let check = |s: &str, stale, cal| {
        let r = resolve(cal, Some("glm-5.4"), Some(s), None, Some("identity"));
        assert!(!r.explicit && r.adapter.is_none());
        assert_eq!(r.stale, stale);
        assert!(!r.warning.unwrap().contains(s));
    };
    for s in [
        "rxp1.%%%".to_string(),
        "rxp2.private".into(),
        format!("rxp1.{}", "x".repeat(4091)),
        format!("rxp1.{}", URL_SAFE_NO_PAD.encode("{")),
    ] {
        check(&s, false, None);
    }
    for (field, value) in [
        ("preset_slug", json!("identity")),
        ("kid", json!("k1")),
        ("policy", json!({"focused_read_cap":2})),
        ("target", json!("set_shape")),
        ("q_scale", json!(-0.001)),
        ("q_scale", json!(1e200)),
        ("q_i8", json!("AAAA")),
        ("q_i8", json!("?".repeat(1024))),
        ("temp_scale", json!(0)),
        ("doc_meets_intent_floor", json!(0.37)),
        ("bare_root_min_score", json!(0.49)),
        ("bm25_secondary_peak_ratio", json!(0.86)),
    ] {
        let mut bad = data.clone();
        bad[field] = value;
        check(&encode(&bad), false, None);
    }
    let stale = json!({"encoder_fingerprint":"older"});
    check(&encode(&data), true, Some(&stale));
    let mut old = data;
    old["encoder_fingerprint"] = json!("older");
    check(&encode(&old), true, None);
}

#[test]
fn bundled_skill_documents_the_actual_calibration_contract() {
    use reflex_search::skills::read_skill_file;
    let contract = read_skill_file("skill://you-calibrate/references/contract.md")
        .expect("Reflex Search reference");
    for term in [
        "Reflex Search model",
        "encoder_fingerprint",
        "candidate_id",
        "DocToScore",
        "group_id",
    ] {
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
    assert!(c.output_schema["properties"].get("kid").is_none());
    assert!(
        !c.output_schema["required"]
            .as_array()
            .unwrap()
            .contains(&json!("kid"))
    );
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
        read_reflex_adapter_resource_with_artifact(Some(&cal), "reflex://adapters/model/mercury-3")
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
    let route = |name| resolve(Some(&cal), Some(name), None, None, None);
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
        resolve(Some(&cal), Some("mercury-3"), None, preset, None)
            .adapter
            .unwrap()
    };
    assert_eq!(route(None).policy.doc_meets_intent_floor, Some(0.43));
    assert!(route(Some("identity")).is_identity());
}
