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
}

#[test]
fn calibration_advertises_only_model_cases_and_nullable_output() {
    let c = reflex_search::tool_specs::canonical_calibrate_contract();
    assert_eq!(c.input_schema["required"], json!(["target", "cases"]));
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
fn host_progress_floor_also_applies_to_identity() {
    let args = json!({"intent":"Rust compiler versions", "round":1,"sub_queries":[{"query":"rust releases"}]});
    let ctx = PlanContext {
        host_round: Some(3),
        adapter_token: Some("identity".into()),
        ..Default::default()
    };
    let SearchPlanOutcome::Ready { state } = search_plan(None, args, ctx) else {
        panic!("search not planned")
    };
    assert_eq!(state.round, 3);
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
