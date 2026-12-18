use reflex_search::{
    adapter::*,
    pipeline::*,
    s1_engine::{S1Engine, reset_s1_stage_stats, take_s1_stage_stats},
};
use serde_json::json;
#[test]
fn rejects_a_mixed_bundle_at_load_time() {
    let Some(path) = std::env::var_os("S1_ARTIFACT_DIR") else {
        return;
    };
    let dir = std::env::temp_dir().join(format!("reflex-mixed-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    for &(name, _) in reflex_search::weights::REFLEX_FILES {
        if name == "calibration.json" {
            std::fs::write(dir.join(name), br#"{"version":"0.4.7"}"#).unwrap();
        } else {
            std::fs::hard_link(
                std::fs::canonicalize(std::path::Path::new(&path).join(name)).unwrap(),
                dir.join(name),
            )
            .unwrap();
        }
    }
    let err = S1Engine::load(&dir).err().expect("mixed model must fail");
    std::fs::remove_dir_all(dir).unwrap();
    assert!(err.to_string().contains("calibration.json"));
}

#[test]
fn model_rejects_undocumented_fields_even_if_empty() {
    let Some(path) = std::env::var_os("S1_ARTIFACT_DIR") else {
        return;
    };
    let e = S1Engine::load(std::path::Path::new(&path)).unwrap();
    let case = json!({"doc_kind":"extracted_doc","group_id":"g","text":json!({"url":"https://example.org/report","extracted":true,"title":"Report","document_intent":"find fact","markdown":"Title and fact."}).to_string(),"outcome":true});
    let mut args = json!({"target":"extract_relevance","cases":[case]});
    let out = calibrate(Some(&e), args.clone())
        .structured_content
        .unwrap();
    assert_eq!(out["schema_version"], "d0-v1");
    assert!(out["adapter_token"].is_null());
    assert_eq!(out["graduated"], false);
    args["rollouts"] = json!([]);
    assert!(calibrate(Some(&e), args).is_error);
}

#[test]
fn weak_late_search_can_revise_without_forced_synthesis() {
    let Some(path) = std::env::var_os("S1_ARTIFACT_DIR") else {
        return;
    };
    let engine = S1Engine::load(std::path::Path::new(&path)).unwrap();
    for round in [3, 18] {
        let args = json!({"intent":"Find release dates", "round":round,"sub_queries":[{"query":"Rust release history"}]});
        let SearchPlanOutcome::Ready { state } =
            search_plan(Some(&engine), args, PlanContext::default())
        else {
            panic!("not planned")
        };
        let empty: UpstreamSearchBranchResponse = serde_json::from_value(
            json!({"branch_idx":0,"data":{"results":{"web":[],"news":[],"knowledge":[]}}}),
        )
        .unwrap();
        let data = search_reduce(Some(&engine), *state, &[empty])
            .structured_content
            .unwrap();
        assert_eq!(data["next_step"], "revise");
        assert_eq!(data["next_round"], round + 1);
    }
}
#[test]
fn model_routes_all_13_default_adapters_and_reduces_with_three_states() {
    let Some(path) = std::env::var_os("S1_ARTIFACT_DIR") else {
        return;
    };
    let dir = std::path::Path::new(&path);
    reflex_search::weights::verify_artifact_dir(dir).unwrap();
    let engine = S1Engine::load(dir).unwrap();
    let cal = engine.artifact_calibration();
    let selected = cal["selected_arms"].as_object().unwrap();
    assert_eq!(selected.len(), 13);
    for (model, arm) in selected {
        let r = resolve_inbound_reflex_adapter_with_artifact(
            Some(cal),
            Some(model),
            None,
            None,
            None,
            "test",
            "k1",
        );
        let a = r.adapter.unwrap();
        assert_eq!(&a.preset_slug, model);
        assert!(!a.is_identity());
        assert_eq!(a.worth_reading.is_some(), arm != "P");
        let args = json!({"intent":"Rust compiler versions", "round":1,"sub_queries":[{"query":"rust releases"}]});
        let ctx = PlanContext {
            caller_model: Some(model.clone()),
            ..Default::default()
        };
        let SearchPlanOutcome::Ready { state } = search_plan(Some(&engine), args, ctx) else {
            panic!("not planned")
        };
        let fact = "Rust compiler versions: stable release notes.";
        let response: UpstreamSearchBranchResponse = serde_json::from_value(json!({
            "branch_idx":0,"data":{"results":{"web":[{
                "url":"https://rust-lang.org/", "title":"Rust versions",
                "contents":{"highlights":["Rust release notes. ".repeat(60), fact]}
            }]}}
        }))
        .unwrap();
        reset_s1_stage_stats();
        let result = search_reduce(Some(&engine), *state, &[response]);
        assert!(!result.is_error);
        let text: serde_json::Value = serde_json::from_str(&result.content[0]).unwrap();
        assert_eq!(text["evidence"][0]["highlights"], json!([fact]), "{model}");
        assert!(text.get("adapter_applied").is_none());
        let data = result.structured_content.unwrap();
        assert_eq!(data["evidence"][0]["highlights"], fact);
        assert_eq!(data["adapter_applied"], model.as_str());
        assert_eq!(take_s1_stage_stats().state_passes, 3, "{model}");
    }
}
