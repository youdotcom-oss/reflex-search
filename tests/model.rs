use reflex_search::{
    adapter::*,
    pipeline::*,
    s1_engine::{S1Engine, reset_s1_stage_stats, take_s1_stage_stats},
};
use serde_json::json;

#[test]
fn derived_and_neural_answers_identify_the_same_checkpoint() {
    let input = json!({"state":"Find the annual total", "questions":{"source":{
        "type":"choice", "criteria":{"a":"Annual report", "b":"Weekly forecast"}
    }}});
    let derived = reflex_search::judge::derive_choice_from_relevance(
        &input,
        &[("a".into(), 4.0), ("b".into(), 0.0)].into(),
    );
    assert_eq!(derived["answers"]["source"]["choice"], "a");
    assert_eq!(derived["model"], "reflex-search-1.0.0");
    if let Some(path) = std::env::var_os("S1_ARTIFACT_DIR") {
        let engine = S1Engine::load(std::path::Path::new(&path)).unwrap();
        let answers = engine.decide_batch_items(&[input]).unwrap();
        assert_eq!(answers[0]["model"], derived["model"]);
    }
}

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
            let source = std::fs::canonicalize(std::path::Path::new(&path).join(name)).unwrap();
            #[cfg(unix)]
            std::os::unix::fs::symlink(source, dir.join(name)).unwrap();
            #[cfg(not(unix))]
            std::fs::copy(source, dir.join(name)).unwrap();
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
    args["caller_model"] = json!("glm-5.4");
    let report = calibrate(Some(&e), args.clone())
        .structured_content
        .unwrap();
    assert_eq!(report["cv_report"]["caller_model"], "glm-5.4");
    assert_eq!(report["cv_report"]["validation_cases"], 0);
    assert!(report["adapter_token"].is_null());
    let mut validation = args["cases"][0].clone();
    validation["split"] = json!("validation");
    validation["text"] = json!(json!({"url":"https://example.org/other","title":"Another report","extracted":true,"document_intent":"find fact","markdown":"A different report."}).to_string());
    args["cases"].as_array_mut().unwrap().push(validation);
    let split = calibrate(Some(&e), args.clone());
    assert!(split.is_error && split.content[0].contains("group crosses splits"));
    args["cases"][1]["group_id"] = json!("other");
    args["cases"][1]["text"] = args["cases"][0]["text"].clone();
    let leak = calibrate(Some(&e), args.clone());
    assert!(leak.is_error && leak.content[0].contains("duplicate extraction"));
    args["cases"].as_array_mut().unwrap().pop();
    args.as_object_mut().unwrap().remove("caller_model");
    args["rollouts"] = json!([]);
    assert!(calibrate(Some(&e), args).is_error);
}

#[test]
fn empty_atomic_search_has_recovery_guidance_without_progress() {
    let Some(path) = std::env::var_os("S1_ARTIFACT_DIR") else {
        return;
    };
    let engine = S1Engine::load(std::path::Path::new(&path)).unwrap();
    let args = json!({"intent":"Find release dates","query":"Rust release history"});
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
    assert!(data["zero_result_guidance"].is_string());
    assert!(data.get("next_step").is_none());
}
#[test]
fn model_routes_checkpoint_and_sdk_adapters_without_neural_search() {
    let Some(path) = std::env::var_os("S1_ARTIFACT_DIR") else {
        return;
    };
    let dir = std::path::Path::new(&path);
    reflex_search::weights::verify_artifact_dir(dir).unwrap();
    let engine = S1Engine::load(dir).unwrap();
    let cal = engine.artifact_calibration();
    let selected = cal["selected_arms"].as_object().unwrap();
    assert_eq!(selected.len(), 13);
    let active: Vec<_> = cal["model_adapters"]
        .as_object()
        .unwrap()
        .keys()
        .filter(|id| {
            !resolve_artifact_model_adapter(Some(cal), id)
                .unwrap()
                .is_identity()
        })
        .collect();
    assert_eq!(active.len(), 16);
    for model in active {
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
        if let Some(arm) = selected.get(model) {
            assert_eq!(a.worth_reading.is_some(), arm != "P");
        } else {
            assert!(a.extract_relevance.is_some());
        }
        let args = json!({"intent":"Rust compiler versions","query":"rust releases"});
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
        assert_eq!(take_s1_stage_stats().state_passes, 0, "{model}");
    }
}
