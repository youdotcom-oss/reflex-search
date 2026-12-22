use reflex_mcp_stdio::judge::{DocToScore, score_extracted_docs_with_s1};
use reflex_mcp_stdio::s1_engine::S1Engine;
use reflex_mcp_stdio::weights::verify_artifact_dir;
use std::path::PathBuf;

fn cached_model_artifact_dir() -> Option<PathBuf> {
    if std::env::var("REFLEX_SKIP_WEIGHT_TESTS").as_deref() == Ok("1") {
        return None;
    }
    let dir = std::env::var("S1_ARTIFACT_DIR")
        .ok()
        .map(PathBuf::from)
        .unwrap_or_else(reflex_mcp_stdio::weights::default_artifact_cache_dir);
    dir.join("model.safetensors").is_file().then_some(dir)
}

#[test]
fn verifies_model_sha256_and_executes_extract_scoring_on_cpu() {
    let Some(art_dir) = cached_model_artifact_dir() else {
        return;
    };
    verify_artifact_dir(&art_dir).expect("SHA256 verification of v1.0.0 weights");

    let engine = S1Engine::load(&art_dir).expect("load S1Engine v1.0.0");
    // 4. ScoreHead extract relevance + lexical fallback
    let docs = vec![
        DocToScore {
            url: "https://www.snb.ch/en/cpi-2022".to_string(),
            title: "SNB Annual Report 2022".to_string(),
            markdown: "In 2022 Swiss annual average CPI inflation was 2.8% according to the Swiss National Bank.".to_string(),
            extracted: true,
            document_intent: "Switzerland 2022 annual average CPI inflation rate".to_string(),
        },
        DocToScore {
            url: "https://example.com/cookies".to_string(),
            title: "Chocolate Chip Cookie Recipe".to_string(),
            markdown: "Preheat oven to 350F. Mix butter, sugar, eggs, and chocolate chips.".to_string(),
            extracted: true,
            document_intent: "Switzerland 2022 annual average CPI inflation rate".to_string(),
        },
    ];
    let ext_s1 = score_extracted_docs_with_s1(Some(&engine), &docs).unwrap();
    assert!(ext_s1.used_s1);
    assert!(ext_s1.scores[0].meets_intent);
    assert!(!ext_s1.scores[1].meets_intent);
    assert!(ext_s1.scores[0].intent_match_score > ext_s1.scores[1].intent_match_score);

    let ext_lex = score_extracted_docs_with_s1(None, &docs).unwrap();
    assert!(!ext_lex.used_s1);
    assert!(ext_lex.scores[0].meets_intent);
    assert!(!ext_lex.scores[1].meets_intent);
}

#[test]
fn exposes_unit_norm_encode_states_z() {
    let Some(art_dir) = cached_model_artifact_dir() else {
        return;
    };
    let engine = S1Engine::load(&art_dir).expect("load S1Engine v1.0.0");
    let zs = engine.encode_states_z(&[(
        "extracted_doc".to_string(),
        "Intent: Check NCT00974311\nSource: clinicaltrials.gov/study/NCT00974311".to_string(),
    )]);
    assert_eq!(zs.len(), 1);
    assert_eq!(zs[0].len(), 768);
    let norm_sq: f32 = zs[0].iter().map(|x| x * x).sum();
    assert!((norm_sq - 1.0).abs() < 1e-4);
}
