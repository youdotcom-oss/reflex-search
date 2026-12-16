use reflex_mcp_stdio::judge::{
    CandidateKnowledgeHit, CandidateWebHit, DocToScore, preflight_sub_queries_with_s1,
    rank_and_route_with_s1, score_extracted_docs_with_s1, select_bounded_gate2_candidates,
};
use reflex_mcp_stdio::s1_engine::S1Engine;
use reflex_mcp_stdio::schemas::{
    FanoutSubQueryInput, NextStepHint, PerceivedDifficulty, UnifiedEvidenceItem,
};
use reflex_mcp_stdio::weights::verify_artifact_dir;
use std::path::PathBuf;

fn cached_d0_artifact_dir() -> Option<PathBuf> {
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
fn bounds_cpu_gate2_candidates_to_14_web_4_know_12_choice_while_preserving_branch_leaders() {
    let web_hits: Vec<CandidateWebHit> = (0..30)
        .map(|idx| CandidateWebHit {
            query: if idx == 25 {
                "branch-3-query".to_string()
            } else {
                "branch-0-query".to_string()
            },
            url: format!("https://example.org/doc-{idx}"),
            title: format!("Doc {idx}"),
            snippet: format!("Excerpt {idx}"),
            page_age: None,
            native_rank: (idx % 10) + 1,
            rrf_score: 0.4 / (1.0 + idx as f64),
            branch_count: 1,
            matched_branches: vec![if idx == 25 { 3 } else { idx % 3 }],
        })
        .collect();

    let know_hits: Vec<CandidateKnowledgeHit> = (0..8)
        .map(|idx| CandidateKnowledgeHit {
            query: "branch-0-query".to_string(),
            knowledge_type: Some("answer".to_string()),
            title: format!("Know {idx}"),
            description: format!("Fact {idx}"),
            attribution: vec!["Provider".to_string()],
            as_of: None,
            rrf_score: 0.2 / (1.0 + idx as f64),
            branch_count: 1,
        })
        .collect();

    let selected = select_bounded_gate2_candidates(&web_hits, &know_hits, 4, true, |_| false);
    assert!(selected.bounded_web.len() <= 14);
    assert!(selected.bounded_know.len() <= 4);
    assert_eq!(selected.choice_pool_limit, 12);
    assert!(
        selected
            .bounded_web
            .iter()
            .any(|h| h.url == "https://example.org/doc-25")
    );
}

#[test]
fn verifies_d0_sha256_and_executes_gate1_gate2_turn_adaptive_and_extract_scoring_on_cpu() {
    let Some(art_dir) = cached_d0_artifact_dir() else {
        return;
    };
    verify_artifact_dir(&art_dir).expect("SHA256 verification of v0.5.0 weights");

    let engine = S1Engine::load(&art_dir).expect("load S1Engine v0.5.0");

    // 1. Gate 1 fast-path when within ceiling and sharing intent tokens
    let subs_fast = vec![FanoutSubQueryInput {
        query: "Switzerland SNB CPI inflation 2022".to_string(),
        freshness: None,
        offset: None,
        count: None,
        extraction: None,
        extraction_source: None,
        knowledge: None,
        knowledge_count: None,
        safesearch: None,
        crawl_timeout: None,
        exclude_domains: None,
    }];
    let g1_fast = preflight_sub_queries_with_s1(
        Some(&engine),
        "What was Switzerland annual CPI inflation in 2022?",
        &subs_fast,
        2,
    )
    .expect("gate 1 fast-path");
    assert_eq!(g1_fast.s1_latency_ms, 0);
    assert_eq!(g1_fast.accepted_sub_queries.len(), 1);

    // 2. Gate 1 S1 ranking when over ceiling (3 sub-queries for Easy ceiling = 2)
    let subs_over = vec![
        FanoutSubQueryInput {
            query: "Switzerland annual CPI inflation 2022 SNB".to_string(),
            freshness: None,
            offset: None,
            count: None,
            extraction: None,
            extraction_source: None,
            knowledge: None,
            knowledge_count: None,
            safesearch: None,
            crawl_timeout: None,
            exclude_domains: None,
        },
        FanoutSubQueryInput {
            query: "banana bread baking temperature flour".to_string(),
            freshness: None,
            offset: None,
            count: None,
            extraction: None,
            extraction_source: None,
            knowledge: None,
            knowledge_count: None,
            safesearch: None,
            crawl_timeout: None,
            exclude_domains: None,
        },
        FanoutSubQueryInput {
            query: "Swiss National Bank 2022 inflation report".to_string(),
            freshness: None,
            offset: None,
            count: None,
            extraction: None,
            extraction_source: None,
            knowledge: None,
            knowledge_count: None,
            safesearch: None,
            crawl_timeout: None,
            exclude_domains: None,
        },
    ];
    let g1_s1 = preflight_sub_queries_with_s1(
        Some(&engine),
        "What was Switzerland annual CPI inflation in 2022?",
        &subs_over,
        2,
    )
    .expect("gate 1 S1 preflight");
    assert!(g1_s1.accepted_sub_queries.len() <= 2);
    assert!(
        g1_s1
            .accepted_sub_queries
            .iter()
            .any(|q| q.query.contains("CPI") || q.query.contains("Swiss"))
    );

    // 3. Gate 2 ranking + mirror suppression + Turn-Adaptive recommended_extract_urls (Round 1 vs Round 3)
    let web_hits = vec![
        CandidateWebHit {
            query: "Switzerland SNB CPI 2022".to_string(),
            url: "https://www.snb.ch/en/publications/annual-report-2022".to_string(),
            title: "SNB Annual Report 2022 — Inflation and Monetary Policy".to_string(),
            snippet: "In 2022, annual average CPI inflation in Switzerland stood at 2.8%, driven by energy and imported goods.".to_string(),
            page_age: Some("2023-03-20".to_string()),
            native_rank: 1,
            rrf_score: 0.4,
            branch_count: 2,
            matched_branches: vec![0, 1],
        },
        CandidateWebHit {
            query: "Switzerland SNB CPI 2022".to_string(),
            url: "https://www.bfs.admin.ch/bfs/en/home/statistics/prices/cpi-2022.html".to_string(),
            title: "Federal Statistical Office — Consumer Price Index 2022".to_string(),
            snippet: "Swiss Consumer Price Index annual average rose 2.8% in 2022 compared with 0.6% in 2021.".to_string(),
            page_age: None,
            native_rank: 2,
            rrf_score: 0.33,
            branch_count: 1,
            matched_branches: vec![0],
        },
        CandidateWebHit {
            query: "Switzerland SNB CPI 2022".to_string(),
            url: "https://example.com/gardening/tulips".to_string(),
            title: "Spring Tulip Planting Guide".to_string(),
            snippet: "Plant tulip bulbs in autumn in well-drained soil.".to_string(),
            page_age: None,
            native_rank: 3,
            rrf_score: 0.28,
            branch_count: 1,
            matched_branches: vec![0],
        },
    ];
    let g2_r1 = rank_and_route_with_s1(
        Some(&engine),
        "Compare the SNB 2022 annual CPI breakdown table and FSO monthly CPI series",
        PerceivedDifficulty::Hard,
        &web_hits,
        &[],
        2,
        false,
        1,
    )
    .expect("gate 2 round 1");
    assert_eq!(g2_r1.backend, "rust-cpu");
    assert_eq!(g2_r1.next_step, NextStepHint::Read);
    assert!(g2_r1.recommended_extract_urls.len() >= 2);
    // Authoritative SNB & FSO sources rank ahead of off-topic hit purely via S1 semantic scoring
    assert!(
        matches!(&g2_r1.evidence[0], UnifiedEvidenceItem::WebHighlight { domain, .. } if domain == "snb.ch" || domain == "bfs.admin.ch")
    );

    let g2_r3 = rank_and_route_with_s1(
        Some(&engine),
        "Compare the SNB 2022 annual CPI breakdown table and FSO monthly CPI series",
        PerceivedDifficulty::Hard,
        &web_hits,
        &[],
        2,
        false,
        3,
    )
    .expect("gate 2 round 3");
    assert!(g2_r3.recommended_extract_urls.len() <= 1);
    assert!(g2_r1.next_step_reason.contains("outstanding claims"));
    assert!(
        g2_r3.next_step_reason.contains("outstanding claims")
            || g2_r3.next_step_reason.contains("other requirements remain")
    );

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
    let ext_s1 = score_extracted_docs_with_s1(Some(&engine), &docs);
    assert!(ext_s1.used_s1);
    assert!(ext_s1.scores[0].meets_intent);
    assert!(!ext_s1.scores[1].meets_intent);
    assert!(ext_s1.scores[0].intent_match_score > ext_s1.scores[1].intent_match_score);

    let ext_lex = score_extracted_docs_with_s1(None, &docs);
    assert!(!ext_lex.used_s1);
    assert!(ext_lex.scores[0].meets_intent);
    assert!(!ext_lex.scores[1].meets_intent);
}

#[test]
fn exposes_unit_norm_encode_states_z() {
    let Some(art_dir) = cached_d0_artifact_dir() else {
        return;
    };
    let engine = S1Engine::load(&art_dir).expect("load S1Engine v0.5.0");
    let zs = engine.encode_states_z(&[(
        "extracted_doc".to_string(),
        "Intent: Check NCT00974311\nSource: clinicaltrials.gov/study/NCT00974311".to_string(),
    )]);
    assert_eq!(zs.len(), 1);
    assert_eq!(zs[0].len(), 768);
    let norm_sq: f32 = zs[0].iter().map(|x| x * x).sum();
    assert!((norm_sq - 1.0).abs() < 1e-4);
}
