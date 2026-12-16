use reflex_mcp_stdio::schemas::{
    ExtractionSource, FanoutSubQueryInput, KnowledgeMode, SearchExtractionMode, UnifiedEvidenceItem,
};
use reflex_mcp_stdio::search::{compute_suggested_exclude_domains, prepare_fanout_sub_query};
use reflex_mcp_stdio::ssrf::assert_public_http_url;
use reflex_mcp_stdio::usage::{
    build_you_usage_meta, merge_billed_usage, parse_billed_usage_header,
};
use serde_json::json;

#[test]
fn pins_round_1_to_highlights_and_core_knowledge_and_unlocks_hybrid_on_round_2() {
    let sub_r1 = FanoutSubQueryInput {
        query: "semiconductor tariff exemptions 2026 site:ustr.gov lang:en loc:us".to_string(),
        freshness: None,
        offset: None,
        count: Some(40),
        extraction: Some(SearchExtractionMode::FullPage),
        extraction_source: Some(ExtractionSource::Fetch),
        knowledge: Some(KnowledgeMode::Off),
        knowledge_count: None,
        safesearch: None,
        crawl_timeout: Some(20),
        exclude_domains: None,
    };
    let r1 = prepare_fanout_sub_query(&sub_r1, 1).expect("round 1 ok");
    assert_eq!(r1.query, "semiconductor tariff exemptions 2026");
    assert_eq!(r1.include_domains, Some(vec!["ustr.gov".to_string()]));
    assert_eq!(r1.body["count"], json!(20));
    assert_eq!(r1.body["knowledge"], json!({ "mode": "standard" }));
    assert_eq!(r1.body["country"], json!("US"));
    assert_eq!(r1.body["language"], json!("EN"));
    assert_eq!(
        r1.body["extraction"],
        json!({ "extraction_mode": "highlights" })
    );
    assert!(r1.body.get("crawl_timeout").is_none());

    let sub_r2 = FanoutSubQueryInput {
        query: "semiconductor tariff schedule filetype:.pdf".to_string(),
        freshness: Some("year".to_string()),
        offset: None,
        count: Some(30),
        extraction: Some(SearchExtractionMode::FullPage),
        extraction_source: Some(ExtractionSource::Blend),
        knowledge: Some(KnowledgeMode::Standard),
        knowledge_count: None,
        safesearch: None,
        crawl_timeout: Some(15),
        exclude_domains: Some(vec!["reuters.com".to_string()]),
    };
    let r2 = prepare_fanout_sub_query(&sub_r2, 2).expect("round 2 ok");
    assert_eq!(r2.query, "semiconductor tariff schedule filetype:pdf");
    assert_eq!(r2.body["count"], json!(30));
    assert_eq!(r2.body["crawl_timeout"], json!(15));
    assert_eq!(r2.body["exclude_domains"], json!(["reuters.com"]));
    assert_eq!(
        r2.body["extraction"],
        json!({
            "extraction_mode": "full_page",
            "extraction_source": "blend",
            "full_page": { "extraction_formats": ["markdown"] }
        })
    );

    let bad_r2 = FanoutSubQueryInput {
        extraction: Some(SearchExtractionMode::Highlights),
        extraction_source: Some(ExtractionSource::Fetch),
        ..sub_r2
    };
    assert!(prepare_fanout_sub_query(&bad_r2, 2).is_err());
}

#[test]
fn suggested_exclude_domains_protects_mandatory_site_subdomains_and_single_hit_hosts() {
    let subs = vec![
        FanoutSubQueryInput {
            query: "site:fcc.gov W6XY".to_string(),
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
            query: "SNB CPI 2022".to_string(),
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
    let evidence = vec![
        UnifiedEvidenceItem::WebHighlight {
            source_id: String::new(),
            url: "https://wireless2.fcc.gov/license/814907".to_string(),
            domain: "wireless2.fcc.gov".to_string(),
            title: "W6XY License".to_string(),
            highlights: "Active amateur radio license.".to_string(),
            page_age: None,
            matched_query: "W6XY".to_string(),
            branch_hits: None,
            relevance_score: 0.9,
            worth_reading_prob: None,
        },
        UnifiedEvidenceItem::WebHighlight {
            source_id: String::new(),
            url: "https://wireless2.fcc.gov/license/814907/history".to_string(),
            domain: "wireless2.fcc.gov".to_string(),
            title: "W6XY History".to_string(),
            highlights: "Renewal history.".to_string(),
            page_age: None,
            matched_query: "W6XY".to_string(),
            branch_hits: None,
            relevance_score: 0.86,
            worth_reading_prob: None,
        },
        UnifiedEvidenceItem::WebHighlight {
            source_id: String::new(),
            url: "https://en.wikipedia.org/wiki/Swiss_National_Bank".to_string(),
            domain: "en.wikipedia.org".to_string(),
            title: "Swiss National Bank".to_string(),
            highlights: "Central bank of Switzerland.".to_string(),
            page_age: None,
            matched_query: "SNB CPI 2022".to_string(),
            branch_hits: None,
            relevance_score: 0.85,
            worth_reading_prob: None,
        },
        UnifiedEvidenceItem::WebHighlight {
            source_id: String::new(),
            url: "https://www.snb.ch/en/cpi-2022".to_string(),
            domain: "snb.ch".to_string(),
            title: "SNB Annual Report".to_string(),
            highlights: "CPI averaged 2.8%.".to_string(),
            page_age: None,
            matched_query: "SNB CPI 2022".to_string(),
            branch_hits: None,
            relevance_score: 0.88,
            worth_reading_prob: None,
        },
        UnifiedEvidenceItem::WebHighlight {
            source_id: String::new(),
            url: "https://www.snb.ch/en/cpi-table-2022".to_string(),
            domain: "snb.ch".to_string(),
            title: "SNB Monthly CPI Table".to_string(),
            highlights: "Monthly CPI breakdown.".to_string(),
            page_age: None,
            matched_query: "SNB CPI 2022".to_string(),
            branch_hits: None,
            relevance_score: 0.84,
            worth_reading_prob: None,
        },
    ];
    let rec_urls = vec![
        "https://wireless2.fcc.gov/license/814907".to_string(),
        "https://en.wikipedia.org/wiki/Swiss_National_Bank".to_string(),
        "https://www.snb.ch/en/cpi-2022".to_string(),
    ];

    let suggested = compute_suggested_exclude_domains(
        "Check W6XY license on site:fcc.gov and SNB 2022 CPI",
        &subs,
        &evidence,
        &rec_urls,
        &[],
    );
    // Repeated non-mandatory host (>= 2 hits) is suggested; mandatory `site:fcc.gov` subdomain & single-hit host are preserved
    assert_eq!(suggested, vec!["snb.ch".to_string()]);
}

#[test]
fn ssrf_guard_accepts_public_http_and_blocks_private_loopback_and_non_http_urls() {
    assert!(assert_public_http_url("https://www.sec.gov/Archives/edgar/data/1/10k.htm").is_ok());
    assert!(assert_public_http_url("http://127.0.0.1:8080/internal").is_err());
    assert!(assert_public_http_url("http://localhost:3000/admin").is_err());
    assert!(assert_public_http_url("http://api.localhost/test").is_err());
    assert!(assert_public_http_url("http://169.254.169.254/latest/meta-data").is_err());
    assert!(assert_public_http_url("http://10.0.0.5/secret").is_err());
    assert!(assert_public_http_url("http://[::1]:8080/").is_err());
    assert!(assert_public_http_url("http://[::ffff:192.168.1.1]/").is_err());
    assert!(assert_public_http_url("file:///etc/passwd").is_err());
}

#[test]
fn aggregates_multi_call_x_ydc_usage_headers_and_estimated_cost_usd() {
    let b1 = parse_billed_usage_header(Some(
        r#"{"v":1,"usage":[{"sku":"web_search","count":1}],"estimated_cost_usd":0.005,"pricing":{"web_search":0.005}}"#,
    ));
    let b2 = parse_billed_usage_header(Some(
        r#"{"v":1,"usage":[{"sku":"web_search","count":1},{"sku":"extract_page","count":2}],"estimated_cost_usd":0.007}"#,
    ));
    let merged = merge_billed_usage(&[b1, b2]).expect("merged billed usage");
    assert_eq!(
        merged,
        json!({
            "v": 1,
            "usage": [
                { "sku": "web_search", "count": 2 },
                { "sku": "extract_page", "count": 2 }
            ],
            "estimated_cost_usd": 0.012,
            "pricing": { "web_search": 0.005 }
        })
    );

    let meta = build_you_usage_meta(
        "search",
        4,
        Some("full_page"),
        Some("blend"),
        Some(2),
        Some(merged),
    );
    assert_eq!(meta["sku"], json!("search"));
    assert_eq!(meta["pages_extracted"], json!(2));
    assert_eq!(meta["billed"]["estimated_cost_usd"], json!(0.012));
}
