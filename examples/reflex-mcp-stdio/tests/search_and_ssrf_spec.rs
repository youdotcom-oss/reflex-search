use reflex_mcp_stdio::schemas::{
    ExtractionSource, KnowledgeMode, KnowledgeQuery, SearchExtractionMode, SearchQuery,
};
use reflex_mcp_stdio::search::prepare_search;
use reflex_mcp_stdio::ssrf::assert_public_http_url;
use reflex_mcp_stdio::usage::{
    build_you_usage_meta, merge_billed_usage, parse_billed_usage_header,
};
use serde_json::json;

#[test]
fn honors_explicit_hybrid_settings() {
    let fetch_query = SearchQuery {
        query: "semiconductor tariff exemptions 2026 site:ustr.gov lang:en loc:us".to_string(),
        freshness: None,
        offset: None,
        count: Some(40),
        extraction: Some(SearchExtractionMode::FullPage),
        extraction_source: Some(ExtractionSource::Fetch),
        knowledge: Some(KnowledgeQuery {
            mode: Some(KnowledgeMode::Off),
            count: None,
        }),
        safesearch: None,
        crawl_timeout: Some(20),
        exclude_domains: None,
    };
    let fetch = prepare_search(&fetch_query).unwrap();
    assert_eq!(fetch.query, "semiconductor tariff exemptions 2026");
    assert_eq!(fetch.include_domains, Some(vec!["ustr.gov".to_string()]));
    assert_eq!(fetch.body["count"], json!(40));
    assert_eq!(fetch.body["knowledge"], serde_json::Value::Null);
    assert_eq!(fetch.body["country"], json!("US"));
    assert_eq!(fetch.body["language"], json!("EN"));
    assert_eq!(
        fetch.body["extraction"],
        json!({"extraction_mode":"full_page","extraction_source":"fetch","full_page":{"extraction_formats":["markdown"]}})
    );
    assert_eq!(fetch.body["crawl_timeout"], 20);

    let blend_query = SearchQuery {
        query: "semiconductor tariff schedule filetype:.pdf".to_string(),
        freshness: Some("year".to_string()),
        offset: None,
        count: Some(30),
        extraction: Some(SearchExtractionMode::FullPage),
        extraction_source: Some(ExtractionSource::Blend),
        knowledge: Some(KnowledgeQuery::default()),
        safesearch: None,
        crawl_timeout: Some(15),
        exclude_domains: Some(vec!["reuters.com".to_string()]),
    };
    let blend = prepare_search(&blend_query).unwrap();
    assert_eq!(blend.query, "semiconductor tariff schedule filetype:pdf");
    assert_eq!(blend.body["count"], json!(30));
    assert_eq!(blend.body["crawl_timeout"], json!(15));
    assert_eq!(blend.body["exclude_domains"], json!(["reuters.com"]));
    assert_eq!(
        blend.body["extraction"],
        json!({
            "extraction_mode": "full_page",
            "extraction_source": "blend",
            "full_page": { "extraction_formats": ["markdown"] }
        })
    );

    let invalid_query = SearchQuery {
        extraction: Some(SearchExtractionMode::Highlights),
        extraction_source: Some(ExtractionSource::Fetch),
        ..blend_query
    };
    assert!(prepare_search(&invalid_query).is_err());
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
