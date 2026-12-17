use reflex_mcp_stdio::s1_engine::S1Engine;
use reflex_mcp_stdio::server::{ReflexConfig, ReflexMcpServer};
use rmcp::{
    ServiceExt,
    model::CallToolRequestParams,
    transport::{ConfigureCommandExt, TokioChildProcess},
};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::process::Command;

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

async fn spawn_mock_you_api() -> (String, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind mock");
    let addr = listener.local_addr().expect("local addr");
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_clone = hits.clone();

    tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            let h = hits_clone.clone();
            tokio::spawn(async move {
                let mut buf = Vec::new();
                let mut tmp = [0u8; 4096];
                let mut header_end = None;
                let mut content_len = 0usize;
                loop {
                    let Ok(n) = sock.read(&mut tmp).await else {
                        return;
                    };
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&tmp[..n]);
                    if header_end.is_none()
                        && let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n")
                    {
                        let hend = pos + 4;
                        header_end = Some(hend);
                        let head_str = String::from_utf8_lossy(&buf[..hend]);
                        for line in head_str.lines() {
                            if let Some(rest) =
                                line.to_ascii_lowercase().strip_prefix("content-length:")
                            {
                                content_len = rest.trim().parse().unwrap_or(0);
                            }
                        }
                    }
                    if let Some(hend) = header_end
                        && buf.len() >= hend + content_len
                    {
                        break;
                    }
                }
                h.fetch_add(1, Ordering::SeqCst);
                let Some(hend) = header_end else { return };
                let head_str = String::from_utf8_lossy(&buf[..hend]);
                let first_line = head_str.lines().next().unwrap_or("");
                let body_slice = &buf[hend..(hend + content_len).min(buf.len())];
                let req_json: Value = serde_json::from_slice(body_slice).unwrap_or(Value::Null);

                let (resp_body, usage_header) = if first_line.contains("/v1/search") {
                    let q_str = req_json["query"].as_str().unwrap_or("");
                    if q_str == "engineers in Geneva" {
                        assert_eq!(req_json["language"], "FR");
                        assert_eq!(req_json["knowledge"], json!({"mode":"pro","count":3}));
                        assert_eq!(req_json["boost_domains"], json!(["snb.ch"]));
                    }
                    if q_str.contains("dead-branch") {
                        let gw_to = "HTTP/1.1 504 Gateway Timeout\r\nContent-Length: 7\r\nConnection: close\r\n\r\ntimeout";
                        let _ = sock.write_all(gw_to.as_bytes()).await;
                        return;
                    }
                    let body = if q_str == "engineers in Geneva" {
                        json!({"results":{"knowledge":[{
                            "type":"people", "title":"Engineers in Geneva",
                            "attribution":[{"name":"Example directory"}],
                            "data":{"rows":[{"name":"Example"}],"total_rows":1,"truncated":false}
                        }]}})
                    } else {
                        json!({
                            "results": {
                                "web": [
                                    {
                                        "url": "https://www.snb.ch/en/cpi-2022",
                                        "title": "SNB Annual Report 2022",
                                        "contents": {
                                            "highlights": ["Swiss annual average CPI inflation stood at 2.8% in 2022."]
                                        }
                                    },
                                    {
                                        "url": "https://www.snb.ch/en/cpi-table-2022",
                                        "title": "SNB Monthly CPI Table 2022",
                                        "contents": {
                                            "highlights": ["Monthly Swiss CPI series for 2022."]
                                        }
                                    }
                                ],
                                "knowledge": [
                                    {
                                        "type": "answer",
                                        "title": "Switzerland CPI",
                                        "description": "2.8% annual average in 2022.",
                                        "as_of": "2022-12-31",
                                        "attribution": [{ "name": "OECD" }]
                                    }
                                ]
                            },
                            "metadata": { "query": req_json["query"], "latency": 0.05 }
                        })
                    };
                    (
                        body.to_string(),
                        r#"{"v":1,"usage":[{"sku":"web_search","count":1}],"estimated_cost_usd":0.005}"#,
                    )
                } else {
                    let url_str = req_json["url"].as_str().unwrap_or("");
                    let ext_src = req_json["extraction_source"].as_str();
                    if url_str.contains("supermoney.com/broken-path") {
                        let not_found = "HTTP/1.1 404 Not Found\r\nContent-Length: 9\r\nConnection: close\r\n\r\nNot Found";
                        let _ = sock.write_all(not_found.as_bytes()).await;
                        return;
                    }
                    if url_str.contains("timeout-then-cache.org") && ext_src != Some("cache") {
                        let gw_to = "HTTP/1.1 504 Gateway Timeout\r\nContent-Length: 7\r\nConnection: close\r\n\r\ntimeout";
                        let _ = sock.write_all(gw_to.as_bytes()).await;
                        return;
                    }
                    if url_str.contains("cold-seen.org") && ext_src == Some("cache") {
                        let miss = "HTTP/1.1 404 Not Found\r\nContent-Length: 4\r\nConnection: close\r\n\r\nmiss";
                        let _ = sock.write_all(miss.as_bytes()).await;
                        return;
                    }
                    let long_filing = [
                        "# Form 10-K Cover Page\nRegistrant: Example Therapeutics, Inc.",
                        &"Boilerplate risk factors text. ".repeat(600),
                        "## Consolidated Statements of Operations\nResearch and development share-based compensation was $18.4 million in FY2024.",
                        &"Unrelated lease commitments and legal proceedings text. ".repeat(700),
                        "## Note 11 — Patent Exclusivity Schedule\nFDA Orange Book exclusivity expires on November 14, 2031 under NDA 214890.",
                        &"Exhibits and signatures footer. ".repeat(400),
                    ]
                    .join("\n\n");
                    let body = if url_str.contains("sec.gov") {
                        json!({
                            "url": url_str,
                            "title": "Example Therapeutics Form 10-K",
                            "contents": { "full_page": { "markdown": long_filing } }
                        })
                    } else if url_str.contains("clinicaltrials.gov") {
                        json!({
                            "url": url_str,
                            "title": "NCT00974311 — Phase 3 Study",
                            "contents": { "full_page": { "markdown": "Study NCT00974311 enrolled 412 psoriasis participants across 14 clinical centers." } }
                        })
                    } else if url_str.contains("futuremeds.com") {
                        json!({
                            "url": "https://www.futuremeds.com/",
                            "title": "FutureMeds — Dedicated Clinical Research Sites",
                            "contents": { "full_page": { "markdown": "[About](https://futuremeds.com/about) | [Locations](https://futuremeds.com/locations) | [Patients](https://futuremeds.com/patients) | [Sponsors](https://futuremeds.com/sponsors) | [Careers](https://futuremeds.com/careers) | [News](https://futuremeds.com/news)\nWelcome to FutureMeds clinical trial sites across Europe." } }
                        })
                    } else if url_str.contains("nasdaq.com/rulebook/guessed") {
                        json!({
                            "url": url_str,
                            "title": "404 Page Not Found | Nasdaq Listing Center",
                            "contents": { "full_page": { "markdown": "# 404 Not Found\nThe page you requested could not be found on Listing Center." } }
                        })
                    } else {
                        json!({
                            "url": url_str,
                            "title": "Cookie Recipe",
                            "contents": { "full_page": { "markdown": "Bake butter and sugar at 350F for 11 minutes." } }
                        })
                    };
                    (
                        body.to_string(),
                        r#"{"v":1,"usage":[{"sku":"extract_page","count":1}],"estimated_cost_usd":0.001}"#,
                    )
                };

                let http_resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nX-YDC-Usage: {usage_header}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                    resp_body.len()
                );
                let _ = sock.write_all(http_resp.as_bytes()).await;
            });
        }
    });

    (format!("http://{addr}"), hits)
}

#[tokio::test]
async fn serves_reflex_search_and_extract_over_rmcp_duplex_and_rejects_keyless_calls() {
    let (mock_base, hit_counter) = spawn_mock_you_api().await;

    // 1. Keyless server rejects immediately with 0 upstream HTTP calls
    let keyless_srv = ReflexMcpServer::new(
        ReflexConfig {
            ydc_api_key: String::new(),
            search_api_url: format!("{mock_base}/v1/search"),
            extract_api_url: format!("{mock_base}/v1/extract"),
            client_info: "test-suite/0.5.0".to_string(),
            ..Default::default()
        },
        None,
    );
    let (c_io, s_io) = tokio::io::duplex(64 * 1024);
    let srv_task = tokio::spawn(async move {
        let running = keyless_srv.serve(s_io).await.expect("serve keyless");
        let _ = running.waiting().await;
    });
    let client = ().serve(c_io).await.expect("connect client");
    let tools = client.list_all_tools().await.expect("list tools");
    assert_eq!(tools.len(), 3);
    assert!(
        tools
            .iter()
            .any(|t| t.name == "you-search" && t.output_schema.is_some())
    );
    assert!(
        tools
            .iter()
            .any(|t| t.name == "you-extract" && t.output_schema.is_some())
    );

    let keyless_res = client
        .call_tool(
            CallToolRequestParams::new("you-search").with_arguments(
                json!({
                    "intent": "Keyless check",
                    "perceived_difficulty": "easy",
                    "sub_queries": [{ "query": "test" }]
                })
                .as_object()
                .unwrap()
                .clone(),
            ),
        )
        .await
        .expect("call_tool keyless");
    assert_eq!(keyless_res.is_error, Some(true));
    assert_eq!(hit_counter.load(Ordering::SeqCst), 0);
    drop(client);
    let _ = srv_task.await;

    // 2. Authenticated server with live v0.5.0 S1Engine on CPU (or RRF fallback on cold CI)
    let Some(art_dir) = cached_model_artifact_dir() else {
        return;
    };
    let engine = Arc::new(S1Engine::load(&art_dir).expect("load S1 v0.5.0"));
    let authed_srv = ReflexMcpServer::new(
        ReflexConfig {
            ydc_api_key: "ydc-test-key".to_string(),
            search_api_url: format!("{mock_base}/v1/search"),
            extract_api_url: format!("{mock_base}/v1/extract"),
            client_info: "test-suite/0.5.0".to_string(),
            ..Default::default()
        },
        Some(engine),
    );
    let (c_io2, s_io2) = tokio::io::duplex(128 * 1024);
    let srv_task2 = tokio::spawn(async move {
        let running = authed_srv.serve(s_io2).await.expect("serve authed");
        let _ = running.waiting().await;
    });
    let client2 = ().serve(c_io2).await.expect("connect authed client");

    let search_res = client2
        .call_tool(
            CallToolRequestParams::new("you-search").with_arguments(
                json!({
                    "intent": "What was Switzerland annual CPI inflation in 2022?",
                    "perceived_difficulty": "easy",
                    "round": 1,
                    "sub_queries": [
                        { "query": "Switzerland SNB CPI inflation 2022" },
                        { "query": "Swiss National Bank annual inflation 2022" }
                    ]
                })
                .as_object()
                .unwrap()
                .clone(),
            ),
        )
        .await
        .expect("reflex-search ok");
    assert_ne!(search_res.is_error, Some(true));
    let sc = search_res
        .structured_content
        .as_ref()
        .expect("structuredContent");
    assert_eq!(sc["round"], json!(1));
    let ev = sc["evidence"].as_array().expect("evidence array");
    assert!(ev.iter().any(|e| e["domain"] == json!("snb.ch")));
    assert!(
        sc["suggested_exclude_domains"]
            .as_array()
            .unwrap()
            .contains(&json!("snb.ch"))
    );
    let meta = search_res.meta.as_ref().expect("_meta");
    assert_eq!(meta.0["you/reflex"]["schema_version"], json!("0.5.0"));
    assert_eq!(meta.0["you/reflex"]["used_s1"], json!(true));
    assert_eq!(meta.0["you/usage"]["sku"], json!("search"));
    assert_eq!(
        meta.0["you/usage"]["billed"]["estimated_cost_usd"],
        json!(0.01)
    );

    // 3. reflex-extract: 1 window on single-facet intent vs 2 disjoint windows on uncovered multi-facet intent + per-item SSRF rejection
    let single_intent = "FDA Orange Book exclusivity expires NDA 214890";
    let ext_single = client2
        .call_tool(
            CallToolRequestParams::new("you-extract").with_arguments(
                json!({
                    "requests": [
                        { "url": "https://www.sec.gov/Archives/edgar/data/1/10k.htm", "document_intent": single_intent },
                        { "url": "http://127.0.0.1:8080/internal", "document_intent": "SSRF check" }
                    ]
                })
                .as_object()
                .unwrap()
                .clone(),
            ),
        )
        .await
        .expect("reflex-extract single");
    let sc_single = ext_single.structured_content.as_ref().unwrap();
    let md_single = sc_single["results"][0]["markdown"].as_str().unwrap();
    assert_eq!(md_single.matches("...[window #").count(), 1);
    assert_eq!(sc_single["results"][1]["extracted"], json!(false));
    assert!(
        sc_single["results"][1]["error"]
            .as_str()
            .unwrap()
            .contains("public http or https")
    );

    let doc_intent =
        "share-based compensation FY2024 and FDA Orange Book exclusivity expires NDA 214890";
    let ext_med = client2
        .call_tool(
            CallToolRequestParams::new("you-extract").with_arguments(
                json!({
                    "requests": [
                        { "url": "https://www.sec.gov/Archives/edgar/data/1/10k.htm", "document_intent": doc_intent }
                    ]
                })
                .as_object()
                .unwrap()
                .clone(),
            ),
        )
        .await
        .expect("reflex-extract medium multi-facet");
    let sc_med = ext_med.structured_content.as_ref().unwrap();
    let md_med = sc_med["results"][0]["markdown"].as_str().unwrap();
    assert_eq!(md_med.matches("...[window #").count(), 2);
    assert!(md_med.contains("$18.4 million"));
    assert!(md_med.contains("November 14, 2031"));

    let ext_hard = client2
        .call_tool(
            CallToolRequestParams::new("you-extract").with_arguments(
                json!({
                    "perceived_difficulty": "hard",
                    "requests": [
                        { "url": "https://www.sec.gov/Archives/edgar/data/1/10k.htm", "document_intent": doc_intent }
                    ]
                })
                .as_object()
                .unwrap()
                .clone(),
            ),
        )
        .await
        .expect("reflex-extract hard");
    let sc_hard = ext_hard.structured_content.as_ref().unwrap();
    let md_hard = sc_hard["results"][0]["markdown"].as_str().unwrap();
    assert_eq!(md_hard.matches("...[window #").count(), 2);
    assert!(md_hard.contains("$18.4 million"));
    assert!(md_hard.contains("November 14, 2031"));
    assert_eq!(
        ext_hard.meta.as_ref().unwrap().0["you/reflex"]["perceived_difficulty"],
        json!("hard")
    );

    // 4. Round 1 omits perceived_difficulty (defaults to medium ceiling=4), ignores caller easy/hard on Round 1, and honors caller overrides up to round 15
    let r1_omitted = client2
        .call_tool(
            CallToolRequestParams::new("you-search").with_arguments(
                json!({
                    "intent": "Compare SNB and FSO inflation tables",
                    "sub_queries": [
                        { "query": "SNB CPI 2022" },
                        { "query": "FSO CPI 2022" },
                        { "query": "OECD Switzerland CPI 2022" }
                    ]
                })
                .as_object()
                .unwrap()
                .clone(),
            ),
        )
        .await
        .expect("reflex-search omitted difficulty");
    assert_ne!(r1_omitted.is_error, Some(true));
    let sc_om = r1_omitted.structured_content.as_ref().unwrap();
    assert_eq!(sc_om["round"], json!(1));
    assert_eq!(sc_om["turn"], json!(1));
    assert_eq!(sc_om["next_turn"], json!(2));
    assert_eq!(sc_om["perceived_difficulty"], json!("medium"));
    assert_eq!(
        r1_omitted.meta.as_ref().unwrap().0["you/reflex"]["queries_accepted"],
        json!(3)
    );

    let r8_easy = client2
        .call_tool(
            CallToolRequestParams::new("you-search").with_arguments(
                json!({
                    "intent": "Verify final Switzerland CPI figure",
                    "perceived_difficulty": "easy",
                    "round": 8,
                    "turn": 9,
                    "turns_remaining": 6,
                    "sub_queries": [
                        { "query": "Switzerland CPI one" },
                        { "query": "Switzerland CPI two" },
                        { "query": "Switzerland CPI three" }
                    ]
                })
                .as_object()
                .unwrap()
                .clone(),
            ),
        )
        .await
        .expect("reflex-search round 8 easy");
    assert_ne!(r8_easy.is_error, Some(true));
    let sc_r8 = r8_easy.structured_content.as_ref().unwrap();
    assert_eq!(sc_r8["round"], json!(8));
    assert_eq!(sc_r8["turn"], json!(9));
    assert_eq!(sc_r8["next_turn"], json!(10));
    assert_eq!(sc_r8["perceived_difficulty"], json!("easy"));
    assert_eq!(
        r8_easy.meta.as_ref().unwrap().0["you/reflex"]["queries_accepted"],
        json!(2)
    );

    // 5. Baseline 2: canonical registry URL passes without hint, while bare-root nav shells, soft-404s, and HTTP 404s emit search_site_scoped hints (suppressing deep-page and SSRF hints)
    let ext_b2 = client2
        .call_tool(
            CallToolRequestParams::new("you-extract").with_arguments(
                json!({
                    "round": 1,
                    "turn": 1,
                    "turns_remaining": 14,
                    "requests": [
                        { "url": "https://clinicaltrials.gov/study/NCT00974311", "document_intent": "NCT00974311 psoriasis participant enrollment count" },
                        { "url": "https://www.futuremeds.com/", "document_intent": "Find Phase 3 psoriasis clinical trial site cities in Poland" },
                        { "url": "https://listingcenter.nasdaq.com/rulebook/guessed", "document_intent": "Nasdaq Rule 5810 minimum bid price deficiency grace period" },
                        { "url": "https://www.supermoney.com/broken-path", "document_intent": "SuperMoney personal loan APR methodology" },
                        { "url": "https://example.com/cookies", "document_intent": "Switzerland 2022 annual average CPI inflation rate" },
                        { "url": "http://127.0.0.1:8080/admin", "document_intent": "SSRF blocked check" }
                    ]
                })
                .as_object()
                .unwrap()
                .clone(),
            ),
        )
        .await
        .expect("reflex-extract baseline 2");
    let sc_b2 = ext_b2.structured_content.as_ref().unwrap();
    assert_eq!(sc_b2["round"], json!(1));
    assert_eq!(sc_b2["turn"], json!(1));
    assert_eq!(sc_b2["next_round"], json!(2));
    assert_eq!(sc_b2["next_turn"], json!(2));
    assert_eq!(sc_b2["results"][0]["meets_intent"], json!(true));
    assert!(sc_b2["results"][0].get("hint").is_none());

    assert_eq!(sc_b2["results"][1]["meets_intent"], json!(false));
    assert_eq!(
        sc_b2["results"][1]["hint"]["action"],
        json!("search_site_scoped")
    );
    assert_eq!(
        sc_b2["results"][1]["hint"]["domain"],
        json!("futuremeds.com")
    );
    assert!(
        sc_b2["results"][1]["hint"]["suggested_query"]
            .as_str()
            .unwrap()
            .contains("site:futuremeds.com")
    );

    assert_eq!(sc_b2["results"][2]["meets_intent"], json!(false));
    assert_eq!(
        sc_b2["results"][2]["hint"]["domain"],
        json!("listingcenter.nasdaq.com")
    );

    assert_eq!(sc_b2["results"][3]["extracted"], json!(false));
    assert_eq!(
        sc_b2["results"][3]["hint"]["domain"],
        json!("supermoney.com")
    );

    assert_eq!(sc_b2["results"][4]["meets_intent"], json!(false));
    assert!(sc_b2["results"][4].get("hint").is_none());

    assert_eq!(sc_b2["results"][5]["extracted"], json!(false));
    assert!(sc_b2["results"][5].get("hint").is_none());

    // 6. v0.4.4: partial-branch resilience + seen_query_hashes dedupe + multi-intent RAM LRU & timeout->cache fallback
    let partial_res = client2
        .call_tool(
            CallToolRequestParams::new("you-search").with_arguments(
                json!({
                    "intent": "Check Switzerland 2022 CPI across SNB and FSO",
                    "sub_queries": [
                        { "query": "SNB CPI 2022" },
                        { "query": "FSO CPI 2022" },
                        { "query": "site:oecd.org dead-branch CPI" }
                    ]
                })
                .as_object()
                .unwrap()
                .clone(),
            ),
        )
        .await
        .expect("partial resilience search");
    assert_ne!(partial_res.is_error, Some(true));
    let sc_part = partial_res.structured_content.as_ref().unwrap();
    let seen_q = sc_part["seen_query_hashes"].as_array().unwrap();
    assert_eq!(seen_q.len(), 2);
    let m_part = &partial_res.meta.as_ref().unwrap().0["you/reflex"];
    assert_eq!(m_part["search_calls"], json!(2));
    assert!(
        sc_part["validation_warnings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w.as_str().unwrap_or("").contains("dead-branch"))
    );

    let hits_before_lru = hit_counter.load(Ordering::SeqCst);
    let lru_e1 = client2
        .call_tool(
            CallToolRequestParams::new("you-extract").with_arguments(
                json!({
                    "round": 2,
                    "requests": [
                        {
                            "url": "https://www.sec.gov/Archives/edgar/data/77/10k-lru-rs.htm",
                            "document_intent": "share-based compensation FY2024"
                        }
                    ]
                })
                .as_object()
                .unwrap()
                .clone(),
            ),
        )
        .await
        .expect("lru turn 1");
    let hits_after_e1 = hit_counter.load(Ordering::SeqCst);
    assert_eq!(hits_after_e1, hits_before_lru + 1);
    let seen_ext = lru_e1.structured_content.as_ref().unwrap()["seen_extract_urls"].clone();

    let lru_e2 = client2
        .call_tool(
            CallToolRequestParams::new("you-extract").with_arguments(
                json!({
                    "round": 3,
                    "seen_extract_urls": seen_ext,
                    "requests": [
                        {
                            "url": "https://sec.gov/Archives/edgar/data/77/10k-lru-rs.htm",
                            "document_intent": "FDA Orange Book exclusivity expires NDA 214890"
                        }
                    ]
                })
                .as_object()
                .unwrap()
                .clone(),
            ),
        )
        .await
        .expect("lru turn 2");
    assert_eq!(hit_counter.load(Ordering::SeqCst), hits_after_e1);
    assert_eq!(
        lru_e2.meta.as_ref().unwrap().0["you/reflex"]["cache_hits"],
        json!(1)
    );
    assert!(
        lru_e2.structured_content.as_ref().unwrap()["results"][0]["markdown"]
            .as_str()
            .unwrap()
            .contains("November 14, 2031")
    );

    let fallback_ext = client2
        .call_tool(
            CallToolRequestParams::new("you-extract").with_arguments(
                json!({
                    "round": 3,
                    "seen_extract_urls": ["cold-seen.org/filing"],
                    "requests": [
                        { "url": "https://cold-seen.org/filing", "document_intent": "Cookie baking temperature" },
                        { "url": "https://timeout-then-cache.org/doc", "document_intent": "Cookie baking temperature" }
                    ]
                })
                .as_object()
                .unwrap()
                .clone(),
            ),
        )
        .await
        .expect("fallback extract");
    let sc_fb = fallback_ext.structured_content.as_ref().unwrap();
    assert_eq!(sc_fb["results"][0]["extracted"], json!(true));
    assert_eq!(sc_fb["results"][1]["extracted"], json!(true));

    drop(client2);
    let _ = srv_task2.await;
}

#[tokio::test]
async fn spawns_compiled_stdio_binary_and_executes_tools_over_stdin_stdout() {
    let (mock_base, _) = spawn_mock_you_api().await;
    let bin_path = env!("CARGO_BIN_EXE_reflex-mcp-stdio");
    let art_opt = cached_model_artifact_dir();
    let expect_s1 = art_opt.is_some();

    let transport = TokioChildProcess::new(Command::new(bin_path).configure(|cmd| {
        cmd.env("YDC_API_KEY", "ydc-stdio-test-key")
            .env("YDC_SEARCH_API_URL", format!("{mock_base}/v1/search"))
            .env("YDC_EXTRACT_API_URL", format!("{mock_base}/v1/extract"))
            .env("RAYON_NUM_THREADS", "4");
        if let Some(ref dir) = art_opt {
            cmd.env("S1_ARTIFACT_DIR", dir);
        } else {
            cmd.env("REFLEX_DISABLE_S1", "1");
        }
    }))
    .expect("spawn stdio child process");

    let client = ().serve(transport).await.expect("handshake over stdio");
    let tools = client
        .list_all_tools()
        .await
        .expect("list tools over stdio");
    assert_eq!(tools.len(), 3);
    let search = tools.iter().find(|t| t.name == "you-search").unwrap();
    let tool = serde_json::to_value(search).unwrap();
    let controls = &tool["_meta"]["com.you.com/search"]["schema"]["properties"];
    assert_eq!(controls.as_object().unwrap().len(), 11);
    assert_eq!(
        controls["knowledge"]["properties"]["count"]["maximum"].as_f64(),
        Some(25.0)
    );
    assert!(!tool["inputSchema"].to_string().contains("boost_domains"));
    for t in tools.iter().filter(|t| t.name != "you-calibrate") {
        assert!(
            t.description
                .as_deref()
                .unwrap()
                .starts_with("Cite supporting URLs beside claims.")
        );
    }
    let mut params = CallToolRequestParams::new("you-search").with_arguments(
        json!({
            "intent": "Find engineers in Geneva",
            "sub_queries": [{"query": "engineers in Geneva", "knowledge":{"count":3}}]
        })
        .as_object()
        .unwrap()
        .clone(),
    );
    params.meta = Some(serde_json::from_value(json!({
        "com.you.com/search": {"language":"FR","knowledge":{"mode":"pro"},"boost_domains":["snb.ch"]}
    })).unwrap());
    let host = client.call_tool(params.clone()).await.unwrap();
    let answer = host.structured_content.unwrap();
    assert_eq!(
        answer["evidence"][0]["data"]["rows"][0]["name"], "Example",
        "{answer}"
    );
    assert_eq!(host.meta.unwrap().0["you/reflex"]["used_s1"], expect_s1);
    params.meta =
        Some(serde_json::from_value(json!({"com.you.com/search":{"language":"invalid"}})).unwrap());
    assert_eq!(client.call_tool(params).await.unwrap().is_error, Some(true));

    let res = client
        .call_tool(
            CallToolRequestParams::new("you-search").with_arguments(
                json!({
                    "intent": "What was Switzerland annual CPI inflation in 2022?",
                    "perceived_difficulty": "easy",
                    "round": 1,
                    "sub_queries": [{ "query": "Switzerland SNB CPI inflation 2022" }]
                })
                .as_object()
                .unwrap()
                .clone(),
            ),
        )
        .await
        .expect("call reflex-search over stdio");
    assert_ne!(res.is_error, Some(true));
    assert_eq!(
        res.meta.as_ref().unwrap().0["you/reflex"]["schema_version"],
        json!("0.5.0")
    );
    assert_eq!(
        res.meta.as_ref().unwrap().0["you/reflex"]["used_s1"],
        json!(expect_s1)
    );
}
