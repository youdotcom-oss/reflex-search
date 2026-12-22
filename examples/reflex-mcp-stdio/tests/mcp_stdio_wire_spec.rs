use reflex_mcp_stdio::s1_engine::S1Engine;
use reflex_mcp_stdio::server::ReflexMcpServer;
use reflex_search::runtime::{ReflexRuntime, RuntimeConfig};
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
    let mut config = RuntimeConfig {
        default_api_key: None,
        search_url: format!("{mock_base}/v1/search"),
        extract_url: format!("{mock_base}/v1/extract"),
        client_info: "test-suite/1.0.0".to_string(),
        default_adapter_token: None,
        default_adapter_preset: None,

        ..Default::default()
    };
    let runtime = ReflexRuntime::with_engine(config.clone(), None).unwrap();
    let keyless_srv = ReflexMcpServer {
        runtime: runtime.clone(),
    };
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
                "query":"test"
                })
                .as_object()
                .unwrap()
                .clone(),
            ),
        )
        .await
        .expect("call_tool keyless");
    assert_eq!(keyless_res.is_error, Some(true));
    // Calibration is local, but stdio must enforce the live runtime credentials.
    for (key, denied) in [("", true), ("test-key", false), ("  ", true)] {
        runtime.configure(reflex_search::runtime::RuntimeDefaultsPatch {
            default_api_key: Some(key.into()),
            ..Default::default()
        });
        let result = client
            .call_tool(CallToolRequestParams::new("you-calibrate"))
            .await
            .unwrap();
        assert_eq!(result.is_error, Some(true));
        let message = result.content[0].as_text().unwrap();
        assert_eq!(
            message.text.contains("Authentication required"),
            denied,
            "{}",
            message.text
        );
    }
    assert_eq!(hit_counter.load(Ordering::SeqCst), 0);
    drop(client);
    let _ = srv_task.await;

    // 2. Authenticated server with live v1.0.0 S1Engine on CPU (or RRF fallback on cold CI)
    let Some(art_dir) = cached_model_artifact_dir() else {
        return;
    };
    let engine = Arc::new(S1Engine::load(&art_dir).expect("load S1 v1.0.0"));
    config.default_api_key = Some("ydc-test-key".to_string());
    let authed_srv = ReflexMcpServer {
        runtime: ReflexRuntime::with_engine(config, Some(engine)).unwrap(),
    };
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
                "query":"Switzerland SNB CPI inflation 2022"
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
    assert!(sc.get("round").is_none());
    let ev = sc["evidence"].as_array().expect("evidence array");
    assert!(ev.iter().any(|e| e["domain"] == json!("snb.ch")));
    let meta = search_res.meta.as_ref().expect("_meta");
    assert_eq!(meta.0["you/reflex"]["schema_version"], json!("1.0.0"));
    assert_eq!(meta.0["you/reflex"]["used_s1"], false);
    assert_eq!(meta.0["you/usage"]["sku"], json!("search"));
    assert_eq!(
        meta.0["you/usage"]["billed"]["estimated_cost_usd"],
        json!(0.005)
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

    let retired = client2
        .call_tool(
            CallToolRequestParams::new("you-search").with_arguments(
                json!({"intent":"Compare reports","sub_queries":[{"query":"Swiss CPI"}]})
                    .as_object()
                    .unwrap()
                    .clone(),
            ),
        )
        .await
        .unwrap();
    assert_eq!(retired.is_error, Some(true));
    // 5. Baseline 2: canonical registry URL passes without hint, while bare-root nav shells, soft-404s, and HTTP 404s emit search_site_scoped hints (suppressing deep-page and SSRF hints)
    let ext_b2 = client2
        .call_tool(
            CallToolRequestParams::new("you-extract").with_arguments(
                json!({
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
    assert!(sc_b2.get("next_round").is_none());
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

    let hits_before_lru = hit_counter.load(Ordering::SeqCst);
    let lru_e1 = client2
        .call_tool(
            CallToolRequestParams::new("you-extract").with_arguments(
                json!({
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
    assert!(
        lru_e1
            .structured_content
            .unwrap()
            .get("seen_extract_urls")
            .is_none()
    );

    let lru_e2 = client2
        .call_tool(
            CallToolRequestParams::new("you-extract").with_arguments(
                json!({
                    "requests": [
                        {
                            "url": "https://www.sec.gov/Archives/edgar/data/77/10k-lru-rs.htm#notes",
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
async fn atomic_stdio_publishes_and_runs_one_query_without_research_state() {
    let (base, hits) = spawn_mock_you_api().await;
    let bin = env!("CARGO_BIN_EXE_reflex-mcp-stdio");
    let transport = TokioChildProcess::new(Command::new(bin).configure(|cmd| {
        cmd.env("REFLEX_DISABLE_S1", "1")
            .env("YDC_API_KEY", "test-key")
            .env("YDC_SEARCH_API_URL", format!("{base}/v1/search"));
    }))
    .unwrap();
    let client = ().serve(transport).await.unwrap();
    let tools = serde_json::to_value(client.list_all_tools().await.unwrap()).unwrap();
    for retired in ["reflex-search", "reflex-extract"] {
        assert!(
            client
                .call_tool(CallToolRequestParams::new(retired))
                .await
                .is_err()
        );
    }
    let options = &tools[1]["inputSchema"]["properties"]["requests"]["items"]["properties"];
    assert_eq!(options["timeout"]["minimum"].as_f64(), Some(2.0));
    assert_eq!(options["timeout"]["maximum"].as_f64(), Some(100.0));
    assert_eq!(options["formats"]["minItems"], 1);
    assert_eq!(options["formats"]["maxItems"], 2);
    assert_eq!(options["formats"]["uniqueItems"], true);
    let schema = &tools[0]["inputSchema"];
    assert_eq!(schema["required"], json!(["query", "intent"]));
    assert!(schema["properties"].get("sub_queries").is_none());
    assert_eq!(
        tools[1]["inputSchema"]["properties"]
            .as_object()
            .unwrap()
            .len(),
        1
    );
    assert!(
        tools[0]["description"]
            .as_str()
            .unwrap()
            .contains("in parallel within the same turn")
    );
    let call = |args: Value| {
        CallToolRequestParams::new("you-search").with_arguments(args.as_object().unwrap().clone())
    };
    let invalid = client
        .call_tool(call(json!({"query":"missing intent"})))
        .await
        .unwrap();
    assert_eq!(invalid.is_error, Some(true));
    let result = client
        .call_tool(call(
            json!({"query":"Swiss CPI", "intent":"Find inflation figures"}),
        ))
        .await
        .unwrap();
    assert_eq!(hits.load(Ordering::SeqCst), 1);
    let view: Value = serde_json::from_str(&result.content[0].as_text().unwrap().text).unwrap();
    assert!(!view["evidence"].as_array().unwrap().is_empty());
    assert!(
        view.as_object()
            .unwrap()
            .keys()
            .all(|k| matches!(k.as_str(), "evidence" | "warnings"))
    );
    assert_eq!(result.meta.unwrap().0["you/reflex"]["atomic"], "field");
    client.cancel().await.unwrap();
}

#[tokio::test]
async fn spawns_compiled_stdio_binary_and_executes_tools_over_stdin_stdout() {
    let (mock_base, _) = spawn_mock_you_api().await;
    let bin_path = env!("CARGO_BIN_EXE_reflex-mcp-stdio");
    let art_opt = cached_model_artifact_dir();
    let expect_s1 = false;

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
    assert!(
        tool["description"]
            .as_str()
            .unwrap()
            .contains("issue complementary search calls in parallel within the same turn")
    );
    assert!(tools.iter().any(|t| {
        t.name == "you-extract"
            && t.description
                .as_deref()
                .unwrap()
                .contains("document_intent")
    }));
    let mut params = CallToolRequestParams::new("you-search").with_arguments(
        json!({
            "intent": "Find engineers in Geneva",
        "query":"engineers in Geneva","knowledge":{"count":3}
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
                "query":"Switzerland SNB CPI inflation 2022"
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
        json!("1.0.0")
    );
    assert_eq!(
        res.meta.as_ref().unwrap().0["you/reflex"]["used_s1"],
        json!(expect_s1)
    );
}
