use reflex_mcp_stdio::adapter::{
    AdapterPolicyWire, CURRENT_ENCODER_FINGERPRINT, LOCAL_UNSIGNED_DEV_HMAC_KEY, QuantizedVecWire,
    ReflexAdapterWirePayload, VerifyAdapterOutcome, WireHeadShift, apply_adapter_prob_shift,
    encode_int8_vec, sign_reflex_adapter_token, verify_reflex_adapter_token,
};
use reflex_mcp_stdio::s1_engine::S1Engine;
use reflex_mcp_stdio::server::ReflexMcpServer;
use reflex_search::runtime::{ReflexRuntime, RuntimeConfig};
use rmcp::{
    ServiceExt,
    model::{
        CallToolRequestParams, DIRECTORY_MIME_TYPE, GetSkillRequestParams,
        ReadResourceDirectoryRequestParams, ReadResourceRequestParams, ResourceContents,
    },
};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::Arc;

fn test_server(engine: Option<Arc<S1Engine>>) -> ReflexMcpServer {
    let config = RuntimeConfig {
        default_api_key: Some("test-key".into()),
        ..Default::default()
    };
    ReflexMcpServer {
        runtime: ReflexRuntime::with_engine(config, engine).unwrap(),
    }
}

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

fn collect_missing_descriptions(node: &Value, path: &str, out: &mut Vec<String>) {
    let Some(obj) = node.as_object() else {
        return;
    };
    if let Some(props) = obj.get("properties").and_then(Value::as_object) {
        for (prop_name, prop_val) in props {
            if prop_name == "kind" {
                continue;
            }
            let p_path = format!("{path}.{prop_name}");
            let has_desc = prop_val
                .get("description")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.trim().is_empty());
            if !has_desc {
                out.push(p_path.clone());
            }
            collect_missing_descriptions(prop_val, &p_path, out);
        }
    }
    if let Some(defs) = obj.get("$defs").and_then(Value::as_object) {
        for (def_name, def_val) in defs {
            collect_missing_descriptions(def_val, &format!("{path}.$defs.{def_name}"), out);
        }
    }
    if let Some(items) = obj.get("items") {
        collect_missing_descriptions(items, &format!("{path}[]"), out);
    }
    for union_key in ["anyOf", "oneOf", "allOf"] {
        if let Some(arr) = obj.get(union_key).and_then(Value::as_array) {
            for (i, branch) in arr.iter().enumerate() {
                collect_missing_descriptions(branch, &format!("{path}.{union_key}[{i}]"), out);
            }
        }
    }
}

#[tokio::test]
async fn enforces_header_only_adapter_transport_complete_descriptions_and_sep2640_skills() {
    let srv = test_server(None);

    let (c_io, s_io) = tokio::io::duplex(256 * 1024);
    tokio::spawn(async move {
        let running = srv.serve(s_io).await.expect("serve");
        let _ = running.waiting().await;
    });
    let client = ().serve(c_io).await.expect("connect");

    // 1. Server MUST declare SEP-2640 `io.modelcontextprotocol/skills` with `directoryRead: true`
    let peer_info = client.peer_info().expect("peer info");
    assert!(
        peer_info.capabilities.supports_skills(),
        "Expected io.modelcontextprotocol/skills capability"
    );
    assert!(
        peer_info.capabilities.supports_directory_read(),
        "Expected directoryRead: true on skills capability"
    );

    // 2. Tools list: 3 tools, 100% recursive descriptions, and ZERO `adapter` field in search/extract inputSchema
    let tools = client.list_all_tools().await.expect("list tools");
    let names: Vec<&str> = tools.iter().map(|t| t.name.as_ref()).collect();
    assert_eq!(names, vec!["you-search", "you-extract", "you-calibrate"]);

    for t in &tools {
        let desc = t.description.as_deref().unwrap_or("").trim();
        assert!(
            desc.len() > 80,
            "Tool '{}' missing full operational description",
            t.name
        );
        let in_val = Value::Object((*t.input_schema).clone());
        if t.name == "you-search" || t.name == "you-extract" {
            assert!(
                in_val["properties"].get("adapter").is_none(),
                "Tool '{}' must NOT expose `adapter` in inputSchema (transport header only)",
                t.name
            );
        }
        let mut missing_in = Vec::new();
        collect_missing_descriptions(&in_val, &format!("{}.input", t.name), &mut missing_in);
        assert!(
            missing_in.is_empty(),
            "Missing inputSchema property descriptions: {missing_in:?}"
        );

        let out_map = t
            .output_schema
            .as_ref()
            .expect("every tool must expose output_schema");
        let out_val = Value::Object((**out_map).clone());
        let mut missing_out = Vec::new();
        collect_missing_descriptions(&out_val, &format!("{}.output", t.name), &mut missing_out);
        assert!(
            missing_out.is_empty(),
            "Missing outputSchema property descriptions: {missing_out:?}"
        );
    }

    // 3. SEP-2640 `skills/list`, `skills/get`, `resources/read`, and `resources/directory/read`
    let skills = client.list_all_skills().await.expect("skills/list");
    assert_eq!(skills.len(), 2);
    let web_uri = "skill://you-web/SKILL.md";
    let web = skills.iter().find(|s| s.uri == web_uri).unwrap();
    assert_eq!(web.frontmatter.name, "you-web");
    assert!(!web.frontmatter.description.is_empty());
    web.validate().expect("valid you-web skill");
    let fetched = client
        .get_skill(GetSkillRequestParams::new(web_uri))
        .await
        .unwrap();
    assert_eq!(fetched.skill, *web);
    let entries = client
        .read_resource_directory(ReadResourceDirectoryRequestParams::new("skill://you-web"))
        .await
        .unwrap();
    assert_eq!(entries.resources.len(), 1);
    assert_eq!(entries.resources[0].uri, web_uri);
    assert!(
        client
            .list_all_resources()
            .await
            .unwrap()
            .iter()
            .any(|r| r.uri == web_uri)
    );
    let file = client
        .read_resource(ReadResourceRequestParams::new(web_uri))
        .await
        .unwrap();
    let ResourceContents::TextResourceContents { text, .. } = &file.contents[0] else {
        panic!("expected Markdown");
    };
    assert!(text.starts_with("---\nname: you-web\n"));
    assert!(text.contains("you-search") && text.contains("you-extract"));
    let sk = skills
        .iter()
        .find(|s| s.frontmatter.name == "you-calibrate")
        .unwrap();
    assert_eq!(sk.uri, "skill://you-calibrate/SKILL.md");
    assert_eq!(sk.frontmatter.name, "you-calibrate");
    assert!(sk.validate().is_ok());

    let got = client
        .get_skill(GetSkillRequestParams::new("skill://you-calibrate/SKILL.md"))
        .await
        .expect("skills/get");
    assert_eq!(got.skill, *sk);

    let bad_get = client
        .get_skill(GetSkillRequestParams::new("skill://nonexistent/SKILL.md"))
        .await;
    assert!(bad_get.is_err(), "Unknown skill URI must return -32602");

    let root_dir = client
        .read_resource_directory(ReadResourceDirectoryRequestParams::new(
            "skill://you-calibrate",
        ))
        .await
        .expect("resources/directory/read root");
    assert!(
        root_dir
            .resources
            .iter()
            .any(|r| r.uri == "skill://you-calibrate/SKILL.md"
                && r.mime_type.as_deref() == Some("text/markdown"))
    );
    assert!(
        root_dir
            .resources
            .iter()
            .any(|r| r.uri == "skill://you-calibrate/references"
                && r.mime_type.as_deref() == Some(DIRECTORY_MIME_TYPE))
    );

    let refs_dir = client
        .read_resource_directory(ReadResourceDirectoryRequestParams::new(
            "skill://you-calibrate/references",
        ))
        .await
        .expect("resources/directory/read references");
    for name in [
        "contract.md",
        "trace-audit.md",
        "adapter-presets.md",
        "eval-and-grader-template.md",
    ] {
        assert!(
            refs_dir
                .resources
                .iter()
                .any(|r| r.uri == format!("skill://you-calibrate/references/{name}"))
        );
    }

    let skill_md_res = client
        .read_resource(ReadResourceRequestParams::new(
            "skill://you-calibrate/SKILL.md",
        ))
        .await
        .expect("resources/read SKILL.md");
    let md_text = match &skill_md_res.contents[0] {
        ResourceContents::TextResourceContents { text, .. } => text,
        _ => panic!("expected text markdown"),
    };
    assert!(md_text.starts_with("---\nname: you-calibrate\n"));
}

#[test]
fn packs_all_three_int8_heads_under_4kb_and_preserves_probability_accuracy() {
    let mut z = vec![0.0f32; 768];
    let mut w1 = vec![0.0f32; 768];
    let mut w2 = vec![0.0f32; 768];
    let mut w3 = vec![0.0f32; 768];
    for i in 0..768 {
        z[i] = ((i as f32) * 0.137).sin();
        w1[i] = ((i as f32) * 0.271).cos() * 0.04;
        w2[i] = ((i as f32) * 0.419).sin() * 0.035;
        w3[i] = ((i as f32) * 0.613).cos() * 0.045;
    }
    let z_norm = z.iter().map(|v| v * v).sum::<f32>().sqrt();
    for v in &mut z {
        *v /= z_norm;
    }

    let (q1, s1) = encode_int8_vec(&w1);
    let (q2, s2) = encode_int8_vec(&w2);
    let (q3, s3) = encode_int8_vec(&w3);
    let (qc, sc) = encode_int8_vec(&z);

    let tok = sign_reflex_adapter_token(
        &ReflexAdapterWirePayload {
            v: 1,
            encoder_fingerprint: CURRENT_ENCODER_FINGERPRINT.to_string(),
            kid: "k1".to_string(),
            preset_slug: Some("joint-3head-int8".to_string()),
            nn_floor: Some(0.55),
            centroids_f16: None,
            centroids_i8: Some(vec![QuantizedVecWire {
                q_i8: qc,
                scale: sc,
            }]),
            worth_reading: Some(WireHeadShift {
                delta_b: Some(-0.12),
                temp_scale: Some(1.05),
                w_f16: None,
                q_i8: Some(q1),
                q_scale: Some(s1),
            }),
            extract_relevance: Some(WireHeadShift {
                delta_b: Some(0.08),
                temp_scale: Some(0.95),
                w_f16: None,
                q_i8: Some(q2),
                q_scale: Some(s2),
            }),
            next_step_stop: Some(WireHeadShift {
                delta_b: Some(0.15),
                temp_scale: Some(1.02),
                w_f16: None,
                q_i8: Some(q3),
                q_scale: Some(s3),
            }),
            set_shape: None,
            policy: Some(AdapterPolicyWire {
                round2_hard_ceiling: Some(7),
                round3_max_extract_urls: Some(1),
                bm25_secondary_peak_ratio: Some(0.62),
                bare_root_min_score: Some(0.68),
                ..Default::default()
            }),
        },
        LOCAL_UNSIGNED_DEV_HMAC_KEY,
    )
    .expect("sign 3-head int8 token");

    assert!(
        tok.len() < 4_000,
        "Expected 3-head int8 rxa1 token < 4,000 bytes (HPACK table limit), got {} bytes",
        tok.len()
    );

    let VerifyAdapterOutcome::Ok(parsed) =
        verify_reflex_adapter_token(&tok, LOCAL_UNSIGNED_DEV_HMAC_KEY, "k1")
    else {
        panic!("expected valid int8 token");
    };

    // Exact float32 probability vs int8 quantized probability must agree within < 0.002
    let dot_exact: f64 = w1
        .iter()
        .zip(&z)
        .map(|(&a, &b)| (a as f64) * (b as f64))
        .sum();
    let logit_exact = (-0.12 + dot_exact) / 1.05;
    let p_exact = 1.0 / (1.0 + (-logit_exact).exp());
    let p_quant =
        apply_adapter_prob_shift(0.5, Some(&z), parsed.worth_reading.as_ref(), Some(&parsed));
    assert!(
        (p_exact - p_quant).abs() < 0.002,
        "int8 probability drift too high: exact={p_exact} vs quant={p_quant}"
    );
}

#[tokio::test]
async fn rejects_rollout_traces_with_base_adapter() {
    let Some(art_dir) = cached_model_artifact_dir() else {
        return;
    };
    let engine = Arc::new(S1Engine::load(&art_dir).expect("load S1 v0.5.0"));
    let srv = test_server(Some(engine));

    let (c_io, s_io) = tokio::io::duplex(512 * 1024);
    tokio::spawn(async move {
        let running = srv.serve(s_io).await.expect("serve");
        let _ = running.waiting().await;
    });
    let client = ().serve(c_io).await.expect("connect");

    // Option A: Rollout traces with `base_adapter: "qwen3.8-flash"` warm-start
    let mut rollouts = Vec::new();
    for i in 0..32 {
        let good_url = format!("https://www.sec.gov/Archives/edgar/data/1045810/10k-{i}.htm");
        let bad_url = format!("https://seo-spam.example/tips-{i}");
        rollouts.push(json!({
            "task_passed": i % 2 == 0,
            "turns_used": if i % 2 == 0 { 5 } else { 15 },
            "max_turns": 15,
            "cited_urls": if i % 2 == 0 { vec![good_url.clone()] } else { Vec::<String>::new() },
            "tool_calls": [
                {
                    "tool": "you-search",
                    "arguments": {
                        "intent": "Find FY2025 GAAP Data Center segment operating income",
                        "query": "FY2025 10-K Data Center operating income"
                    },
                    "result": {
                        "evidence": [
                            { "kind": "web_highlight", "url": good_url, "title": "Form 10-K Filing", "snippet": "Data Center operating income totaled $78,450 million in fiscal 2025." },
                            { "kind": "web_highlight", "url": bad_url, "title": "Top 10 Stocks Blog", "snippet": "Subscribe to our newsletter for daily stock picks!" }
                        ]
                    }
                },
                {
                    "tool": "you-extract",
                    "arguments": {
                        "requests": [{"url":format!("https://www.sec.gov/Archives/edgar/data/1045810/10k-{i}.htm"),"document_intent":"Extract FY2025 Data Center operating income"}]
                    },
                    "result": {
                        "results": [
                            {
                                "url": format!("https://www.sec.gov/Archives/edgar/data/1045810/10k-{i}.htm"),
                                "title": "Form 10-K Filing",
                                "markdown": "| Segment | Operating Income ($M) |\n| Data Center | $78,450 |",
                                "intent_match_score": 0.92,
                                "meets_intent": true
                            },
                            {
                                "url": format!("https://seo-spam.example/tips-{i}"),
                                "title": "Top 10 Stocks Blog",
                                "markdown": "Sign up now! Cookie policy and newsletter.",
                                "intent_match_score": 0.14,
                                "meets_intent": false
                            }
                        ]
                    }
                }
            ]
        }));
    }

    let cal_res = client
        .call_tool(
            CallToolRequestParams::new("you-calibrate").with_arguments(
                json!({
                    "base_adapter": "qwen3.8-flash",
                    "rollouts": rollouts
                })
                .as_object()
                .unwrap()
                .clone(),
            ),
        )
        .await
        .expect("call calibrate with rollouts");
    assert_eq!(cal_res.is_error, Some(true));
    assert!(cal_res.structured_content.is_none());
}
