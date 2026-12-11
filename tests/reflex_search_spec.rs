use reflex_search::{
    ffi::{
        reflex_search_buf_free, reflex_search_call, reflex_search_free, reflex_search_load,
        reflex_search_tool_contracts,
    },
    page_cache::PublicPageLru,
    pipeline::{
        ExtractPlanOutcome, PlanContext, SearchPlanOutcome, UpstreamExtractSlotResponse,
        UpstreamSearchBranchResponse, extract_plan, extract_reduce_shared, search_plan,
        search_reduce,
    },
    s1_engine::S1Engine,
    tool_specs::{ToolProjection, canonical_tool_contracts, project_tool_contracts},
};
use serde_json::{Value, json};
use std::path::PathBuf;

fn cached_v046_artifact_dir() -> Option<PathBuf> {
    if std::env::var("REFLEX_SKIP_WEIGHT_TESTS").as_deref() == Ok("1") {
        return None;
    }
    let dir = std::env::var("S1_ARTIFACT_DIR")
        .ok()
        .map(PathBuf::from)
        .unwrap_or_else(reflex_search::weights::default_artifact_cache_dir);
    dir.join("model.safetensors").is_file().then_some(dir)
}

fn assert_all_properties_described(schema: &Value, path: &str) {
    if let Some(props) = schema.get("properties").and_then(Value::as_object) {
        for (k, prop) in props {
            let child = format!("{path}.{k}");
            let has_desc = prop
                .get("description")
                .and_then(Value::as_str)
                .is_some_and(|d| !d.trim().is_empty());
            let has_ref = prop.get("$ref").is_some();
            let union_desc = prop
                .get("anyOf")
                .or_else(|| prop.get("oneOf"))
                .and_then(Value::as_array)
                .is_some_and(|arr| {
                    arr.iter().any(|u| {
                        u.get("description")
                            .and_then(Value::as_str)
                            .is_some_and(|d| !d.trim().is_empty())
                    })
                });
            assert!(
                has_desc || has_ref || union_desc,
                "Missing description on schema property: {child}"
            );
            assert_all_properties_described(prop, &child);
        }
    }
    if let Some(defs) = schema
        .get("$defs")
        .or_else(|| schema.get("definitions"))
        .and_then(Value::as_object)
    {
        for (dk, dv) in defs {
            assert_all_properties_described(dv, &format!("{path}.$defs.{dk}"));
        }
    }
    if let Some(items) = schema.get("items") {
        assert_all_properties_described(items, &format!("{path}[]"));
    }
    for comb in ["anyOf", "oneOf", "allOf"] {
        if let Some(arr) = schema.get(comb).and_then(Value::as_array) {
            for (i, sub) in arr.iter().enumerate() {
                assert_all_properties_described(sub, &format!("{path}.{comb}[{i}]"));
            }
        }
    }
}

#[test]
fn projects_all_four_wire_formats_with_complete_input_and_output_descriptions() {
    for c in canonical_tool_contracts(true) {
        assert!(
            c.description.len() > 80,
            "Tool {} missing rich description",
            c.name
        );
        assert_all_properties_described(&c.input_schema, &format!("{}.input", c.name));
        assert_all_properties_described(&c.output_schema, &format!("{}.output", c.name));
        if c.name == "you-search" || c.name == "you-extract" {
            let props = c.input_schema["properties"].as_object().unwrap();
            assert!(
                !props.contains_key("adapter"),
                "{} inputSchema must not expose adapter",
                c.name
            );
            let raw_in = serde_json::to_string(&c.input_schema).unwrap();
            assert!(
                !raw_in.contains("\"$defs\"") && !raw_in.contains("\"$ref\""),
                "{} inputSchema must inline all $defs/$ref for LLM tool-calling compatibility: {raw_in}",
                c.name
            );
            assert!(
                !raw_in.contains("\"null\""),
                "{} inputSchema must flatten nullable Option types into plain JSON Schema types: {raw_in}",
                c.name
            );
        }
    }

    // 1. MCP includes both inputSchema and outputSchema
    let mcp = project_tool_contracts(ToolProjection::Mcp, true);
    let mcp_arr = mcp.as_array().unwrap();
    assert_eq!(mcp_arr.len(), 3);
    assert!(mcp_arr[0]["inputSchema"].is_object());
    assert!(mcp_arr[0]["outputSchema"].is_object());
    assert_eq!(mcp_arr[0]["annotations"]["readOnlyHint"], json!(true));

    // 2. OpenAiChat omits output_schema by default (strict provider safe), includes when opted in
    let oa_strict = project_tool_contracts(
        ToolProjection::OpenAiChat {
            include_output_schema: false,
        },
        false,
    );
    let oa_arr = oa_strict.as_array().unwrap();
    assert_eq!(oa_arr.len(), 2);
    assert_eq!(oa_arr[0]["type"], json!("function"));
    assert!(oa_arr[0]["function"]["parameters"].is_object());
    assert!(oa_arr[0]["function"].get("output_schema").is_none());

    let oa_rich = project_tool_contracts(
        ToolProjection::OpenAiChat {
            include_output_schema: true,
        },
        false,
    );
    assert!(oa_rich[0]["function"]["output_schema"].is_object());

    // 3. OpenResponses uses flat FunctionTool shape
    let resp_strict = project_tool_contracts(
        ToolProjection::OpenResponses {
            include_output_schema: false,
        },
        false,
    );
    assert_eq!(resp_strict[0]["type"], json!("function"));
    assert_eq!(resp_strict[0]["name"], json!("you-search"));
    assert!(resp_strict[0]["parameters"].is_object());
    assert!(resp_strict[0].get("output_schema").is_none());

    let resp_rich = project_tool_contracts(
        ToolProjection::OpenResponses {
            include_output_schema: true,
        },
        false,
    );
    assert!(resp_rich[0]["output_schema"].is_object());

    // 4. AnthropicMessages always omits output_schema
    let anth = project_tool_contracts(ToolProjection::AnthropicMessages, false);
    assert_eq!(anth[0]["name"], json!("you-search"));
    assert!(anth[0]["input_schema"].is_object());
    assert!(anth[0].get("output_schema").is_none());
}

#[test]
fn sans_io_search_plan_and_reduce_enforce_budgets_zdr_and_model_adapters() {
    // Budget exhausted check
    let exhausted = search_plan(
        None,
        json!({
            "intent": "Check SNB rate",
            "sub_queries": [{ "query": "SNB policy rate" }]
        }),
        PlanContext {
            max_branches: Some(0),
            ..PlanContext::default()
        },
    );
    assert!(matches!(exhausted, SearchPlanOutcome::BudgetExhausted));

    // Round 2 with an explicit `round2_hard_ceiling = 6` adapter token caps 9 hard sub_queries to 6 and strips knowledge under ZDR
    let ceil_wire = reflex_search::adapter::ReflexAdapterWirePayload {
        v: 1,
        encoder_fingerprint: reflex_search::adapter::CURRENT_ENCODER_FINGERPRINT.to_string(),
        kid: reflex_search::adapter::resolve_adapter_active_kid(),
        preset_slug: Some("muse-wonder-1.0".to_string()),
        nn_floor: None,
        centroids_f16: None,
        centroids_i8: None,
        worth_reading: None,
        extract_relevance: None,
        next_step_stop: None,
        set_shape: None,
        policy: Some(reflex_search::adapter::AdapterPolicyWire {
            round2_hard_ceiling: Some(6),
            ..Default::default()
        }),
    };
    let ceil_tok = reflex_search::adapter::sign_reflex_adapter_token(
        &ceil_wire,
        &reflex_search::adapter::resolve_adapter_hmac_secret(),
    )
    .expect("sign test adapter");
    let sub_queries: Vec<Value> = (0..9)
        .map(|i| json!({ "query": format!("\"exact segment {i}\" operating margin 2025") }))
        .collect();
    let planned = search_plan(
        None,
        json!({
            "intent": "Compare multi-region operating margins across 9 segments",
            "round": 2,
            "perceived_difficulty": "hard",
            "sub_queries": sub_queries,
        }),
        PlanContext {
            adapter_token: Some(ceil_tok),
            zdr_bypass: true,
            ..PlanContext::default()
        },
    );
    let SearchPlanOutcome::Ready { state } = planned else {
        panic!("expected Ready search plan");
    };
    assert_eq!(state.branches.len(), 6);
    for b in &state.branches {
        assert!(b.primary_body.get("knowledge").is_none());
        assert!(b.relaxed_fallback_body.is_some());
    }

    let mock_responses: Vec<UpstreamSearchBranchResponse> = state
        .branches
        .iter()
        .map(|b| UpstreamSearchBranchResponse {
            branch_idx: b.branch_idx,
            executed_query: Some(b.normalized_query.clone()),
            used_relaxed_retry: false,
            calls_made: 1,
            data: json!({
                "results": {
                    "web": [{
                        "url": format!("https://sec.gov/Archives/edgar/data/seg-{}.htm", b.branch_idx),
                        "title": format!("Form 10-K Segment {}", b.branch_idx),
                        "contents": { "highlights": ["Operating margin reached 34.2%."] }
                    }]
                }
            }),
            billed: Some(json!({ "v": 1, "usage": [{ "sku": "web_search", "count": 1 }] })),
            fatal_error: None,
            recoverable_error: None,
        })
        .collect();

    let reduced = search_reduce(None, *state, &mock_responses);
    assert!(!reduced.is_error);
    let sc = reduced.structured_content.unwrap();
    assert_eq!(sc["adapter_applied"], json!("muse-wonder-1.0"));
    assert_eq!(sc["evidence"].as_array().unwrap().len(), 6);
    assert!(!reduced.prune_events.is_empty());
    let meta = reduced.meta.unwrap();
    assert_eq!(meta["you/usage"]["billed"]["usage"][0]["count"], json!(6));
}

#[test]
fn sans_io_extract_plan_and_reduce_enforce_ssrf_lru_cache_and_recovery_hints() {
    let cache = std::sync::Mutex::new(PublicPageLru::default());
    let plan1 = extract_plan(
        None,
        &mut cache.lock().unwrap(),
        json!({
            "round": 2,
            "requests": [
                { "url": "http://127.0.0.1:8080/admin", "document_intent": "Read internal admin" },
                { "url": "https://sec.gov/Archives/edgar/data/1045810/filing.htm", "document_intent": "Find Data Center revenue" },
                { "url": "https://example.com/", "document_intent": "Specific Q4 2025 gross margin table" }
            ]
        }),
        PlanContext::default(),
    );
    let ExtractPlanOutcome::Ready { state: state1 } = plan1 else {
        panic!("expected Ready extract plan");
    };
    assert!(state1.slots[0].pre_resolved.as_ref().unwrap().ssrf_blocked);
    assert!(state1.slots[1].primary_body.is_some());
    assert!(state1.slots[2].primary_body.is_some());

    let res1 = extract_reduce_shared(
        None,
        &cache,
        *state1,
        &[
            UpstreamExtractSlotResponse {
                slot_idx: 1,
                raw_json: Some(json!({
                    "url": "https://sec.gov/Archives/edgar/data/1045810/filing.htm",
                    "title": "NVIDIA Form 10-K",
                    "contents": { "full_page": { "markdown": "## Segment Revenue\nData Center revenue was $115,186 million in FY2025." } }
                })),
                billed: None,
                upstream_zdr: false,
                http_status_error: None,
                transport_error: None,
            },
            UpstreamExtractSlotResponse {
                slot_idx: 2,
                raw_json: Some(json!({
                    "url": "https://example.com/",
                    "title": "Home",
                    "contents": { "full_page": { "markdown": "Welcome! Home | About | Pricing | Contact Us" } }
                })),
                billed: None,
                upstream_zdr: false,
                http_status_error: None,
                transport_error: None,
            },
        ],
    );
    assert!(!res1.is_error);
    let sc1 = res1.structured_content.unwrap();
    assert_eq!(sc1["results"][0]["extracted"], json!(false));
    assert!(sc1["results"][0].get("hint").is_none());
    assert_eq!(sc1["results"][1]["extracted"], json!(true));
    assert_eq!(sc1["results"][2]["meets_intent"], json!(false));
    assert_eq!(
        sc1["results"][2]["hint"]["action"],
        json!("search_site_scoped")
    );

    // Second call on immutable sec.gov URL hits in-RAM PublicPageLru with zero HTTP body needed!
    let plan2 = extract_plan(
        None,
        &mut cache.lock().unwrap(),
        json!({
            "round": 3,
            "requests": [
                { "url": "https://sec.gov/Archives/edgar/data/1045810/filing.htm", "document_intent": "Data Center revenue FY2025" }
            ]
        }),
        PlanContext::default(),
    );
    let ExtractPlanOutcome::Ready { state: state2 } = plan2 else {
        panic!("expected Ready plan2");
    };
    assert_eq!(state2.cache_hits, 1);
    assert!(state2.slots[0].primary_body.is_none());
    assert!(state2.slots[0].pre_resolved.is_some());
}

#[test]
fn c_abi_ffi_roundtrips_tool_contracts_search_plan_and_bm25_cleanly() {
    unsafe {
        let req = br#"{"format":"open_ai_chat","include_output_schema":false}"#;
        let mut out_len = 0u64;
        let ptr = reflex_search_tool_contracts(req.as_ptr(), req.len() as u64, &mut out_len);
        assert!(!ptr.is_null());
        let slice = std::slice::from_raw_parts(ptr, out_len as usize);
        let tools: Value = serde_json::from_slice(slice).unwrap();
        reflex_search_buf_free(ptr, out_len);
        assert_eq!(tools.as_array().unwrap().len(), 2);

        let handle = reflex_search_load(std::ptr::null(), 0);
        assert!(!handle.is_null());

        let op = b"bm25_window";
        let bm25_req = br#"{"markdown":"Alpha section.\n\nData Center revenue reached $115.2B in fiscal 2025.","intent":"Data Center revenue 2025","max_chars":4000}"#;
        let mut bm_len = 0u64;
        let bm_ptr = reflex_search_call(
            handle,
            op.as_ptr(),
            op.len() as u64,
            bm25_req.as_ptr(),
            bm25_req.len() as u64,
            &mut bm_len,
        );
        assert!(!bm_ptr.is_null());
        let bm_val: Value =
            serde_json::from_slice(std::slice::from_raw_parts(bm_ptr, bm_len as usize)).unwrap();
        reflex_search_buf_free(bm_ptr, bm_len);
        assert!(bm_val["content"].as_str().unwrap().contains("$115.2B"));

        reflex_search_free(handle);
    }
}

#[test]
fn handles_multibyte_utf8_tokens_without_panicking_in_operator_normalization() {
    let planned = search_plan(
        None,
        json!({
            "intent": "Vérifier le taux d'intérêt à Genève et Zürich",
            "round": 1,
            "sub_queries": [
                { "query": "Genève Zürich inflation site:snb.ch lang:fr loc:ch filetype:.pdf" },
                { "query": "Münchener Rück 2025 Solvency II ratio" }
            ]
        }),
        PlanContext::default(),
    );
    let SearchPlanOutcome::Ready { state } = planned else {
        panic!("expected Ready search plan on multibyte UTF-8 queries");
    };
    assert_eq!(state.branches.len(), 2);
    assert_eq!(
        state.branches[0].primary_body["include_domains"],
        json!(["snb.ch"])
    );
    assert_eq!(state.branches[0].primary_body["language"], json!("FR"));
    assert_eq!(state.branches[0].primary_body["country"], json!("CH"));
}

#[test]
fn loads_v046_calibration_json_and_17_model_int8_adapters() {
    let Some(v046_dir) = cached_v046_artifact_dir() else {
        return;
    };
    let eng = S1Engine::load(&v046_dir).expect("load v0.4.6 S1Engine");
    let cal = eng.artifact_calibration();
    assert!(matches!(cal["version"].as_str(), Some("0.4.7" | "0.4.6")));
    // 17 catalog models plus optional non-catalog entries (e.g. ergo-1.0) added via Discovery hillclimb.
    assert!(cal["model_adapters"].as_object().unwrap().len() >= 17);

    // Unknown/anonymous caller resolves cleanly to unshifted v0.4.6 identity
    let def_res = reflex_search::adapter::resolve_inbound_reflex_adapter_with_artifact(
        Some(cal),
        None,
        None,
        None,
        None,
        "secret",
        "k1",
    );
    assert!(!def_res.explicit);
    assert!(def_res.adapter.expect("consensus adapter").is_identity());

    // Active v0.4.6 adapters carry compact int8 shifts/policies; identity models carry clean pass-through payloads
    for slug in [
        "qwen3.8-flash",
        "kimi-k3.1-pro",
        "minimax-m3",
        "muse-wonder-1.0",
    ] {
        let m_res = reflex_search::adapter::resolve_inbound_reflex_adapter_with_artifact(
            Some(cal),
            Some(slug),
            None,
            None,
            None,
            "secret",
            "k1",
        );
        assert!(m_res.explicit);
        let ad = m_res.adapter.unwrap_or_else(|| panic!("missing {slug}"));
        assert_eq!(ad.preset_slug, slug);
        assert!(
            !ad.is_identity(),
            "{slug} should carry active v0.4.6 adapter"
        );
    }
    for slug in [
        "glm-5.3",
        "qwen4-max",
        "qwen3.8-max",
        "kimi-k3",
        "deepseek-v4.1-flash",
        "deepseek-v4-pro",
        "muse-spark-1.3",
        "muse-ember-1.0",
        "mercury-3",
        "beam-501b-a23b",
        "gpt-oss-120b",
    ] {
        let m_res = reflex_search::adapter::resolve_inbound_reflex_adapter_with_artifact(
            Some(cal),
            Some(slug),
            None,
            None,
            None,
            "secret",
            "k1",
        );
        assert!(m_res.explicit);
        let ad = m_res.adapter.unwrap_or_else(|| panic!("missing {slug}"));
        assert_eq!(ad.preset_slug, slug);
        assert!(
            ad.is_identity(),
            "{slug} should resolve to explicit identity"
        );
    }

    // Discovery-hillclimbed per-model policies (v0.4.7.2): R1 floors + ergo over-searcher preset.
    for (slug, want_floor) in [
        ("glm-5.4", 0.70),
        ("glm-5.3-flash", 0.70),
        ("minimax-m3", 0.70),
    ] {
        let r = reflex_search::adapter::resolve_inbound_reflex_adapter_with_artifact(
            Some(cal),
            Some(slug),
            None,
            None,
            None,
            "secret",
            "k1",
        );
        let ad = r.adapter.unwrap_or_else(|| panic!("missing {slug}"));
        assert_eq!(
            ad.policy.r1_highlight_floor,
            Some(want_floor),
            "{slug} R1 floor"
        );
    }
    let ergo = reflex_search::adapter::resolve_inbound_reflex_adapter_with_artifact(
        Some(cal),
        Some("ergo-1.0"),
        None,
        None,
        None,
        "secret",
        "k1",
    )
    .adapter
    .expect("ergo adapter");
    assert_eq!(ergo.policy.broad_taper_round, Some(5));
    assert_eq!(ergo.policy.round3_max_extract_urls, Some(1));
}

#[test]
fn desugar_and_zero_centered_calibration_preserve_base_rate_and_recovery_hints() {
    let Some(art_dir) = cached_v046_artifact_dir() else {
        return;
    };
    let eng = S1Engine::load(&art_dir).expect("load S1Engine");

    let mut rollouts = Vec::new();
    for i in 0..24 {
        let cited_url = format!("https://www.sec.gov/Archives/edgar/data/1045810/10k-{i}.htm");
        let uncited_ok_url = format!("https://finance-blog.example/nvidia-summary-{i}");
        rollouts.push(reflex_search::schemas::CalibrateRolloutInput {
            task_id: Some(format!("disc-task-{i}")),
            task_passed: true,
            turns_used: 6,
            max_turns: Some(15),
            cited_urls: vec![cited_url.clone()],
            tool_calls: vec![
                reflex_search::schemas::CalibrateRolloutToolCall {
                    tool: "you-search".to_string(),
                    arguments: json!({
                        "intent": "Find FY2025 GAAP Data Center segment operating income from Form 10-K",
                        "round": 1,
                        "sub_queries": [{ "query": "NVIDIA FY2025 10-K Data Center operating income" }]
                    }),
                    result: json!({
                        "perceived_difficulty": "medium",
                        "evidence": [
                            {
                                "kind": "web_highlight",
                                "url": cited_url,
                                "title": "NVIDIA FY2025 Form 10-K",
                                "highlights": "Note 17 Segment Information: Data Center operating income was $78,450 million in FY2025.",
                                "matched_query": "NVIDIA FY2025 10-K Data Center operating income"
                            },
                            {
                                "kind": "web_highlight",
                                "url": uncited_ok_url,
                                "title": "Tech Stock Commentary Blog",
                                "highlights": "Investors are watching AI chip demand across cloud providers this quarter.",
                                "matched_query": "NVIDIA FY2025 10-K Data Center operating income"
                            }
                        ]
                    }),
                },
                reflex_search::schemas::CalibrateRolloutToolCall {
                    tool: "you-extract".to_string(),
                    arguments: json!({
                        "document_intent": "Verify FY2025 Data Center segment operating income table",
                        "round": 2
                    }),
                    result: json!({
                        "results": [
                            {
                                "url": format!("https://www.sec.gov/Archives/edgar/data/1045810/10k-{i}.htm"),
                                "title": "NVIDIA FY2025 Form 10-K",
                                "markdown": "## Note 17 — Segment Information\n| Segment | FY2025 Operating Income ($M) |\n| Data Center | $78,450 |",
                                "intent_match_score": 0.91,
                                "meets_intent": true
                            },
                            {
                                "url": format!("https://finance-blog.example/nvidia-summary-{i}"),
                                "title": "Tech Stock Commentary Blog",
                                "markdown": "General market commentary without segment operating income tables or SEC figures.",
                                "intent_match_score": 0.52,
                                "meets_intent": true
                            }
                        ]
                    }),
                },
            ],
        });
    }

    let (worth_cases, ext_cases, stop_cases, _) =
        reflex_search::pipeline::desugar_rollouts_and_structured_items(&rollouts, &[]);

    // 1. Wire `highlights` must populate `Excerpt:` (not empty `snippet`), and runtime templates must match judge.rs
    assert!(
        worth_cases[0].text.contains("Note 17 Segment Information"),
        "worth_cases must read wire `highlights` field: {}",
        worth_cases[0].text
    );
    assert!(
        ext_cases[0].text.contains("Lead:") && ext_cases[0].text.contains("Matched Window:"),
        "ext_cases must match runtime score_extracted_docs_with_s1_adapted template: {}",
        ext_cases[0].text
    );
    assert!(
        stop_cases[0].text.contains("Difficulty:")
            && stop_cases[0].text.contains("Top fused returns"),
        "stop_cases must match runtime fanout_summary template: {}",
        stop_cases[0].text
    );

    // 2. Uncited extracted pages on passing rollouts with non-empty cited_urls must be labeled false (not dropped!)
    let ext_neg = ext_cases.iter().filter(|c| !c.outcome).count();
    let worth_neg = worth_cases.iter().filter(|c| !c.outcome).count();
    assert_eq!(
        ext_neg, 24,
        "Uncited extracted pages must provide negative supervision"
    );
    assert_eq!(
        worth_neg, 24,
        "Uncited extracted search hits must provide negative supervision"
    );

    // 3. Zero-centered directional calibration must keep |delta_b| <= 0.05 and preserve bare-root recovery hints
    let cal_res = reflex_search::pipeline::calibrate(
        Some(&eng),
        json!({
            "rollouts": rollouts,
        }),
    );
    assert!(!cal_res.is_error);
    let sc = cal_res.structured_content.unwrap();
    assert_eq!(sc["graduated"], json!(true));
    let tok = sc["adapter_token"].as_str().expect("graduated token");
    let wire = reflex_search::adapter::decode_reflex_adapter_token_wire(tok).expect("decode wire");
    if let Some(wr) = &wire.worth_reading {
        assert!(
            wr.delta_b.unwrap_or(0.0).abs() <= 0.05,
            "worth_reading delta_b must stay near 0, got {:?}",
            wr.delta_b
        );
    }
    if let Some(er) = &wire.extract_relevance {
        assert!(
            er.delta_b.unwrap_or(0.0).abs() <= 0.05,
            "extract_relevance delta_b must stay near 0, got {:?}",
            er.delta_b
        );
    }

    // Bare-root nav shell must still fail `meets_intent` and emit `search_site_scoped` recovery hint!
    let mut cache = PublicPageLru::default();
    let ExtractPlanOutcome::Ready { state } = extract_plan(
        Some(&eng),
        &mut cache,
        json!({
            "round": 1,
            "requests": [
                { "url": "https://investor.example.com/", "document_intent": "FY2025 segment operating income table" }
            ]
        }),
        PlanContext {
            adapter_token: Some(tok.to_string()),
            ..PlanContext::default()
        },
    ) else {
        panic!("expected Ready extract plan");
    };
    let reduced = extract_reduce_shared(
        Some(&eng),
        &std::sync::Mutex::new(cache),
        *state,
        &[UpstreamExtractSlotResponse {
            slot_idx: 0,
            raw_json: Some(json!({
                "url": "https://investor.example.com/",
                "title": "Investor Relations Home",
                "contents": {
                    "full_page": {
                        "markdown": "[Overview](/overview) | [Events](/events) | [Filings](/filings) | [Governance](/gov) | [Contact](/contact) | [FAQ](/faq)"
                    }
                }
            })),
            billed: None,
            upstream_zdr: false,
            http_status_error: None,
            transport_error: None,
        }],
    );
    let r_sc = reduced.structured_content.unwrap();
    assert_eq!(r_sc["results"][0]["meets_intent"], json!(false));
    assert_eq!(
        r_sc["results"][0]["hint"]["action"],
        json!("search_site_scoped")
    );
}

#[test]
fn breadth_aware_stopping_protects_multifacet_round4_research_and_stops_focused_oversearch() {
    let Some(art_dir) = cached_v046_artifact_dir() else {
        return;
    };
    let eng = S1Engine::load(&art_dir).expect("load S1Engine");

    let stop_adapter = reflex_search::adapter::VerifiedReflexAdapter {
        kid: "k1".to_string(),
        encoder_fingerprint: reflex_search::adapter::CURRENT_ENCODER_FINGERPRINT.to_string(),
        preset_slug: "test-oversearch".to_string(),
        nn_floor: 0.0,
        centroids: Vec::new(),
        worth_reading: None,
        extract_relevance: None,
        next_step_stop: Some(reflex_search::adapter::ParsedHeadShift {
            delta_b: 0.0,
            temp_scale: 1.0,
            w: Some(vec![0.02f32; 768]),
        }),
        set_shape: None,
        policy: reflex_search::adapter::ParsedAdapterPolicy {
            round2_hard_ceiling: Some(7),
            round3_max_extract_urls: Some(1),
            bm25_secondary_peak_ratio: Some(0.62),
            bare_root_min_score: Some(0.66),
            ..Default::default()
        },
    };

    // Branch A: Multi-clause research at Round 4 with partial coverage MUST keep reading (`NextStepHint::Read`)!
    let multifacet_hits = vec![
        reflex_search::judge::CandidateWebHit {
            query: "Volvo CE Mongolia dealer".to_string(),
            url: "https://www.volvoce.com/global/en/dealer-locator/mongolia-spec-sheet".to_string(),
            title: "Volvo Construction Equipment — Mongolia Dealer & Cold-Climate Specification Table".to_string(),
            snippet: "See Section 4 PDF specification table for -40C Arctic package hydraulic fluid and dealer service intervals.".to_string(),
            page_age: None,
            native_rank: 1,
            rrf_score: 0.42,
            branch_count: 1,
            matched_branches: vec![0],
        },
        reflex_search::judge::CandidateWebHit {
            query: "Barloworld Mongolia warehouse".to_string(),
            url: "https://www.barloworld-equipment.com/mongolia-operations-report.pdf".to_string(),
            title: "Barloworld Mongolia Operations & Parts Warehouse Report".to_string(),
            snippet: "Download full annual report for Ulaanbaatar training center capacity and parts inventory breakdown.".to_string(),
            page_age: None,
            native_rank: 1,
            rrf_score: 0.39,
            branch_count: 1,
            matched_branches: vec![1],
        },
    ];
    let g2_broad_r4 = reflex_search::judge::rank_and_route_with_s1_adapted(
        Some(&eng),
        "Identify Volvo CE dealer in Mongolia; Barloworld Mongolia parts warehouse capacity; Komatsu -40C Arctic specification table",
        reflex_search::schemas::PerceivedDifficulty::Medium,
        &multifacet_hits,
        &[],
        2,
        false,
        4,
        Some(&stop_adapter),
    )
    .expect("gate 2 broad round 4");
    assert_eq!(
        g2_broad_r4.next_step,
        reflex_search::schemas::NextStepHint::Read,
        "Multi-facet Round-4 research with partial coverage ({}) must NOT be hard-stopped into Answer",
        g2_broad_r4.evidence_coverage_score
    );

    // Branch B: Focused single-factoid lookup at Round 4 with strong direct snippet coverage MUST transition to Answer!
    let focused_hits = vec![
        reflex_search::judge::CandidateWebHit {
            query: "FDA approval date Revlimid NDA 021880".to_string(),
            url: "https://www.accessdata.fda.gov/scripts/cder/daf/index.cfm?event=overview.process&ApplNo=021880".to_string(),
            title: "Drugs@FDA: FDA-Approved Drugs — REVLIMID (lenalidomide) NDA 021880".to_string(),
            snippet: "Application Number: NDA 021880. Company: Celgene / Bristol Myers Squibb. Original FDA Approval Date: December 27, 2005.".to_string(),
            page_age: None,
            native_rank: 1,
            rrf_score: 0.44,
            branch_count: 2,
            matched_branches: vec![0, 1],
        },
    ];
    // Construct `w` aligned positively with the summary `z` so `dir_stop > 0`
    let g2_probe = reflex_search::judge::rank_and_route_with_s1_adapted(
        Some(&eng),
        "Exact original FDA approval date for Revlimid (lenalidomide) NDA 021880",
        reflex_search::schemas::PerceivedDifficulty::Medium,
        &focused_hits,
        &[],
        1,
        false,
        4,
        Some(&stop_adapter),
    )
    .expect("gate 2 focused round 4");
    assert_eq!(
        g2_probe.next_step,
        reflex_search::schemas::NextStepHint::Answer,
        "Focused single-factoid lookup at Round 4 with direct FDA approval snippet (cov={}) should transition to Answer",
        g2_probe.evidence_coverage_score
    );
}

#[test]
fn coerces_stringified_numbers_arrays_and_bare_subqueries_in_search_and_extract_plan() {
    // 1. Qwen stringified numbers + double-JSON-stringified seen_query_hashes
    let p1 = search_plan(
        None,
        json!({
            "intent": "Verify Nasdaq Rule 5605(a)(2) independent director definition",
            "round": "2",
            "turn": "2",
            "turns_remaining": "11",
            "seen_query_hashes": "[\"a1b2c3d4\"]",
            "sub_queries": [
                { "query": "Nasdaq Rule 5605(a)(2) independent director", "count": "10" }
            ]
        }),
        PlanContext::default(),
    );
    let SearchPlanOutcome::Ready { state: s1 } = p1 else {
        panic!("expected Ready search_plan for stringified numbers: {p1:?}");
    };
    assert_eq!(s1.round, 2);
    assert_eq!(s1.turn, 2);
    assert_eq!(s1.turns_remaining, Some(11));

    // 2. Beam / GPT-OSS bare string sub_queries + MiniMax missing intent
    let p2 = search_plan(
        None,
        json!({
            "round": "1",
            "sub_queries": [
                "Columbus McKinnon FY2025 10-K pension funded status",
                "Columbus McKinnon pension plan settlement 2025"
            ]
        }),
        PlanContext::default(),
    );
    let SearchPlanOutcome::Ready { state: s2 } = p2 else {
        panic!(
            "expected Ready search_plan for bare string sub_queries & synthesized intent: {p2:?}"
        );
    };
    assert_eq!(s2.branches.len(), 2);
    assert!(s2.intent.contains("Columbus McKinnon"));

    // 3. Extract plan with stringified round/turn/timeout, singular `request` JSON string, and `{item:"markdown"}`
    let mut cache = PublicPageLru::default();
    let e1 = extract_plan(
        None,
        &mut cache,
        json!({
            "round": "2",
            "turn": "3",
            "request": "[{\"url\":\"https://sec.gov/Archives/edgar/data/1005229/filing.htm\",\"document_intent\":\"Pension PBO table\",\"timeout\":\"60\",\"formats\":[{\"item\":\"markdown\"}]}]"
        }),
        PlanContext::default(),
    );
    let ExtractPlanOutcome::Ready { state: es1 } = e1 else {
        panic!("expected Ready extract_plan for stringified fields: {e1:?}");
    };
    assert_eq!(es1.round, 2);
    assert_eq!(es1.turn, 3);
    assert_eq!(es1.slots.len(), 1);
}

#[test]
fn formats_cumulative_progress_carriers_and_set_shape_head() {
    use reflex_search::judge::format_fanout_summary_state;
    use reflex_search::schemas::PerceivedDifficulty;

    let lines = vec!["1. [sec.gov/filing] Form 10-K: Revenue reached $10.2B.".to_string()];
    let state = format_fanout_summary_state(
        "Verify FY2025 revenue",
        PerceivedDifficulty::Medium,
        2,
        "acme 10-k ; acme revenue",
        5,
        &lines,
        3,
        6,
        2,
    );
    assert!(state.contains("Progress: round=3 | prior_queries=6 | prior_extracts=2\n"));

    if let Some(v046_dir) = cached_v046_artifact_dir() {
        let eng = S1Engine::load(&v046_dir).unwrap();
        assert!(eng.has_query("noul_intent_is_set_shaped"));
        let state_txt = "Intent: List all active patents in the FDA Orange Book for NDA 209552\nDifficulty: medium\nProgress: round=1 | prior_queries=0 | prior_extracts=0\nSub-queries (1): List all active patents in the FDA Orange Book for NDA 209552\nTop fused returns (5 total):\n1. [example.org/doc] Reference summary: Returned search highlights for query.";
        let res = eng
            .decide_batch_items(&[json!({
                "model": "reflex-search-0.4.6",
                "state": { "__s1_doc_kind": "fanout_summary", "text": state_txt },
                "questions": {
                    "noul_intent_is_set_shaped": {
                        "type": "boolean",
                        "instructions": "The user task asks for an exhaustive list, set of items, or exact count of a set."
                    }
                }
            })])
            .unwrap();
        let p_set = res[0]["answers"]["noul_intent_is_set_shaped"]["probability"]
            .as_f64()
            .unwrap();
        assert!(p_set > 0.80, "expected high set_shape prob, got {p_set}");
    }
}

#[test]
fn core_ffi_exposes_artifact_adapters_and_skills_without_mcp() {
    unsafe {
        let handle = reflex_search_load(std::ptr::null(), 0);
        assert!(!handle.is_null());

        let mut len = 0u64;
        let p_list = reflex_search_call(
            handle,
            b"list_adapters".as_ptr(),
            13,
            b"{}".as_ptr(),
            2,
            &mut len,
        );
        assert!(!p_list.is_null());
        let list_val: Value =
            serde_json::from_slice(std::slice::from_raw_parts(p_list, len as usize)).unwrap();
        reflex_search_buf_free(p_list, len);
        assert_eq!(list_val.as_array().unwrap().len(), 18); // catalog + 17 public models

        let req_ad = br#"{"uri":"reflex://adapters/model/glm-5.4"}"#;
        let p_ad = reflex_search_call(
            handle,
            b"read_adapter".as_ptr(),
            12,
            req_ad.as_ptr(),
            req_ad.len() as u64,
            &mut len,
        );
        assert!(!p_ad.is_null());
        let ad_val: Value =
            serde_json::from_slice(std::slice::from_raw_parts(p_ad, len as usize)).unwrap();
        reflex_search_buf_free(p_ad, len);
        assert_eq!(ad_val["adapter"]["slug"], json!("glm-5.4"));
        assert!(
            ad_val["adapter"]["adapter_token"]
                .as_str()
                .unwrap()
                .starts_with("rxa1.")
        );

        let req_sk = br#"{"uri":"skill://you-calibrate/SKILL.md"}"#;
        let p_sk = reflex_search_call(
            handle,
            b"read_skill".as_ptr(),
            10,
            req_sk.as_ptr(),
            req_sk.len() as u64,
            &mut len,
        );
        assert!(!p_sk.is_null());
        let sk_val: Value =
            serde_json::from_slice(std::slice::from_raw_parts(p_sk, len as usize)).unwrap();
        reflex_search_buf_free(p_sk, len);
        assert!(
            sk_val["content"]
                .as_str()
                .unwrap()
                .contains("you-calibrate")
        );

        reflex_search_free(handle);
    }
}

#[test]
fn general_search_one_turn_direct_answers_bypass_min_answer_round() {
    let Some(v046_dir) = cached_v046_artifact_dir() else {
        return;
    };
    let engine = S1Engine::load(&v046_dir).expect("load v0.4.6");

    // 1. Simple 1-turn factoid ("Postgres default port") across both "easy" & omitted difficulty, and across identity & min_answer_round models
    for diff_opt in [Some("easy"), None] {
        for model_slug in ["glm-5.4", "minimax-m3", "muse-ember-1.0", "gpt-oss-120b"] {
            let ctx = PlanContext {
                caller_model: Some(model_slug.to_string()),
                host_round: Some(1),
                ..Default::default()
            };
            let mut req = json!({
                "intent": "What is the default TCP port for PostgreSQL?",
                "round": 1,
                "sub_queries": [
                    { "query": "PostgreSQL default TCP port" },
                    { "query": "postgres default port 5432 documentation" },
                    { "query": "postgresql.conf port default" },
                    { "query": "psql default port number" }
                ]
            });
            if let Some(d) = diff_opt {
                req["perceived_difficulty"] = json!(d);
            }
            let plan = search_plan(Some(&engine), req, ctx);
            let SearchPlanOutcome::Ready { state } = plan else {
                panic!("expected Ready for {model_slug}");
            };
            // Round-1 ceiling=4 fan-out floor is preserved even when caller passes perceived_difficulty="easy"
            assert_eq!(state.branches.len(), 4);

            let responses: Vec<UpstreamSearchBranchResponse> = state
                .branches
                .iter()
                .map(|b| UpstreamSearchBranchResponse {
                    branch_idx: b.branch_idx,
                    executed_query: Some(b.normalized_query.clone()),
                    used_relaxed_retry: false,
                    calls_made: 1,
                    billed: None,
                    recoverable_error: None,
                    fatal_error: None,
                    data: json!({
                        "results": {
                            "knowledge": [{
                                "type": "reference",
                                "title": "PostgreSQL Default Port",
                                "description": "PostgreSQL listens on TCP port 5432 by default, registered with IANA for PostgreSQL database connections.",
                                "attribution": [{ "name": "PostgreSQL Documentation" }]
                            }],
                            "web": [{
                                "url": "https://www.postgresql.org/docs/current/runtime-config-connection.html",
                                "title": "PostgreSQL 17 Documentation: 19.3. Connections and Authentication",
                                "contents": {
                                    "highlights": [
                                        "port (integer): The TCP port the server listens on; 5432 by default."
                                    ]
                                }
                            }]
                        }
                    }),
                })
                .collect();

            let out = search_reduce(Some(&engine), *state, &responses);
            assert!(!out.is_error);
            let sc = out.structured_content.expect("structured_content");
            assert_eq!(
                sc["next_step"],
                json!("answer"),
                "{model_slug} (diff={diff_opt:?}) must return Answer on Round 1 when direct knowledge/highlight answers a simple lookup (got sc={sc})",
            );
            assert!(sc["recommended_extract_urls"].as_array().unwrap().len() <= 1);
        }
    }

    // 2. Knowledge-only weather lookup (0 web URLs) returns Answer cleanly
    let w_plan = search_plan(
        Some(&engine),
        json!({
            "intent": "Current weather in Tokyo",
            "round": 1,
            "sub_queries": [{ "query": "weather in Tokyo today" }]
        }),
        PlanContext {
            caller_model: Some("minimax-m3".to_string()),
            host_round: Some(1),
            ..Default::default()
        },
    );
    let SearchPlanOutcome::Ready { state } = w_plan else {
        panic!("expected Ready");
    };
    let w_out = search_reduce(
        Some(&engine),
        *state,
        &[UpstreamSearchBranchResponse {
            branch_idx: 0,
            executed_query: Some("weather in Tokyo today".to_string()),
            used_relaxed_retry: false,
            calls_made: 1,
            billed: None,
            recoverable_error: None,
            fatal_error: None,
            data: json!({
                "results": {
                    "knowledge": [{
                        "type": "weather",
                        "title": "Tokyo Weather",
                        "description": "18°C, partly cloudy, wind 11 km/h NE, humidity 54%.",
                        "attribution": [{ "name": "Weather Service" }],
                        "as_of": "2026-12-08T12:00:00Z"
                    }],
                    "web": []
                }
            }),
        }],
    );
    assert_eq!(
        w_out.structured_content.unwrap()["next_step"],
        json!("answer")
    );
}

#[test]
fn multilingual_cjk_cyrillic_arabic_and_two_char_tokens_work_across_preflight_and_hints() {
    let Some(v046_dir) = cached_v046_artifact_dir() else {
        return;
    };
    let engine = S1Engine::load(&v046_dir).expect("load v0.4.6");

    // 1. Non-English + 2-char tech queries pass Gate-1 preflight with 0 false pruning
    let cases = [
        (
            "東京都の最新の人口統計は？",
            vec!["東京都 人口 2026 統計", "東京 世帯数 推計人口"],
        ),
        (
            "中国新能源汽车出口量2026年统计",
            vec!["中国 新能源汽车 出口量 2026", "乘联会 新能源 出口 数据"],
        ),
        (
            "Wie hoch ist der aktuelle Leitzins der Europäischen Zentralbank?",
            vec![
                "Europäische Zentralbank Leitzins aktuell",
                "EZB Einlagesatz 2026",
            ],
        ),
        (
            "ما هو عدد سكان القاهرة الكبرى حاليا؟",
            vec![
                "عدد سكان القاهرة الكبرى 2026",
                "الجهاز المركزي للتعبئة سكان القاهرة",
            ],
        ),
        (
            "Ключевая ставка Банка России сегодня",
            vec![
                "Ключевая ставка Банка России 2026",
                "ЦБ РФ ключевая ставка решение",
            ],
        ),
        (
            "AWS S3 Go SDK v2 presigned URL timeout",
            vec![
                "s3 go v2 presign timeout",
                "aws-sdk-go-v2 s3 presign client",
            ],
        ),
    ];
    for (intent, subs) in cases {
        let sub_inputs: Vec<reflex_search::schemas::FanoutSubQueryInput> = subs
            .iter()
            .map(|q| reflex_search::schemas::FanoutSubQueryInput {
                query: (*q).to_string(),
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
            })
            .collect();
        let out = reflex_search::judge::preflight_sub_queries_with_s1(
            Some(&engine),
            intent,
            &sub_inputs,
            4,
        )
        .expect("preflight");
        assert_eq!(
            out.pruned_count, 0,
            "expected 0 false pruning for multilingual/2-char intent `{intent}`, pruned={}",
            out.pruned_count
        );
        assert_eq!(out.accepted_sub_queries.len(), subs.len());
    }

    // 2. Non-ASCII extract recovery hints preserve CJK / Cyrillic / Arabic / accented search terms
    for (url, doc_intent, expected_term) in [
        (
            "https://www.metro.tokyo.lg.jp/",
            "東京都の最新の人口統計",
            "東京都",
        ),
        (
            "https://cbr.ru/",
            "Ключевая ставка Банка России",
            "ключевая",
        ),
        (
            "https://www.capmas.gov.eg/",
            "عدد سكان القاهرة الكبرى",
            "القاهرة",
        ),
        (
            "https://www.bundesbank.de/",
            "Europäische Zentralbank Zinssätze",
            "europäische",
        ),
    ] {
        let hint = reflex_search::judge::build_extract_recovery_hint_with_floor(
            url,
            doc_intent,
            true,
            false,
            0.20,
            "Welcome",
            "Navigation Home Menu",
            0.65,
            false,
        )
        .expect("expected bare-root recovery hint");
        assert!(
            hint.suggested_query.contains(expected_term),
            "expected `{expected_term}` inside suggested_query `{}`",
            hint.suggested_query
        );
        assert!(
            hint.suggested_query.split_whitespace().count() >= 2,
            "suggested_query degenerated to bare site: `{}`",
            hint.suggested_query
        );
    }
}

#[test]
fn two_comma_local_queries_zero_results_and_stale_cross_version_tokens_behave_safely() {
    // 1. 2-comma short local/travel queries are NOT misclassified as broad multi-facet research
    assert!(!reflex_search::judge::intent_is_multifacet_research(
        "coffee shops in Austin, Texas, open past 9pm"
    ));
    assert!(!reflex_search::judge::intent_is_multifacet_research(
        "flights from Seattle, WA, to Boston, MA"
    ));
    // And single-question SEC lookup does NOT trigger English keyword regex stop-blocking
    assert!(!reflex_search::judge::intent_is_multifacet_research(
        "What was Apple's FY2025 R&D expense in its 10-K?"
    ));
    // Multi-clause / semicolon / multi-question queries ARE still detected structurally
    assert!(reflex_search::judge::intent_is_multifacet_research(
        "What is Tokyo's population; how does its metro GDP compare?"
    ));
    assert!(reflex_search::judge::intent_is_multifacet_research(
        "What is Deno's latest version？How does its permissions flag work？"
    ));

    // 2. Zero-result search returns Revise on first attempt and Stop after relaxed retry
    let Some(v046_dir) = cached_v046_artifact_dir() else {
        return;
    };
    let engine = S1Engine::load(&v046_dir).expect("load v0.4.6");
    let plan = search_plan(
        Some(&engine),
        json!({
            "intent": "obscure nonexistent token zqx991823",
            "round": 1,
            "sub_queries": [{ "query": "\"zqx991823 nonexistent phrase\"" }]
        }),
        PlanContext::default(),
    );
    let SearchPlanOutcome::Ready { state } = plan else {
        panic!("expected Ready");
    };
    let out_rev = search_reduce(
        Some(&engine),
        (*state).clone(),
        &[UpstreamSearchBranchResponse {
            branch_idx: 0,
            executed_query: Some("\"zqx991823 nonexistent phrase\"".to_string()),
            used_relaxed_retry: false,
            calls_made: 1,
            billed: None,
            recoverable_error: None,
            fatal_error: None,
            data: json!({ "results": { "web": [], "knowledge": [] } }),
        }],
    );
    assert_eq!(
        out_rev.structured_content.unwrap()["next_step"],
        json!("revise")
    );

    let out_stop = search_reduce(
        Some(&engine),
        *state,
        &[UpstreamSearchBranchResponse {
            branch_idx: 0,
            executed_query: Some("zqx991823 nonexistent phrase".to_string()),
            used_relaxed_retry: true,
            calls_made: 2,
            billed: None,
            recoverable_error: None,
            fatal_error: None,
            data: json!({ "results": { "web": [], "knowledge": [] } }),
        }],
    );
    assert_eq!(
        out_stop.structured_content.unwrap()["next_step"],
        json!("stop")
    );

    // 3. Cross-version rxa1.* token (v0.4.1/v0.4.5 fingerprint) is rejected as stale=true on v0.4.6
    let stale_v045_wire = reflex_search::adapter::ReflexAdapterWirePayload {
        v: 1,
        encoder_fingerprint: "reflex-search-0.4.0:legacy".to_string(),
        kid: "k1".to_string(),
        preset_slug: Some("legacy-v045".to_string()),
        nn_floor: None,
        centroids_f16: None,
        centroids_i8: None,
        worth_reading: None,
        extract_relevance: None,
        next_step_stop: None,
        set_shape: None,
        policy: None,
    };
    let secret = reflex_search::adapter::resolve_adapter_hmac_secret();
    let stale_tok =
        reflex_search::adapter::sign_reflex_adapter_token(&stale_v045_wire, &secret).unwrap();
    let resolved = reflex_search::adapter::resolve_inbound_reflex_adapter_with_artifact(
        Some(engine.artifact_calibration()),
        None,
        Some(&stale_tok),
        None,
        None,
        &secret,
        "k1",
    );
    assert!(
        resolved.stale,
        "v0.4.5 token must be flagged stale on v0.4.6"
    );
    assert!(!resolved.explicit);
    assert!(
        resolved
            .warning
            .unwrap()
            .contains("Stale adapter fingerprint")
    );

    // 4. Explicit "identity" preset & unknown models ("claude-sonnet-4-6") resolve cleanly to unshifted v0.4.6 identity
    let explicit_id = reflex_search::adapter::resolve_inbound_reflex_adapter_with_artifact(
        Some(engine.artifact_calibration()),
        None,
        None,
        Some("identity"),
        None,
        &secret,
        "k1",
    );
    assert!(explicit_id.explicit);
    assert!(!explicit_id.stale);
    assert!(explicit_id.warning.is_none());
    assert!(explicit_id.adapter.unwrap().is_identity());

    let unknown_model = reflex_search::adapter::resolve_inbound_reflex_adapter_with_artifact(
        Some(engine.artifact_calibration()),
        Some("claude-sonnet-4-6"),
        None,
        None,
        None,
        &secret,
        "k1",
    );
    assert!(!unknown_model.stale);
    assert!(unknown_model.warning.is_none());
    assert!(unknown_model.adapter.unwrap().is_identity());

    let (prior_id, fallback_id_tok) =
        reflex_search::adapter::resolve_base_adapter_prior_with_artifact(
            Some(engine.artifact_calibration()),
            Some("identity"),
            &secret,
            "k1",
        );
    assert!(prior_id.unwrap().is_identity());
    assert!(fallback_id_tok.unwrap().starts_with("rxa1."));

    let prefixed = reflex_search::adapter::resolve_inbound_reflex_adapter_with_artifact(
        Some(engine.artifact_calibration()),
        Some("youdotcom/qwen3.8-flash"),
        None,
        None,
        None,
        &secret,
        "k1",
    );
    assert_eq!(
        prefixed.adapter.as_ref().map(|a| a.preset_slug.as_str()),
        Some("qwen3.8-flash")
    );
}

#[test]
fn v046_artifact_sha256_verification_fails_closed_on_single_byte_corruption() {
    let Some(v046_dir) = cached_v046_artifact_dir() else {
        return;
    };
    reflex_search::weights::verify_artifact_dir(&v046_dir)
        .expect("intact v0.4.6 artifact must pass SHA-256 verification");

    let tmp = std::env::temp_dir().join(format!("reflex_sha_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    for name in [
        "model.safetensors",
        "tokenizer.json",
        "config.json",
        "calibration.json",
        "heads.json",
    ] {
        #[cfg(unix)]
        std::os::unix::fs::symlink(v046_dir.join(name), tmp.join(name)).unwrap();
    }
    // Copy heads.safetensors and flip 1 byte
    let mut bad_heads = std::fs::read(v046_dir.join("heads.safetensors")).unwrap();
    bad_heads[128] ^= 0xFF;
    std::fs::write(tmp.join("heads.safetensors"), &bad_heads).unwrap();

    let err = reflex_search::weights::verify_artifact_dir(&tmp)
        .expect_err("corrupted v0.4.6 heads.safetensors must fail SHA-256 verification");
    let _ = std::fs::remove_dir_all(&tmp);
    assert!(
        format!("{err:#}").contains("SHA256 mismatch"),
        "unexpected error: {err:#}"
    );
}

#[cfg(feature = "runtime")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn black_box_runtime_and_ffi_execute_public_oauth_and_internal_gateway_modes() {
    use reflex_search::ffi::{
        reflex_search_buf_free, reflex_search_call, reflex_search_free, reflex_search_load,
    };
    use reflex_search::runtime::{
        ExecuteAuth, ExecuteContext, ExecuteEndpoints, ExecuteRequest, ReflexRuntime,
        RuntimeConfig, SearchRequest,
    };
    use std::collections::BTreeMap;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base_url = format!("http://{addr}");

    tokio::spawn(async move {
        while let Ok((mut sock, _)) = listener.accept().await {
            tokio::spawn(async move {
                let mut buf = Vec::with_capacity(8192);
                let mut tmp = [0u8; 4096];
                let mut header_end = None;
                let mut content_len = 0usize;
                loop {
                    let n = match sock.read(&mut tmp).await {
                        Ok(0) | Err(_) => return,
                        Ok(n) => n,
                    };
                    buf.extend_from_slice(&tmp[..n]);
                    if header_end.is_none()
                        && let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n")
                    {
                        let end = pos + 4;
                        header_end = Some(end);
                        let hdr_str = String::from_utf8_lossy(&buf[..end]);
                        for line in hdr_str.lines() {
                            if let Some((k, v)) = line.split_once(':')
                                && k.trim().eq_ignore_ascii_case("content-length")
                            {
                                content_len = v.trim().parse::<usize>().unwrap_or(0);
                            }
                        }
                    }
                    if let Some(end) = header_end
                        && buf.len() >= end + content_len
                    {
                        break;
                    }
                }
                let end = header_end.unwrap();
                let hdr_text = String::from_utf8_lossy(&buf[..end]).to_string();
                let first_line = hdr_text.lines().next().unwrap_or("");
                let path = first_line.split_whitespace().nth(1).unwrap_or("");
                let body_val: Value =
                    serde_json::from_slice(&buf[end..end + content_len]).unwrap_or(json!({}));

                let hdr_lower = hdr_text.to_ascii_lowercase();
                if hdr_lower.contains("authorization: bearer paywall-token") {
                    let body = r#"{"message":"Free tier credits exhausted.","upgrade_url":"https://you.com/billing"}"#;
                    let resp = format!(
                        "HTTP/1.1 402 Payment Required\r\nContent-Type: application/json\r\nWWW-Authenticate: x402 realm=\"you-mcp\", amount=\"0.01\"\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                    return;
                }

                if path == "/v1/search" {
                    // Internal VPC route: require passthrough headers when X-API-Key is absent
                    if !hdr_lower.contains("x-api-key:")
                        && (!hdr_lower.contains("x-tenant-id: tenant-42")
                            || !hdr_lower.contains("x-internal-caller: grounded_inference"))
                    {
                        let body = r#"{"detail":"missing internal mesh headers"}"#;
                        let resp = format!(
                            "HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            body.len(),
                            body
                        );
                        let _ = sock.write_all(resp.as_bytes()).await;
                        return;
                    }
                    let q = body_val["query"].as_str().unwrap_or("");
                    let payload = if q.contains('"') {
                        // Return 0 results on quoted query to exercise atomic retry cap
                        json!({ "results": { "web": [], "news": [], "knowledge": [] } })
                    } else {
                        json!({
                            "results": {
                                "web": [{
                                    "url": "https://www.snb.ch/en/publications/annual-report-2022",
                                    "title": "SNB Annual Report 2022",
                                    "snippets": ["Switzerland annual average CPI inflation was 2.8% in 2022."]
                                }],
                                "news": [],
                                "knowledge": [{
                                    "type": "macro",
                                    "title": "Swiss CPI 2022",
                                    "description": "Annual CPI rose 2.8% in 2022.",
                                    "attribution": ["Swiss Federal Statistical Office"]
                                }]
                            }
                        })
                    };
                    let s = serde_json::to_string(&payload).unwrap();
                    let usage = r#"{"sku":"search","count":1,"estimated_cost_usd":0.005}"#;
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nX-YDC-Usage: {usage}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        s.len(),
                        s
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                } else if path == "/v1/extract" {
                    let src = body_val["extraction_source"].as_str().unwrap_or("blend");
                    let (payload, usage) = if src == "cache" {
                        // Simulate 200-OK empty cache miss so runtime falls back to blend
                        (
                            json!({
                                "url": body_val["url"],
                                "title": "",
                                "contents": { "full_page": { "markdown": "" } }
                            }),
                            r#"{"sku":"extract_cache","count":0,"estimated_cost_usd":0.0}"#,
                        )
                    } else {
                        (
                            json!({
                                "url": body_val["url"],
                                "title": "SNB 2022 Statistical Table",
                                "contents": {
                                    "full_page": {
                                        "markdown": "# SNB 2022 Statistical Table\nSwitzerland annual average CPI inflation in 2022 was 2.8%."
                                    }
                                }
                            }),
                            r#"{"sku":"extract","count":1,"estimated_cost_usd":0.01}"#,
                        )
                    };
                    let s = serde_json::to_string(&payload).unwrap();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nX-YDC-Usage: {usage}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        s.len(),
                        s
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                }
            });
        }
    });

    // 1. OSS / Public mode: default_api_key configured once, minimal SearchRequest::new(args)
    let cfg = RuntimeConfig {
        model_dir: None,
        disable_s1: true,
        search_url: format!("{base_url}/v1/search"),
        extract_url: format!("{base_url}/v1/extract"),
        default_api_key: Some("ydc-oss-key".to_string()),
        client_info: "reflex-test/0.5.0".to_string(),
        timeout_ms: 10_000,
        default_adapter_token: None,
        default_adapter_preset: None,
        default_zdr_bypass: false,
        s1_max_concurrency: 2,
        s1_acquire_timeout_ms: 2_000,
    };
    let rt = ReflexRuntime::new(cfg).unwrap();
    let oss_res = rt
        .search(SearchRequest::new(json!({
            "intent": "What was Switzerland annual CPI inflation in 2022?",
            "sub_queries": [{ "query": "\"Switzerland CPI 2022\" exact" }]
        })))
        .await;
    assert!(!oss_res.is_error);
    assert_eq!(oss_res.telemetry.searches_used, 2); // primary quoted 0-hit + relaxed retry!
    assert_eq!(oss_res.telemetry.answered_searches, 2);
    assert_eq!(oss_res.telemetry.citations.len(), 2); // 1 web + 1 knowledge

    // 2. MCP OAuth mode + HTTP 402 Payment Challenge propagation (`WWW-Authenticate` + `upgrade_url`)
    let paywall_res = rt
        .search(SearchRequest {
            args: json!({
                "intent": "Check SNB rate",
                "sub_queries": [{ "query": "SNB rate" }]
            }),
            auth: Some(ExecuteAuth::Detailed {
                api_key: None,
                bearer: Some("paywall-token".to_string()),
                headers: BTreeMap::new(),
            }),
            endpoints: None,
            context: None,
        })
        .await;
    assert!(paywall_res.is_error);
    let up_err = paywall_res
        .upstream_error
        .expect("HTTP 402 must populate upstream_error");
    assert_eq!(up_err.status_code, Some(402));
    assert_eq!(
        up_err.upgrade_url.as_deref(),
        Some("https://you.com/billing")
    );
    assert!(
        up_err
            .www_authenticate
            .as_deref()
            .unwrap_or("")
            .contains("x402")
    );

    // 3. Internal VPC Gateway mode (`execute` router + keyless passthrough headers + atomic `max_branches` cap + single-counted extract cache-miss fallback + header-free `exchanges`)
    let mut internal_headers = BTreeMap::new();
    internal_headers.insert("X-Tenant-Id".to_string(), "tenant-42".to_string());
    internal_headers.insert(
        "X-INTERNAL-CALLER".to_string(),
        "grounded_inference".to_string(),
    );

    let keyless_rt = ReflexRuntime::new(RuntimeConfig {
        model_dir: None,
        disable_s1: true,
        search_url: "https://invalid.example/unused".to_string(),
        extract_url: "https://invalid.example/unused".to_string(),
        default_api_key: None,
        client_info: "ydc-grounded/0.5.0".to_string(),
        timeout_ms: 10_000,
        default_adapter_token: None,
        default_adapter_preset: None,
        default_zdr_bypass: false,
        s1_max_concurrency: 2,
        s1_acquire_timeout_ms: 2_000,
    })
    .unwrap();

    // Two quoted branches with `max_branches: 2` -> 0 retries allowed so searches_used stays == 2 (never overshoots to 4!)
    let gw_search = keyless_rt
        .execute(ExecuteRequest {
            tool: "you-search".to_string(),
            args: json!({
                "intent": "Compare SNB and FSO 2022 CPI",
                "sub_queries": [
                    { "query": "\"SNB 2022\" exact" },
                    { "query": "FSO Switzerland CPI 2022" }
                ]
            }),
            auth: Some(ExecuteAuth::Detailed {
                api_key: None,
                bearer: None,
                headers: internal_headers.clone(),
            }),
            endpoints: Some(ExecuteEndpoints {
                search_url: Some(format!("{base_url}/v1/search")),
                extract_url: Some(format!("{base_url}/v1/extract")),
                timeout_ms: Some(8_000),
                allow_unauthenticated: false,
            }),
            context: Some(ExecuteContext {
                caller_model: None,
                max_branches: Some(2),
                host_round: Some(2),
                bypass_page_cache: true,
                debug_exchanges: true,
                ..ExecuteContext::default()
            }),
        })
        .await;
    assert!(!gw_search.is_error);
    assert_eq!(gw_search.telemetry.searches_used, 2);
    assert_eq!(
        gw_search.structured_content.as_ref().unwrap()["round"],
        json!(2)
    );
    let ex_list = gw_search.telemetry.exchanges.as_ref().unwrap();
    assert_eq!(ex_list.len(), 2);
    let raw_ex_json = serde_json::to_string(ex_list).unwrap();
    assert!(!raw_ex_json.contains("tenant-42"));

    // Extract with `seen_extract_urls` triggers cache probe (200 empty) -> blend fallback (200 full),
    // yet `extract_urls_used` is single-counted as 1!
    let gw_extract = keyless_rt
        .execute(ExecuteRequest {
            tool: "you-extract".to_string(),
            args: json!({
                "round": 2,
                "seen_extract_urls": ["snb.ch/en/publications/annual-report-2022"],
                "requests": [{
                    "url": "https://www.snb.ch/en/publications/annual-report-2022",
                    "document_intent": "Switzerland annual average CPI inflation 2022"
                }]
            }),
            auth: Some(ExecuteAuth::Detailed {
                api_key: None,
                bearer: None,
                headers: internal_headers,
            }),
            endpoints: Some(ExecuteEndpoints {
                search_url: Some(format!("{base_url}/v1/search")),
                extract_url: Some(format!("{base_url}/v1/extract")),
                timeout_ms: Some(8_000),
                allow_unauthenticated: false,
            }),
            context: Some(ExecuteContext {
                caller_model: Some("youdotcom/qwen3.8-flash".to_string()),
                bypass_page_cache: true,
                debug_exchanges: true,
                ..ExecuteContext::default()
            }),
        })
        .await;
    assert!(!gw_extract.is_error);
    assert_eq!(
        gw_extract.structured_content.as_ref().unwrap()["adapter_applied"],
        json!("qwen3.8-flash")
    );
    assert_eq!(gw_extract.telemetry.extract_calls, 1);
    assert_eq!(gw_extract.telemetry.extract_urls_used, 1);
    assert_eq!(gw_extract.telemetry.exchanges.as_ref().unwrap().len(), 2);
    assert_eq!(gw_extract.telemetry.citations.len(), 1);
    assert_eq!(gw_extract.telemetry.citations[0].kind, "extract");

    // 4. C-ABI `reflex_search_call` `"configure"` + shorthand `"search"` round-trip
    unsafe {
        let h = reflex_search_load(std::ptr::null(), 0);
        assert!(!h.is_null());

        let cfg_req = serde_json::to_vec(&json!({
            "search_url": format!("{base_url}/v1/search"),
            "extract_url": format!("{base_url}/v1/extract"),
            "default_api_key": "ydc-ffi-key"
        }))
        .unwrap();
        let mut out_len = 0u64;
        let ptr = reflex_search_call(
            h,
            b"configure".as_ptr(),
            b"configure".len() as u64,
            cfg_req.as_ptr(),
            cfg_req.len() as u64,
            &mut out_len,
        );
        assert!(!ptr.is_null());
        reflex_search_buf_free(ptr, out_len);

        // Shorthand `"search"` passing raw tool args directly without wrapping in `"args"`!
        let s_req = serde_json::to_vec(&json!({
            "intent": "Swiss 2022 CPI",
            "sub_queries": [{ "query": "SNB 2022 CPI" }]
        }))
        .unwrap();
        let mut s_len = 0u64;
        let s_ptr = reflex_search_call(
            h,
            b"search".as_ptr(),
            b"search".len() as u64,
            s_req.as_ptr(),
            s_req.len() as u64,
            &mut s_len,
        );
        assert!(!s_ptr.is_null());
        let s_val: Value =
            serde_json::from_slice(std::slice::from_raw_parts(s_ptr, s_len as usize)).unwrap();
        reflex_search_buf_free(s_ptr, s_len);
        assert_eq!(s_val["is_error"], json!(false));
        assert_eq!(s_val["telemetry"]["searches_used"], json!(1));

        reflex_search_free(h);
    }
}

/// Part 1 admission regression: with a ~2 s mock upstream and 16 concurrent `execute` calls on one
/// handle at default settings (`s1_max_concurrency = 4`, `s1_acquire_timeout_ms = 2000`), S1 must NOT
/// degrade just because other calls are waiting on the network. The permit is held only around the
/// plan/reduce compute stages, with a bounded wait, so transient contention queues instead of falling
/// back to RRF. The "before" simulation reproduces the old policy (a `try_acquire` permit held across
/// the whole call including the 2 s network wait) and shows most calls degraded.
#[cfg(feature = "runtime")]
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn s1_admission_holds_only_compute_so_network_wait_does_not_degrade() {
    use reflex_search::runtime::{
        DEFAULT_S1_MAX_CONCURRENCY, ExecuteRequest, ReflexRuntime, RuntimeConfig,
    };
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    let Some(art_dir) = cached_v046_artifact_dir() else {
        eprintln!("[skip] no cached v0.4.7 weights; admission test requires a loaded S1Engine");
        return;
    };

    // Mock upstream: every /v1/search request waits ~2 s (network-dominated), then returns 3 web hits.
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_srv = hits.clone();
    tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            let hits = hits_srv.clone();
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
                        return;
                    }
                    buf.extend_from_slice(&tmp[..n]);
                    if header_end.is_none()
                        && let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n")
                    {
                        let end = pos + 4;
                        header_end = Some(end);
                        let hdr = String::from_utf8_lossy(&buf[..end]);
                        for line in hdr.lines() {
                            if let Some((k, v)) = line.split_once(':')
                                && k.trim().eq_ignore_ascii_case("content-length")
                            {
                                content_len = v.trim().parse().unwrap_or(0);
                            }
                        }
                    }
                    if let Some(end) = header_end
                        && buf.len() >= end + content_len
                    {
                        break;
                    }
                }
                // Simulated upstream network latency.
                tokio::time::sleep(std::time::Duration::from_millis(2000)).await;
                hits.fetch_add(1, Ordering::Relaxed);
                let payload = json!({
                    "results": {
                        "web": [
                            {"url":"https://www.snb.ch/en/a","title":"SNB A","snippets":["Switzerland CPI 2022 was 2.8%."]},
                            {"url":"https://www.snb.ch/en/b","title":"SNB B","snippets":["Annual inflation 2.8 percent in 2022."]},
                            {"url":"https://www.bfs.admin.ch/c","title":"FSO C","snippets":["CPI annual average 2.8% in 2022."]}
                        ],
                        "news": [], "knowledge": []
                    }
                });
                let body = serde_json::to_string(&payload).unwrap();
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            });
        }
    });

    let cfg = RuntimeConfig {
        model_dir: Some(art_dir.clone()),
        disable_s1: false,
        search_url: format!("http://{addr}/v1/search"),
        extract_url: format!("http://{addr}/v1/extract"),
        default_api_key: Some("ydc-test".to_string()),
        client_info: "admission-test".to_string(),
        timeout_ms: 15_000,
        default_adapter_token: None,
        default_adapter_preset: None,
        default_zdr_bypass: false,
        s1_max_concurrency: DEFAULT_S1_MAX_CONCURRENCY,
        // Generous bounded wait so the harness's other S1-heavy test binaries (run in parallel by
        // `cargo test`) cannot saturate the CPU past the wait. Production default is
        // DEFAULT_S1_ACQUIRE_TIMEOUT_MS (10 s); the structural property under test is that permits
        // are held only around compute, so network wait alone never forces degradation.
        s1_acquire_timeout_ms: 30_000,
    };
    let runtime = {
        let cfg = cfg.clone();
        tokio::task::spawn_blocking(move || ReflexRuntime::new(cfg))
            .await
            .unwrap()
            .unwrap()
    };
    assert!(runtime.has_s1_engine());

    let args = json!({
        "intent": "What was Switzerland annual CPI inflation in 2022?",
        "sub_queries": [
            {"query": "Switzerland SNB CPI inflation 2022"},
            {"query": "Swiss annual average inflation 2022 FSO"}
        ]
    });

    // AFTER: 16 concurrent execute calls through the real runtime.
    let mut tasks = Vec::new();
    for _ in 0..16 {
        let rt = runtime.clone();
        let a = args.clone();
        tasks.push(tokio::spawn(async move {
            rt.execute(ExecuteRequest::new("you-search", a)).await
        }));
    }
    let mut degraded_after = 0usize;
    let mut ok_after = 0usize;
    let mut saw_s1_stages = false;
    for t in tasks {
        let resp = t.await.unwrap();
        if resp.telemetry.s1_degraded_concurrency {
            degraded_after += 1;
        }
        if !resp.is_error {
            ok_after += 1;
            if let Some(fp) = resp
                .meta
                .as_ref()
                .and_then(|m| m.get("you/reflex"))
                .and_then(|r| r.get("s1_forward_passes"))
                .and_then(|v| v.as_u64())
                && fp > 0
            {
                saw_s1_stages = true;
            }
            assert!(
                resp.telemetry.s1_reduce.is_some(),
                "S1 reduce stage perf should be recorded when S1 runs"
            );
        }
    }
    eprintln!(
        "[after]  ok={ok_after}/16 degraded={degraded_after}/16 upstream_hits={}",
        hits.load(Ordering::Relaxed)
    );
    assert_eq!(ok_after, 16, "all 16 calls should succeed");
    assert_eq!(
        degraded_after, 0,
        "network wait must not degrade S1 under default bounded-wait admission"
    );
    assert!(
        saw_s1_stages,
        "_meta[you/reflex].s1_forward_passes should be populated when S1 runs"
    );

    // BEFORE (simulation of the old policy): a try_acquire permit held across the WHOLE call
    // (2 s network + ~0.3 s compute). With 4 permits and 16 concurrent calls, most find no free
    // permit and degrade immediately.
    let sem = Arc::new(tokio::sync::Semaphore::new(4));
    let degraded_before = Arc::new(AtomicUsize::new(0));
    let mut before_tasks = Vec::new();
    for _ in 0..16 {
        let sem = sem.clone();
        let deg = degraded_before.clone();
        before_tasks.push(tokio::spawn(async move {
            let permit = sem.try_acquire_owned();
            if permit.is_err() {
                deg.fetch_add(1, Ordering::Relaxed);
                return;
            }
            let _permit = permit.unwrap();
            tokio::time::sleep(std::time::Duration::from_millis(2300)).await; // network + compute held
        }));
    }
    for t in before_tasks {
        let _ = t.await;
    }
    let degraded_before = degraded_before.load(Ordering::Relaxed);
    eprintln!("[before] degraded={degraded_before}/16 (old whole-call permit policy)");
    assert!(
        degraded_before >= 8,
        "old policy should degrade most of 16 concurrent calls"
    );
    assert!(
        degraded_after < degraded_before,
        "new admission must degrade strictly fewer calls"
    );
}
