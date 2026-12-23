use reflex_search::{
    ffi::{
        reflex_search_buf_free, reflex_search_call, reflex_search_free, reflex_search_load,
        reflex_search_tool_contracts,
    },
    page_cache::PublicPageLru,
    pipeline::{
        ExtractPlanOutcome, PlanContext, SearchPlanOutcome, UpstreamExtractSlotResponse,
        UpstreamSearchResponse, extract_plan, extract_reduce_shared, search_plan, search_reduce,
    },
    s1_engine::S1Engine,
    tool_specs::{ToolProjection, canonical_tool_contracts, project_tool_contracts},
};
use serde_json::{Value, json};
use std::path::PathBuf;

fn cached_model_artifact_dir() -> Option<PathBuf> {
    if std::env::var("REFLEX_SKIP_WEIGHT_TESTS").as_deref() == Ok("1") {
        return None;
    }
    if let Some(dir) = std::env::var_os("S1_ARTIFACT_DIR") {
        // An explicitly configured checkpoint is required, not an optional local cache.
        return Some(PathBuf::from(dir));
    }
    let dir = reflex_search::weights::default_artifact_cache_dir();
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
fn mcp_output_schemas_use_portable_nonnegative_integer_constraints() {
    let tools = project_tool_contracts(ToolProjection::Mcp, true);
    let tools = tools.as_array().unwrap();
    let output = |name| &tools.iter().find(|tool| tool["name"] == name).unwrap()["outputSchema"];
    let knowledge = output("you-search")["properties"]["evidence"]["items"]["oneOf"]
        .as_array()
        .unwrap()
        .iter()
        .find(|branch| branch["properties"]["kind"]["const"] == "knowledge")
        .unwrap();
    let extract = output("you-extract");
    for field in [
        &knowledge["properties"]["data"]["anyOf"][0]["properties"]["total_rows"],
        &extract["properties"]["documents_requested"],
        &extract["properties"]["documents_meeting_intent"],
    ] {
        assert_eq!(field["type"], "integer", "{field}");
        assert_eq!(field["minimum"], 0, "{field}");
        assert!(field.get("format").is_none(), "{field}");
    }
    assert_eq!(
        extract["properties"]["results"]["items"]["properties"]["intent_match_score"]["format"],
        "double"
    );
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
fn sans_io_search_plan_and_reduce_enforce_budgets_and_model_adapters() {
    // Budget exhausted check
    let exhausted = search_plan(
        None,
        json!({
            "intent": "Check SNB rate",
        "query":"SNB policy rate"
        }),
        PlanContext {
            max_search_requests: Some(0),
            ..PlanContext::default()
        },
    );
    assert!(matches!(exhausted, SearchPlanOutcome::BudgetExhausted));

    let planned = search_plan(
        None,
        json!({
            "intent": "Compare multi-region operating margins across 9 segments",
        "query":"\"exact segment\" operating margin 2025"
        }),
        PlanContext {
            adapter_preset: Some("muse-wonder-1.0".into()),
            search_overrides: serde_json::from_value(json!({"knowledge":{"mode":"off"}})).unwrap(),
            ..PlanContext::default()
        },
    );
    let SearchPlanOutcome::Ready { state } = planned else {
        panic!("expected Ready search plan");
    };
    assert!(state.primary_body.get("knowledge").is_none());
    assert!(state.relaxed_fallback_body.is_some());
    let response = UpstreamSearchResponse {
        executed_query: Some(state.normalized_query.clone()),
        used_relaxed_retry: false,
        calls_made: 1,
        data: json!({
            "results": {
                "web": [{
                    "url": "https://sec.gov/Archives/edgar/data/seg-0.htm",
                    "title": "Form 10-K Segment 0",
                    "contents": { "highlights": ["Operating margin reached 34.2%."] }
                }]
            }
        }),
        billed: Some(json!({ "v": 1, "usage": [{ "sku": "web_search", "count": 1 }] })),
        fatal_error: None,
        recoverable_error: None,
    };

    let reduced = search_reduce(*state, &response);
    assert!(!reduced.is_error);
    let sc = reduced.structured_content.unwrap();
    assert_eq!(sc["adapter_applied"], json!("muse-wonder-1.0"));
    assert_eq!(sc["evidence"].as_array().unwrap().len(), 1);
    let meta = reduced.meta.unwrap();
    assert_eq!(meta["you/usage"]["billed"]["usage"][0]["count"], 1);
}

#[test]
fn extraction_rejects_progress_invalid_batch_sizes_and_missing_intents() {
    let item = json!({"url":"https://example.org/report", "document_intent":"effective date"});
    for args in [
        json!({"requests":[]}),
        json!({"requests":vec![item.clone();7]}),
        json!({"requests":[item],"round":1}),
        json!({"requests":[item],"seen_extract_urls":[]}),
        json!({"requests":[{"url":"https://example.org/report"}]}),
        json!({"requests":[{"url":"https://example.org/report","document_intent":"  "}]}),
        json!({"requests":[{"url":"https://example.org/report","document_intent":"effective date","turn":1}]}),
    ] {
        assert!(matches!(
            extract_plan(
                None,
                &mut PublicPageLru::default(),
                args,
                PlanContext::default()
            ),
            ExtractPlanOutcome::Error { .. }
        ));
    }
}

#[test]
fn extract_schema_advertises_an_optional_blend_default() {
    let contract = reflex_search::tool_specs::canonical_extract_contract();
    let fields = &contract.output_schema["properties"]["results"]["items"]["properties"];
    assert!(fields.get("intent_match_score").is_some());
    assert!(fields.get("read_payoff_prob").is_none());
    let schema = contract.input_schema;
    let item = &schema["properties"]["requests"]["items"];
    let source = &item["properties"]["extraction_source"];
    assert_eq!(source["default"], "blend");
    let guidance = source["description"].as_str().unwrap();
    assert!(guidance.contains("Use \"fetch\" when"));
    assert!(guidance.contains("stale"));
    for choice in ["cache", "blend", "fetch"] {
        assert!(source["enum"].as_array().unwrap().contains(&json!(choice)));
    }
    assert!(
        !item["required"]
            .as_array()
            .unwrap()
            .contains(&json!("extraction_source"))
    );
}

#[test]
fn extract_defaults_to_blend_without_overriding_model_choices() {
    let plan = extract_plan(
        None,
        &mut PublicPageLru::default(),
        json!({"requests":[
            {"url":"https://example.com/first","document_intent":"Find the date"},
            {"url":"https://example.com/repeat","document_intent":"Find the date"},
            {"url":"https://example.com/c","document_intent":"Find the date","extraction_source":"cache"},
            {"url":"https://example.com/b","document_intent":"Find the date","extraction_source":"blend"},
            {"url":"https://example.com/f","document_intent":"Find the date","extraction_source":"fetch"}
        ]}),
        PlanContext::default(),
    );
    let ExtractPlanOutcome::Ready { state } = plan else {
        panic!("expected ready plan");
    };
    let expected = ["blend", "blend", "cache", "blend", "fetch"];
    assert_eq!(state.slots.len(), expected.len());
    for (slot, source) in state.slots.iter().zip(expected) {
        assert_eq!(
            slot.primary_body.as_ref().unwrap()["extraction_source"],
            source
        );
        assert_eq!(
            slot.timeout_cache_fallback_body.is_some(),
            source == "blend"
        );
        assert_eq!(slot.can_use_lru, source != "fetch");
    }
}

#[test]
fn sans_io_extract_plan_and_reduce_enforce_ssrf_lru_cache_and_recovery_hints() {
    let cache = std::sync::Mutex::new(PublicPageLru::default());
    let plan1 = extract_plan(
        None,
        &mut cache.lock().unwrap(),
        json!({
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
fn ffi_search_plans_one_request_and_reduces_one_response() {
    fn call(op: &str, request: Value) -> Option<Value> {
        let bytes = serde_json::to_vec(&request).unwrap();
        let mut len = 0;
        unsafe {
            let ptr = reflex_search_call(
                std::ptr::null_mut(),
                op.as_ptr(),
                op.len() as u64,
                bytes.as_ptr(),
                bytes.len() as u64,
                &mut len,
            );
            if ptr.is_null() {
                assert_eq!(len, 0);
                return None;
            }
            let result = serde_json::from_slice(std::slice::from_raw_parts(ptr, len as usize));
            reflex_search_buf_free(ptr, len);
            Some(result.unwrap())
        }
    }
    let args = json!({"intent":"Verify a filing", "query":"\"exact phrase\" filing"});
    let plan = call(
        "search_plan",
        json!({"args":args,"context":{"max_search_requests":1,"adapter_token":"private"}}),
    )
    .unwrap();
    assert_eq!(plan["status"], "ready");
    let state = &plan["state"];
    assert_eq!(state["primary_body"]["query"], args["query"]);
    assert!(state.get("branches").is_none());
    assert!(state.get("relaxed_fallback_body").is_none());
    assert!(!state.to_string().contains("private"));
    let response = json!({"data":{"results":{"web":[]}}});
    let result = call("search_reduce", json!({"state":state, "response":response})).unwrap();
    assert_eq!(result["is_error"], false);
    assert!(result["structured_content"]["zero_result_guidance"].is_string());
    for invalid in [
        json!([]),
        json!({}),
        json!({"data":null}),
        json!({"data":{"results":{}}}),
        json!({"data":{"results":{"other":[]}}}),
        json!({"data":{"results":{"web":[],"news":null}}}),
        json!({"branch_idx":0,"data":{}}),
    ] {
        let output = call("search_reduce", json!({"state":state,"response":invalid}));
        assert!(
            output.is_none_or(|out| out["is_error"] == true),
            "{invalid}"
        );
    }
    assert!(
        call(
            "search_reduce",
            json!({"state":state,"responses":[response]})
        )
        .is_none()
    );
    assert!(
        call(
            "search_plan",
            json!({"args":args,"context":{"max_branches":0}})
        )
        .is_none()
    );
}

#[test]
fn c_abi_ffi_roundtrips_tool_contracts_and_bm25_cleanly() {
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

        assert_eq!(
            tools[0]["function"]["parameters"]["required"],
            json!(["query", "intent"])
        );
        let retired = b"harness";
        let ptr = reflex_search_call(
            handle,
            retired.as_ptr(),
            retired.len() as u64,
            b"{}".as_ptr(),
            2,
            &mut out_len,
        );
        assert!(ptr.is_null());
        assert_eq!(out_len, 0);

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
        "query":"Genève Zürich inflation site:snb.ch lang:fr loc:ch filetype:.pdf"
        }),
        PlanContext::default(),
    );
    let SearchPlanOutcome::Ready { state } = planned else {
        panic!("expected Ready search plan on multibyte UTF-8 queries");
    };
    assert_eq!(state.primary_body["include_domains"], json!(["snb.ch"]));
    assert_eq!(state.primary_body["language"], json!("FR"));
    assert_eq!(state.primary_body["country"], json!("CH"));
}

#[test]
fn model_catalog_identity_and_active_routes() {
    let Some(dir) = cached_model_artifact_dir() else {
        return;
    };
    let eng = S1Engine::load(&dir).unwrap();
    let cal = eng.artifact_calibration();
    assert_eq!(cal["version"], "1.0.0");
    assert_eq!(
        cal["encoder_fingerprint"],
        reflex_search::adapter::CURRENT_ENCODER_FINGERPRINT
    );
    use reflex_search::adapter::*;
    let original: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("calibration.json")).unwrap()).unwrap();
    assert_eq!(cal, &original, "the catalog must load without SDK overlays");
    let active_policy = |wire: &Value| {
        let mut policy = wire["policy"].clone();
        if let Some(fields) = policy.as_object_mut() {
            fields.retain(|key, _| {
                matches!(
                    key.as_str(),
                    "bm25_secondary_peak_ratio" | "bare_root_min_score" | "doc_meets_intent_floor"
                )
            });
        }
        policy
    };
    let checkpoint = cal["model_adapters"].as_object().unwrap();
    assert_eq!(checkpoint.len(), 20);
    let (_, _, catalog) =
        read_reflex_adapter_resource_with_artifact(Some(cal), "reflex://adapters/catalog").unwrap();
    let catalog: Value = serde_json::from_str(&catalog).unwrap();
    let models = catalog["models"].as_array().unwrap();
    assert_eq!(models.len(), 22);
    for entry in models {
        let slug = entry["slug"].as_str().unwrap();
        let route = resolve_adapter(Some(cal), None, None, Some(slug), None);
        assert!(route.explicit && route.warning.is_none(), "{slug}");
        let ad = route.adapter.unwrap();
        assert_eq!(ad.preset_slug, slug);
        assert_eq!(entry["identity"], ad.is_identity(), "{slug}");
        if let Some(wire) = checkpoint.get(slug) {
            let direct = parse_wire_payload_value(wire).unwrap();
            assert_eq!(entry["policy"], active_policy(wire), "{slug}");
            let state = direct
                .extract_relevance
                .as_ref()
                .and_then(|h| h.w.as_deref());
            let score = |a: &VerifiedReflexAdapter| {
                apply_adapter_prob_shift(0.43, state, a.extract_relevance.as_ref(), Some(a))
            };
            assert_eq!(score(&ad), score(&direct), "{slug}");
        } else {
            assert!(ad.is_identity());
        }
    }
    for slug in [
        "deepseek-v4.1-flash-1214",
        "deepseek-v4.1-flash-1017",
        "ergo-1.0",
        "beam-501b-a23b",
        "deepseek-v4.1-flash",
        "glm-5.3",
        "glm-5.4",
        "kimi-k3",
        "kimi-k3.1-pro",
        "minimax-m3",
    ] {
        let route = |token: Option<&str>| {
            resolve_adapter(Some(cal), Some(slug), token, None, None)
                .adapter
                .unwrap()
        };
        let active = route(None);
        assert_eq!(active.preset_slug, slug);
        let head = active.extract_relevance.as_ref().unwrap();
        assert_eq!(head.delta_b, 0.0);
        let w = head.w.as_ref().unwrap();
        assert_eq!(w.len(), 768);
        let p = apply_adapter_prob_shift(0.5, Some(w), Some(head), Some(&active));
        assert!(p > 0.5, "{slug}");
        let uri = format!("reflex://adapters/model/{slug}");
        let (_, _, body) = read_reflex_adapter_resource_with_artifact(Some(cal), &uri).unwrap();
        let resource: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert!(resource.get("adapter_token").is_none() && resource.get("kid").is_none());
        assert_eq!(
            resource["mcp_headers_example"],
            json!({"X-YDC-Adapter-Preset":slug})
        );
        let builtin = route(resource["slug"].as_str());
        assert_eq!(builtin.extract_relevance.unwrap().w.as_ref(), Some(w));
        assert!(route(Some("identity")).is_identity());
        assert_eq!(
            resource["policy"],
            active_policy(&original["model_adapters"][slug])
        );
        assert_eq!(
            builtin.policy.doc_meets_intent_floor,
            active.policy.doc_meets_intent_floor
        );
    }
    for slug in [
        "deepseek-v4-pro",
        "glm-5.3-flash",
        "qwen3.8-flash",
        "qwen3.8-max",
        "qwen4-max",
        "mercury-3",
    ] {
        let adapter = resolve_artifact_model_adapter(Some(cal), slug).unwrap();
        assert_eq!(adapter.preset_slug, slug);
        assert!(adapter.extract_relevance.is_none());
    }
    for slug in [
        "muse-ember-1.1",
        "muse-wonder-1.0",
        "muse-ember-1.0",
        "muse-spark-1.3",
        "gpt-oss-120b",
        "unknown",
        "deepseek-v4.1-flash-unknown",
    ] {
        let route = resolve_adapter(Some(cal), Some(slug), None, None, None);
        assert!(route.adapter.unwrap().is_identity(), "{slug}");
    }
}

#[test]
fn portable_scoring_changes_only_the_requested_read_of_a_cached_page() {
    use base64::{Engine, engine::general_purpose::URL_SAFE_NO_PAD};
    use reflex_search::adapter::{CURRENT_ENCODER_FINGERPRINT, encode_int8_vec};
    let Some(dir) = cached_model_artifact_dir() else {
        return;
    };
    let engine = S1Engine::load(&dir).unwrap();
    let mut cache = PublicPageLru::default();
    let url = "https://example.org/report";
    let args =
        json!({"requests":[{"url":url,"document_intent":"What was total revenue in 2024?"}]});
    let reply = UpstreamExtractSlotResponse {
        slot_idx: 0,
        raw_json: Some(
            json!({"url":url,"contents":{"full_page":{"markdown":"Total revenue in 2024 was $225 million, up from $180 million in 2023."}}}),
        ),
        billed: None,
        http_status_error: None,
        transport_error: None,
    };
    let (q, scale) = encode_int8_vec(&[0.; 768]);
    let data = json!({"encoder_fingerprint":CURRENT_ENCODER_FINGERPRINT, "target":"extract_relevance",
        "q_i8":q, "q_scale":scale, "temp_scale":1.65});
    let token = format!("rxp1.{}", URL_SAFE_NO_PAD.encode(data.to_string()));
    let mut read = |meta_adapter, hits| {
        let ctx = PlanContext {
            meta_adapter,
            adapter_preset: Some("identity".into()),
            ..Default::default()
        };
        let ExtractPlanOutcome::Ready { state } =
            extract_plan(Some(&engine), &mut cache, args.clone(), ctx)
        else {
            panic!()
        };
        assert_eq!(state.cache_hits, hits);
        let state = serde_json::from_value(serde_json::to_value(state).unwrap()).unwrap();
        let out = reflex_search::pipeline::extract_reduce(
            Some(&engine),
            &mut cache,
            state,
            if hits == 0 {
                std::slice::from_ref(&reply)
            } else {
                &[]
            },
        );
        assert!(!out.content.join("").contains("rxp1."));
        out.structured_content.unwrap()
    };
    let baseline = read(None, 0);
    let custom = read(Some(token), 1);
    assert_eq!(custom["adapter_applied"], "custom");
    assert_eq!(
        custom["results"][0]["markdown"],
        baseline["results"][0]["markdown"]
    );
    let score = |v: &Value| v["results"][0]["intent_match_score"].as_f64().unwrap();
    assert!((score(&custom) - 0.5).abs() < (score(&baseline) - 0.5).abs());
    assert_eq!(baseline, read(None, 1));
}

#[test]
fn serialized_cache_hit_preserves_table_window_and_score() {
    let Some(dir) = cached_model_artifact_dir() else {
        return;
    };
    let engine = S1Engine::load(&dir).unwrap();
    let mut cache = PublicPageLru::default();
    let url = "https://example.org/table";
    let args = json!({"requests":[{"url":url,"document_intent":"Which depot code is assigned to Aster 245?"}]});
    let mut table = String::from("| Name | Depot code |\n| --- | --- |\n");
    for i in 0..500 {
        table.push_str(&format!("| Aster {i} | ZV{} |\n", i + 500));
    }
    let reply = UpstreamExtractSlotResponse {
        slot_idx: 0,
        raw_json: Some(json!({"url":url,"contents":{"full_page":{"markdown":table}}})),
        billed: None,
        http_status_error: None,
        transport_error: None,
    };
    let mut previous = None;
    for hits in [0, 1] {
        let ExtractPlanOutcome::Ready { state } = extract_plan(
            Some(&engine),
            &mut cache,
            args.clone(),
            PlanContext::default(),
        ) else {
            panic!()
        };
        assert_eq!(state.cache_hits, hits);
        let state = serde_json::from_value(serde_json::to_value(state).unwrap()).unwrap();
        let out = reflex_search::pipeline::extract_reduce(
            Some(&engine),
            &mut cache,
            state,
            if hits == 0 {
                std::slice::from_ref(&reply)
            } else {
                &[]
            },
        );
        let current = out.structured_content.unwrap();
        assert!(
            current["results"][0]["markdown"]
                .as_str()
                .unwrap()
                .contains("ZV745")
        );
        if let Some(cold) = previous {
            assert_eq!(current, cold);
        }
        previous = Some(current);
    }
}

#[test]
fn model_rejects_inferred_labels_and_preserves_extraction_recovery() {
    let Some(dir) = cached_model_artifact_dir() else {
        return;
    };
    let eng = S1Engine::load(&dir).unwrap();
    for args in [
        json!({"rollouts":[{}]}),
        json!({"items":[{}]}),
        json!({"target":"next_step_stop","cases":[]}),
    ] {
        assert!(reflex_search::pipeline::calibrate(Some(&eng), args).is_error);
    }
    // Bare-root nav shell must still fail `meets_intent` and emit `search_site_scoped` recovery hint!
    let mut cache = PublicPageLru::default();
    let ExtractPlanOutcome::Ready { state } = extract_plan(
        Some(&eng),
        &mut cache,
        json!({
            "requests": [
                { "url": "https://investor.example.com/", "document_intent": "FY2025 segment operating income table" }
            ]
        }),
        PlanContext {
            caller_model: Some("qwen4-max".into()),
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
        assert!(
            list_val
                .as_array()
                .unwrap()
                .iter()
                .any(|r| r["uri"] == "reflex://adapters/model/identity")
        );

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
        assert!(ad_val["adapter"].get("adapter_token").is_none());
        assert_eq!(
            ad_val["adapter"]["mcp_headers_example"]["X-YDC-Adapter-Preset"],
            "glm-5.4"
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
fn multilingual_extract_hints_preserve_terms() {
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
fn empty_search_and_unsupported_tokens_behave_safely() {
    let Some(model_dir) = cached_model_artifact_dir() else {
        return;
    };
    let engine = S1Engine::load(&model_dir).expect("load v1.0.0");
    let plan = search_plan(
        Some(&engine),
        json!({
            "intent": "obscure nonexistent token zqx991823",
        "query":"\"zqx991823 nonexistent phrase\""
        }),
        PlanContext::default(),
    );
    let SearchPlanOutcome::Ready { state } = plan else {
        panic!("expected Ready");
    };
    let out_rev = search_reduce(
        (*state).clone(),
        &UpstreamSearchResponse {
            executed_query: Some("\"zqx991823 nonexistent phrase\"".to_string()),
            used_relaxed_retry: false,
            calls_made: 1,
            billed: None,
            recoverable_error: None,
            fatal_error: None,
            data: json!({ "results": { "web": [], "knowledge": [] } }),
        },
    );
    assert!(out_rev.structured_content.unwrap()["zero_result_guidance"].is_string());

    let out_stop = search_reduce(
        *state,
        &UpstreamSearchResponse {
            executed_query: Some("zqx991823 nonexistent phrase".to_string()),
            used_relaxed_retry: true,
            calls_made: 2,
            billed: None,
            recoverable_error: None,
            fatal_error: None,
            data: json!({ "results": { "web": [], "knowledge": [] } }),
        },
    );
    assert!(
        out_stop
            .structured_content
            .unwrap()
            .get("next_step")
            .is_none()
    );

    let resolved = reflex_search::adapter::resolve_adapter(
        Some(engine.artifact_calibration()),
        None,
        Some("rxa1.obsolete.token"),
        None,
        None,
    );
    assert!(!resolved.explicit);
    assert!(!resolved.warning.unwrap().contains("obsolete"));

    // 4. Explicit "identity" preset & unknown models ("claude-sonnet-4-6") resolve cleanly to unshifted v1.0.0 identity
    let explicit_id = reflex_search::adapter::resolve_adapter(
        Some(engine.artifact_calibration()),
        None,
        None,
        Some("identity"),
        None,
    );
    assert!(explicit_id.explicit);
    assert!(!explicit_id.stale);
    assert!(explicit_id.warning.is_none());
    assert!(explicit_id.adapter.unwrap().is_identity());

    let unknown_model = reflex_search::adapter::resolve_adapter(
        Some(engine.artifact_calibration()),
        Some("claude-sonnet-4-6"),
        None,
        None,
        None,
    );
    assert!(!unknown_model.stale);
    assert!(unknown_model.warning.is_none());
    assert!(unknown_model.adapter.unwrap().is_identity());

    let prefixed = reflex_search::adapter::resolve_adapter(
        Some(engine.artifact_calibration()),
        Some("youdotcom/qwen3.8-flash"),
        None,
        None,
        None,
    );
    assert_eq!(
        prefixed.adapter.as_ref().map(|a| a.preset_slug.as_str()),
        Some("qwen3.8-flash")
    );
}

#[test]
fn model_artifact_sha256_verification_fails_closed_on_single_byte_corruption() {
    let Some(model_dir) = cached_model_artifact_dir() else {
        return;
    };
    reflex_search::weights::verify_artifact_dir(&model_dir)
        .expect("intact v1.0.0 artifact must pass SHA-256 verification");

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
        std::os::unix::fs::symlink(model_dir.join(name), tmp.join(name)).unwrap();
    }
    // Copy heads.safetensors and flip 1 byte
    let mut bad_heads = std::fs::read(model_dir.join("heads.safetensors")).unwrap();
    bad_heads[128] ^= 0xFF;
    std::fs::write(tmp.join("heads.safetensors"), &bad_heads).unwrap();

    let err = reflex_search::weights::verify_artifact_dir(&tmp)
        .expect_err("corrupted v1.0.0 heads.safetensors must fail SHA-256 verification");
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
                        // Simulate an empty cache miss unless the caller opts into a live read.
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
        client_info: "reflex-test/1.0.0".to_string(),
        timeout_ms: 10_000,
        default_adapter_token: None,
        default_adapter_preset: None,

        s1_max_concurrency: 2,
        s1_acquire_timeout_ms: 2_000,
    };
    let rt = ReflexRuntime::new(cfg).unwrap();
    let oss_res = rt
        .search(SearchRequest::new(json!({
            "intent": "What was Switzerland annual CPI inflation in 2022?",
        "query":"\"Switzerland CPI 2022\" exact"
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
            "query":"SNB rate"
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

    // 3. Internal VPC Gateway mode (`execute` router + keyless passthrough headers + atomic `max_search_requests` cap + explicit extract source + header-free `exchanges`)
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
        client_info: "ydc-grounded/1.0.0".to_string(),
        timeout_ms: 10_000,
        default_adapter_token: None,
        default_adapter_preset: None,

        s1_max_concurrency: 2,
        s1_acquire_timeout_ms: 2_000,
    })
    .unwrap();

    // Allow one quoted query and its relaxed retry.
    let gw_search = keyless_rt
        .execute(ExecuteRequest {
            tool: "you-search".to_string(),
            args: json!({
                "intent": "Compare SNB and FSO 2022 CPI",
            "query":"\"SNB 2022\" exact"
            }),
            auth: Some(ExecuteAuth::Detailed {
                api_key: None,
                bearer: None,
                headers: internal_headers
                    .clone()
                    .into_iter()
                    .chain([
                        ("X-Search-Count".into(), "13".into()),
                        ("x-search-knowledge-count".into(), "4".into()),
                        ("X-Search-Exclude-Domains".into(), "a.test, b.test".into()),
                    ])
                    .collect(),
            }),
            endpoints: Some(ExecuteEndpoints {
                search_url: Some(format!("{base_url}/v1/search")),
                extract_url: Some(format!("{base_url}/v1/extract")),
                timeout_ms: Some(8_000),
                allow_unauthenticated: false,
            }),
            context: Some(ExecuteContext {
                caller_model: None,
                max_search_requests: Some(2),
                search_overrides: serde_json::from_value(
                    json!({"count":3,"knowledge":{"mode":"pro"}}),
                )
                .unwrap(),
                bypass_page_cache: true,
                debug_exchanges: true,
                ..ExecuteContext::default()
            }),
        })
        .await;
    assert!(!gw_search.is_error);
    assert_eq!(gw_search.telemetry.searches_used, 2);
    let ex_list = gw_search.telemetry.exchanges.as_ref().unwrap();
    assert_eq!(ex_list.len(), 2);
    for ex in ex_list {
        assert_eq!(ex.request_body["count"], 13);
        assert_eq!(
            ex.request_body["knowledge"],
            json!({"mode":"pro","count":4})
        );
        assert_eq!(
            ex.request_body["exclude_domains"],
            json!(["a.test", "b.test"])
        );
    }
    let raw_ex_json = serde_json::to_string(ex_list).unwrap();
    assert!(!raw_ex_json.contains("tenant-42"));

    // Explicit blend on a previously seen URL must not trigger a separate cache probe.
    let gw_extract = keyless_rt
        .execute(ExecuteRequest {
            tool: "you-extract".to_string(),
            args: json!({
                "requests": [{
                    "url": "https://www.snb.ch/en/publications/annual-report-2022",
                    "document_intent": "Switzerland annual average CPI inflation 2022",
                    "extraction_source": "blend"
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
    let hit = gw_search.structured_content.as_ref().unwrap()["evidence"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["url"].is_string())
        .unwrap();
    let doc = &gw_extract.structured_content.as_ref().unwrap()["results"][0];
    assert!(
        hit["source_id"]
            .as_str()
            .is_some_and(|id| id.starts_with("src_"))
    );
    assert_eq!(hit["source_id"], doc["source_id"]);
    assert_eq!(
        gw_extract.structured_content.as_ref().unwrap()["adapter_applied"],
        json!("qwen3.8-flash")
    );
    assert_eq!(gw_extract.telemetry.extract_calls, 1);
    assert_eq!(gw_extract.telemetry.extract_urls_used, 1);
    assert_eq!(gw_extract.telemetry.exchanges.as_ref().unwrap().len(), 1);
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
        "query":"SNB 2022 CPI"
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

/// Network delays cannot consume extraction permits during concurrent search.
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

    let Some(art_dir) = cached_model_artifact_dir() else {
        eprintln!("[skip] no cached v1.0.0 weights; admission test requires a loaded S1Engine");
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
        s1_max_concurrency: DEFAULT_S1_MAX_CONCURRENCY,
        // Generous bounded wait so the harness's other S1-heavy test binaries (run in parallel by
        // `cargo test`) cannot saturate the CPU past the wait. Production default is
        // DEFAULT_S1_ACQUIRE_TIMEOUT_MS (120 s); the structural property under test is that permits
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
    "query":"Switzerland SNB CPI inflation 2022"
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
    for t in tasks {
        let resp = t.await.unwrap();
        if resp.telemetry.s1_degraded_concurrency {
            degraded_after += 1;
        }
        if !resp.is_error {
            ok_after += 1;
            assert!(resp.telemetry.s1_reduce.is_none());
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
    assert_eq!(hits.load(Ordering::SeqCst), 16);
}
