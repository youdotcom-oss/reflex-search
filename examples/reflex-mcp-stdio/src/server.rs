//! Thin `rmcp` + `reqwest` MCP transport shell over `reflex-search`'s Sans-I/O pipeline.

use crate::skills_ext::{
    get_reflex_skill, list_reflex_skills, read_reflex_skill_directory, read_reflex_skill_resource,
    skill_listed_resources,
};
pub use reflex_search::pipeline::desugar_rollouts_and_structured_items;
use reflex_search::{
    adapter::{
        list_reflex_adapter_resources, read_reflex_adapter_resource_with_artifact,
        resolve_adapter_active_kid, resolve_adapter_hmac_secret,
    },
    page_cache::PublicPageLru,
    pipeline::{
        ExtractPlanOutcome, PlanContext, SearchPlanOutcome, ToolWireResponse,
        UpstreamExtractSlotResponse, UpstreamSearchBranchResponse, calibrate, extract_plan,
        extract_reduce, search_plan, search_reduce,
    },
    s1_engine::S1Engine,
    tool_specs::{
        REFLEX_EXTRACT_DESCRIPTION, REFLEX_EXTRACT_TITLE, REFLEX_EXTRACT_TOOL_NAME,
        REFLEX_SEARCH_DESCRIPTION, REFLEX_SEARCH_TITLE, REFLEX_SEARCH_TOOL_NAME,
        YOU_CALIBRATE_DESCRIPTION, YOU_CALIBRATE_TITLE, YOU_CALIBRATE_TOOL_NAME,
        canonical_calibrate_contract, canonical_extract_contract, canonical_search_contract,
    },
    usage::{merge_billed_usage, parse_billed_usage_header},
};
use rmcp::{
    ErrorData as McpError, RoleServer, ServerHandler,
    model::{
        CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock,
        GetSkillRequestParams, GetSkillResult, Implementation, ListResourcesResult,
        ListSkillsResult, ListToolsResult, MetaObject, PaginatedRequestParams,
        ReadResourceDirectoryRequestParams, ReadResourceDirectoryResult, ReadResourceRequestParams,
        ReadResourceResponse, ReadResourceResult, Resource, ResourceContents, ServerCapabilities,
        ServerConfig, Tool, ToolAnnotations,
    },
    service::RequestContext,
};
use serde_json::{Value, json};
use std::sync::{Arc, Mutex};

#[derive(Clone, Debug)]
pub struct ReflexConfig {
    pub ydc_api_key: String,
    pub search_api_url: String,
    pub extract_api_url: String,
    pub client_info: String,
    pub zdr_bypass: bool,
    pub adapter_token: Option<String>,
    pub adapter_preset: Option<String>,
}

impl Default for ReflexConfig {
    fn default() -> Self {
        Self {
            ydc_api_key: String::new(),
            search_api_url: "https://api.you.com/v1/agents/search".to_string(),
            extract_api_url: "https://api.you.com/v1/extract".to_string(),
            client_info: "reflex-mcp-stdio/0.4.6".to_string(),
            zdr_bypass: false,
            adapter_token: None,
            adapter_preset: None,
        }
    }
}

impl ReflexConfig {
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Ok(k) = std::env::var("YDC_API_KEY") {
            cfg.ydc_api_key = k.trim().to_string();
        }
        if let Ok(u) = std::env::var("YDC_SEARCH_API_URL")
            && !u.trim().is_empty()
        {
            cfg.search_api_url = u.trim().to_string();
        }
        if let Ok(u) = std::env::var("YDC_EXTRACT_API_URL")
            && !u.trim().is_empty()
        {
            cfg.extract_api_url = u.trim().to_string();
        }
        if let Ok(ci) = std::env::var("YDC_CLIENT_INFO")
            && !ci.trim().is_empty()
        {
            cfg.client_info = ci.trim().to_string();
        }
        if let Ok(z) = std::env::var("YDC_ZDR") {
            let zt = z.trim().to_ascii_lowercase();
            cfg.zdr_bypass = zt == "1" || zt == "true";
        }
        if let Ok(tok) = std::env::var("REFLEX_ADAPTER")
            && !tok.trim().is_empty()
        {
            cfg.adapter_token = Some(tok.trim().to_string());
        }
        if let Ok(preset) = std::env::var("REFLEX_ADAPTER_PRESET")
            && !preset.trim().is_empty()
        {
            cfg.adapter_preset = Some(preset.trim().to_string());
        }
        cfg
    }
}

#[derive(Clone)]
pub struct ReflexMcpServer {
    pub config: ReflexConfig,
    pub s1_engine: Option<Arc<S1Engine>>,
    pub http_client: reqwest::Client,
    pub page_cache: Arc<Mutex<PublicPageLru>>,
}

pub fn build_search_tool() -> Tool {
    let contract = canonical_search_contract();
    let input_map = contract
        .input_schema
        .as_object()
        .expect("object input_schema")
        .clone();
    let output_map = contract
        .output_schema
        .as_object()
        .expect("object output_schema")
        .clone();
    let mut tool = Tool::new(
        REFLEX_SEARCH_TOOL_NAME,
        REFLEX_SEARCH_DESCRIPTION,
        Arc::new(input_map),
    )
    .with_title(REFLEX_SEARCH_TITLE)
    .with_annotations(
        ToolAnnotations::new()
            .read_only(true)
            .destructive(false)
            .open_world(true),
    );
    tool.output_schema = Some(Arc::new(output_map));
    tool
}

pub fn build_extract_tool() -> Tool {
    let contract = canonical_extract_contract();
    let input_map = contract
        .input_schema
        .as_object()
        .expect("object input_schema")
        .clone();
    let output_map = contract
        .output_schema
        .as_object()
        .expect("object output_schema")
        .clone();
    let mut tool = Tool::new(
        REFLEX_EXTRACT_TOOL_NAME,
        REFLEX_EXTRACT_DESCRIPTION,
        Arc::new(input_map),
    )
    .with_title(REFLEX_EXTRACT_TITLE)
    .with_annotations(
        ToolAnnotations::new()
            .read_only(true)
            .destructive(false)
            .open_world(true),
    );
    tool.output_schema = Some(Arc::new(output_map));
    tool
}

pub fn build_calibrate_tool() -> Tool {
    let contract = canonical_calibrate_contract();
    let input_map = contract
        .input_schema
        .as_object()
        .expect("object input_schema")
        .clone();
    let output_map = contract
        .output_schema
        .as_object()
        .expect("object output_schema")
        .clone();
    let mut tool = Tool::new(
        YOU_CALIBRATE_TOOL_NAME,
        YOU_CALIBRATE_DESCRIPTION,
        Arc::new(input_map),
    )
    .with_title(YOU_CALIBRATE_TITLE)
    .with_annotations(
        ToolAnnotations::new()
            .read_only(true)
            .destructive(false)
            .open_world(true),
    );
    tool.output_schema = Some(Arc::new(output_map));
    tool
}

fn wire_to_call_result(w: ToolWireResponse) -> CallToolResult {
    let blocks: Vec<ContentBlock> = w.content.into_iter().map(ContentBlock::text).collect();
    if w.is_error {
        CallToolResult::error(blocks)
    } else {
        let mut res = CallToolResult::success(blocks);
        res.structured_content = w.structured_content;
        if let Some(m) = w.meta {
            res.meta = Some(MetaObject(m));
        }
        res
    }
}

enum SearchHttpErr {
    Fatal(String),
    Recoverable(String),
}

impl ReflexMcpServer {
    pub fn new(config: ReflexConfig, s1_engine: Option<Arc<S1Engine>>) -> Self {
        let http_client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(110))
            .build()
            .expect("build reqwest client");
        Self {
            config,
            s1_engine,
            http_client,
            page_cache: Arc::new(Mutex::new(PublicPageLru::default())),
        }
    }

    fn base_plan_context(&self) -> PlanContext {
        PlanContext {
            caller_model: None,
            adapter_token: self.config.adapter_token.clone(),
            adapter_preset: self.config.adapter_preset.clone(),
            meta_adapter: None,
            zdr_bypass: self.config.zdr_bypass,
            max_branches: None,
            host_round: None,
        }
    }

    async fn fetch_single_search(
        &self,
        body: &Value,
    ) -> Result<(Value, Option<Value>), SearchHttpErr> {
        let mut resp = None;
        for attempt in 0..3u64 {
            let r = self
                .http_client
                .post(&self.config.search_api_url)
                .header("X-API-Key", &self.config.ydc_api_key)
                .header("X-Client-Info", &self.config.client_info)
                .header("Accept-Encoding", "identity")
                .header("Content-Type", "application/json")
                .json(body)
                .send()
                .await
                .map_err(|e| {
                    SearchHttpErr::Recoverable(format!("Search API request failed: {e}"))
                })?;
            let code = r.status().as_u16();
            if (code == 429 || code >= 502) && attempt < 2 {
                tokio::time::sleep(std::time::Duration::from_millis(750 * (attempt + 1))).await;
                continue;
            }
            resp = Some(r);
            break;
        }
        let resp = resp.expect("at least one search attempt");

        let status = resp.status().as_u16();
        if !resp.status().is_success() {
            return match status {
                401 => Err(SearchHttpErr::Fatal(
                    "Authentication failed (HTTP 401): invalid You.com API key.".to_string(),
                )),
                402 => Err(SearchHttpErr::Fatal(
                    "Payment required (HTTP 402): insufficient You.com API credits.".to_string(),
                )),
                403 => Err(SearchHttpErr::Fatal(
                    "Forbidden (HTTP 403): API key lacks access to /v1/agents/search.".to_string(),
                )),
                _ => Err(SearchHttpErr::Recoverable(format!(
                    "Search API returned HTTP {status}"
                ))),
            };
        }

        let usage_hdr = resp
            .headers()
            .get("x-ydc-usage")
            .and_then(|h| h.to_str().ok())
            .map(ToString::to_string);
        let billed = parse_billed_usage_header(usage_hdr.as_deref());
        let data: Value = resp
            .json()
            .await
            .map_err(|e| SearchHttpErr::Recoverable(format!("Invalid Search API JSON: {e}")))?;
        Ok((data, billed))
    }

    pub async fn handle_reflex_search(&self, raw_args: Value) -> CallToolResult {
        if self.config.ydc_api_key.trim().is_empty() {
            return CallToolResult::error(vec![ContentBlock::text(
                "Error: Authentication required. reflex-search requires a valid You.com API key.",
            )]);
        }

        let eng = self.s1_engine.clone();
        let ctx = self.base_plan_context();
        let plan_out =
            tokio::task::spawn_blocking(move || search_plan(eng.as_deref(), raw_args, ctx))
                .await
                .expect("search_plan task");

        let state = match plan_out {
            SearchPlanOutcome::Ready { state } => *state,
            SearchPlanOutcome::BudgetExhausted => {
                return CallToolResult::error(vec![ContentBlock::text(
                    "Error: Search budget exhausted.",
                )]);
            }
            SearchPlanOutcome::Error { response } => return wire_to_call_result(response),
        };

        let mut tasks = Vec::with_capacity(state.branches.len());
        for b in state.branches.clone() {
            let srv = self.clone();
            tasks.push(tokio::spawn(async move {
                match srv.fetch_single_search(&b.primary_body).await {
                    Err(SearchHttpErr::Fatal(f)) => UpstreamSearchBranchResponse {
                        branch_idx: b.branch_idx,
                        executed_query: None,
                        used_relaxed_retry: false,
                        calls_made: 1,
                        data: Value::Null,
                        billed: None,
                        fatal_error: Some(f),
                        recoverable_error: None,
                    },
                    Err(SearchHttpErr::Recoverable(r)) => UpstreamSearchBranchResponse {
                        branch_idx: b.branch_idx,
                        executed_query: None,
                        used_relaxed_retry: false,
                        calls_made: 1,
                        data: Value::Null,
                        billed: None,
                        fatal_error: None,
                        recoverable_error: Some(r),
                    },
                    Ok((first_data, b1)) => {
                        let total_first =
                            first_data["results"]["web"].as_array().map_or(0, Vec::len)
                                + first_data["results"]["news"].as_array().map_or(0, Vec::len)
                                + first_data["results"]["knowledge"]
                                    .as_array()
                                    .map_or(0, Vec::len);
                        if total_first == 0
                            && let Some(ref retry_body) = b.relaxed_fallback_body
                            && let Ok((second_data, b2)) = srv.fetch_single_search(retry_body).await
                        {
                            return UpstreamSearchBranchResponse {
                                branch_idx: b.branch_idx,
                                executed_query: b.relaxed_query,
                                used_relaxed_retry: true,
                                calls_made: 2,
                                data: second_data,
                                billed: merge_billed_usage(&[b1, b2]),
                                fatal_error: None,
                                recoverable_error: None,
                            };
                        }
                        UpstreamSearchBranchResponse {
                            branch_idx: b.branch_idx,
                            executed_query: Some(b.normalized_query),
                            used_relaxed_retry: false,
                            calls_made: 1,
                            data: first_data,
                            billed: b1,
                            fatal_error: None,
                            recoverable_error: None,
                        }
                    }
                }
            }));
        }

        let mut responses = Vec::with_capacity(tasks.len());
        for (i, t) in tasks.into_iter().enumerate() {
            match t.await {
                Ok(r) => responses.push(r),
                Err(e) => responses.push(UpstreamSearchBranchResponse {
                    branch_idx: i,
                    executed_query: None,
                    used_relaxed_retry: false,
                    calls_made: 1,
                    data: Value::Null,
                    billed: None,
                    fatal_error: None,
                    recoverable_error: Some(format!("search task panicked: {e}")),
                }),
            }
        }

        let eng2 = self.s1_engine.clone();
        let reduced =
            tokio::task::spawn_blocking(move || search_reduce(eng2.as_deref(), state, &responses))
                .await
                .expect("search_reduce task");

        wire_to_call_result(reduced)
    }

    pub async fn handle_reflex_extract(&self, raw_args: Value) -> CallToolResult {
        if self.config.ydc_api_key.trim().is_empty() {
            return CallToolResult::error(vec![ContentBlock::text(
                "Error: Authentication required. reflex-extract requires a valid You.com API key.",
            )]);
        }

        let plan_out = {
            let mut cache = self.page_cache.lock().expect("page_cache lock");
            extract_plan(
                self.s1_engine.as_deref(),
                &mut cache,
                raw_args,
                self.base_plan_context(),
            )
        };

        let state = match plan_out {
            ExtractPlanOutcome::Ready { state } => *state,
            ExtractPlanOutcome::Error { response } => return wire_to_call_result(response),
        };

        let mut tasks = Vec::new();
        for slot in state
            .slots
            .iter()
            .filter(|s| s.pre_resolved.is_none())
            .cloned()
        {
            let srv = self.clone();
            tasks.push(tokio::spawn(async move {
                enum Attempt {
                    Ok {
                        raw_json: Value,
                        billed: Option<Value>,
                        upstream_zdr: bool,
                    },
                    Status(u16),
                    Transport(String, bool),
                }

                let send_body = |body: Value| {
                    let client = srv.http_client.clone();
                    let url = srv.config.extract_api_url.clone();
                    let key = srv.config.ydc_api_key.clone();
                    let ci = srv.config.client_info.clone();
                    async move {
                        let mut resp_opt = None;
                        for attempt in 0..3u64 {
                            let r = match client
                                .post(&url)
                                .header("X-API-Key", &key)
                                .header("X-Client-Info", &ci)
                                .header("Accept-Encoding", "identity")
                                .header("Content-Type", "application/json")
                                .json(&body)
                                .send()
                                .await
                            {
                                Ok(r) => r,
                                Err(e) => {
                                    return Attempt::Transport(
                                        format!("Extract request failed: {e}"),
                                        e.is_timeout(),
                                    );
                                }
                            };
                            let c = r.status().as_u16();
                            if (c == 429 || c >= 502) && attempt < 2 {
                                tokio::time::sleep(std::time::Duration::from_millis(
                                    750 * (attempt + 1),
                                ))
                                .await;
                                continue;
                            }
                            resp_opt = Some(r);
                            break;
                        }
                        let resp = resp_opt.expect("at least one extract attempt");
                        let code = resp.status().as_u16();
                        if !resp.status().is_success() {
                            return Attempt::Status(code);
                        }
                        let usage_hdr = resp
                            .headers()
                            .get("x-ydc-usage")
                            .and_then(|h| h.to_str().ok())
                            .map(ToString::to_string);
                        let billed = parse_billed_usage_header(usage_hdr.as_deref());
                        let upstream_zdr = resp
                            .headers()
                            .get("x-ydc-zdr")
                            .and_then(|h| h.to_str().ok())
                            .is_some_and(|v| v.trim() == "1" || v.eq_ignore_ascii_case("true"));
                        match resp.json::<Value>().await {
                            Ok(j) => Attempt::Ok {
                                raw_json: j,
                                billed,
                                upstream_zdr,
                            },
                            Err(e) => {
                                Attempt::Transport(format!("Invalid Extract JSON: {e}"), false)
                            }
                        }
                    }
                };

                let Some(p_body) = slot.primary_body else {
                    return UpstreamExtractSlotResponse {
                        slot_idx: slot.slot_idx,
                        raw_json: None,
                        billed: None,
                        upstream_zdr: false,
                        http_status_error: None,
                        transport_error: Some("Missing primary extract body".to_string()),
                    };
                };

                let mut attempt = send_body(p_body).await;
                let cache_miss = match &attempt {
                    Attempt::Status(404 | 422) => true,
                    Attempt::Ok { raw_json, .. } => {
                        let md = raw_json["contents"]["full_page"]["markdown"]
                            .as_str()
                            .unwrap_or("");
                        let html = raw_json["contents"]["full_page"]["html"]
                            .as_str()
                            .unwrap_or("");
                        md.is_empty() && html.is_empty()
                    }
                    _ => false,
                };
                if slot.prefer_upstream_cache
                    && cache_miss
                    && let Some(b_body) = slot.blend_fallback_body
                {
                    attempt = send_body(b_body).await;
                } else if matches!(
                    &attempt,
                    Attempt::Status(408 | 502 | 504) | Attempt::Transport(_, true)
                ) && let Some(c_body) = slot.timeout_cache_fallback_body
                {
                    attempt = send_body(c_body).await;
                }

                match attempt {
                    Attempt::Ok {
                        raw_json,
                        billed,
                        upstream_zdr,
                    } => UpstreamExtractSlotResponse {
                        slot_idx: slot.slot_idx,
                        raw_json: Some(raw_json),
                        billed,
                        upstream_zdr,
                        http_status_error: None,
                        transport_error: None,
                    },
                    Attempt::Status(code) => UpstreamExtractSlotResponse {
                        slot_idx: slot.slot_idx,
                        raw_json: None,
                        billed: None,
                        upstream_zdr: false,
                        http_status_error: Some(code),
                        transport_error: None,
                    },
                    Attempt::Transport(msg, _) => UpstreamExtractSlotResponse {
                        slot_idx: slot.slot_idx,
                        raw_json: None,
                        billed: None,
                        upstream_zdr: false,
                        http_status_error: None,
                        transport_error: Some(msg),
                    },
                }
            }));
        }

        let mut responses = Vec::with_capacity(tasks.len());
        for t in tasks {
            if let Ok(r) = t.await {
                responses.push(r);
            }
        }

        let eng = self.s1_engine.clone();
        let cache_arc = self.page_cache.clone();
        let reduced = tokio::task::spawn_blocking(move || {
            let mut cache = cache_arc.lock().expect("page_cache lock");
            extract_reduce(eng.as_deref(), &mut cache, state, &responses)
        })
        .await
        .expect("extract_reduce task");

        wire_to_call_result(reduced)
    }

    pub async fn handle_you_calibrate(&self, raw_args: Value) -> CallToolResult {
        if self.config.ydc_api_key.trim().is_empty() {
            return CallToolResult::error(vec![ContentBlock::text(
                "Error: Authentication required. you-calibrate requires a valid You.com API key.",
            )]);
        }
        let eng = self.s1_engine.clone();
        let out = tokio::task::spawn_blocking(move || calibrate(eng.as_deref(), raw_args))
            .await
            .expect("calibrate task");
        wire_to_call_result(out)
    }
}

impl ServerHandler for ReflexMcpServer {
    fn get_info(&self) -> ServerConfig {
        let mut cfg = ServerConfig::new(
            ServerCapabilities::builder()
                .enable_tools()
                .enable_resources()
                .enable_skills_with_directory_read()
                .build(),
        );
        cfg.server_info = Implementation::new("you-reflex-mcp-stdio", "0.4.6");
        cfg
    }

    fn get_tool(&self, name: &str) -> Option<Tool> {
        match name {
            REFLEX_SEARCH_TOOL_NAME => Some(build_search_tool()),
            REFLEX_EXTRACT_TOOL_NAME => Some(build_extract_tool()),
            YOU_CALIBRATE_TOOL_NAME => Some(build_calibrate_tool()),
            _ => None,
        }
    }

    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, McpError> {
        #[allow(clippy::field_reassign_with_default)]
        let res = {
            let mut r = ListToolsResult::default();
            r.tools = vec![
                build_search_tool(),
                build_extract_tool(),
                build_calibrate_tool(),
            ];
            r
        };
        Ok(res)
    }

    async fn list_skills(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListSkillsResult, McpError> {
        Ok(list_reflex_skills())
    }

    async fn get_skill(
        &self,
        request: GetSkillRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<GetSkillResult, McpError> {
        get_reflex_skill(&request.uri)
    }

    async fn read_resource_directory(
        &self,
        request: ReadResourceDirectoryRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<ReadResourceDirectoryResult, McpError> {
        read_reflex_skill_directory(&request.uri)
    }

    async fn list_resources(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListResourcesResult, McpError> {
        let mut resources: Vec<Resource> = list_reflex_adapter_resources()
            .into_iter()
            .map(|d| {
                Resource::new(d.uri, d.name)
                    .with_title(d.title)
                    .with_description(d.description)
                    .with_mime_type(d.mime_type)
            })
            .collect();
        resources.extend(skill_listed_resources());
        #[allow(clippy::field_reassign_with_default)]
        let res = {
            let mut r = ListResourcesResult::default();
            r.resources = resources;
            r
        };
        Ok(res)
    }

    async fn read_resource(
        &self,
        request: ReadResourceRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<ReadResourceResponse, McpError> {
        if let Some(skill_res) = read_reflex_skill_resource(&request.uri) {
            return Ok(ReadResourceResponse::Complete(skill_res));
        }
        let secret = resolve_adapter_hmac_secret();
        let kid = resolve_adapter_active_kid();
        let art_cal = self
            .s1_engine
            .as_deref()
            .map(S1Engine::artifact_calibration);
        let Some((uri, mime, text)) =
            read_reflex_adapter_resource_with_artifact(art_cal, &request.uri, &secret, &kid)
        else {
            return Err(McpError::resource_not_found(
                format!("Unknown resource '{}'", request.uri),
                None,
            ));
        };
        Ok(ReadResourceResponse::Complete(ReadResourceResult::new(
            vec![ResourceContents::text(text, uri).with_mime_type(mime)],
        )))
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, McpError> {
        let mut raw_args = request
            .arguments
            .map(Value::Object)
            .unwrap_or_else(|| json!({}));
        let req_meta_tok = request
            .meta
            .as_ref()
            .and_then(|m| m.0.get("you/adapter"))
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty());
        let ctx_meta_tok = context
            .meta
            .get("you/adapter")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty());
        if let Some(meta_tok) = req_meta_tok.or(ctx_meta_tok)
            && let Some(obj) = raw_args.as_object_mut()
        {
            obj.insert("__meta_adapter".to_string(), json!(meta_tok));
        }
        let host_round_val = request
            .meta
            .as_ref()
            .and_then(|m| m.0.get("you/host_round"))
            .and_then(Value::as_u64)
            .or_else(|| context.meta.get("you/host_round").and_then(Value::as_u64));
        if let Some(hr) = host_round_val
            && let Some(obj) = raw_args.as_object_mut()
        {
            obj.insert("__host_round".to_string(), json!(hr));
        }
        match request.name.as_ref() {
            REFLEX_SEARCH_TOOL_NAME => Ok(CallToolResponse::Complete(
                self.handle_reflex_search(raw_args).await,
            )),
            REFLEX_EXTRACT_TOOL_NAME => Ok(CallToolResponse::Complete(
                self.handle_reflex_extract(raw_args).await,
            )),
            YOU_CALIBRATE_TOOL_NAME => Ok(CallToolResponse::Complete(
                self.handle_you_calibrate(raw_args).await,
            )),
            other => Err(McpError::invalid_params(
                format!("Unknown tool '{other}'"),
                None,
            )),
        }
    }
}
