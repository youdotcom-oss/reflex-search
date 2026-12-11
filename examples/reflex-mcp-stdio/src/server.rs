//! Thin `rmcp` MCP transport shell over `youdotcom-reflex-search`'s pooled [`ReflexRuntime`].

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
    pipeline::ToolWireResponse,
    runtime::{
        DEFAULT_S1_ACQUIRE_TIMEOUT_MS, DEFAULT_S1_MAX_CONCURRENCY, ExtractRequest, ReflexRuntime,
        RuntimeConfig, SearchRequest,
    },
    s1_engine::S1Engine,
    tool_specs::{
        YOU_CALIBRATE_DESCRIPTION, YOU_CALIBRATE_TITLE, YOU_CALIBRATE_TOOL_NAME,
        YOU_EXTRACT_DESCRIPTION, YOU_EXTRACT_TITLE, YOU_EXTRACT_TOOL_NAME, YOU_SEARCH_DESCRIPTION,
        YOU_SEARCH_TITLE, YOU_SEARCH_TOOL_NAME, canonical_calibrate_contract,
        canonical_extract_contract, canonical_search_contract,
    },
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
use std::sync::Arc;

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
            search_api_url: "https://ydc-index.io/v1/search".to_string(),
            extract_api_url: "https://ydc-index.io/v1/extract".to_string(),
            client_info: concat!("reflex-mcp-stdio/", env!("CARGO_PKG_VERSION")).to_string(),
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
    pub runtime: ReflexRuntime,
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
        YOU_SEARCH_TOOL_NAME,
        YOU_SEARCH_DESCRIPTION,
        Arc::new(input_map),
    )
    .with_title(YOU_SEARCH_TITLE)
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
        YOU_EXTRACT_TOOL_NAME,
        YOU_EXTRACT_DESCRIPTION,
        Arc::new(input_map),
    )
    .with_title(YOU_EXTRACT_TITLE)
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

impl ReflexMcpServer {
    pub fn new(config: ReflexConfig, s1_engine: Option<Arc<S1Engine>>) -> Self {
        let default_api_key = {
            let trimmed = config.ydc_api_key.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_string())
        };
        let rt_cfg = RuntimeConfig {
            model_dir: None,
            disable_s1: s1_engine.is_none(),
            search_url: config.search_api_url.clone(),
            extract_url: config.extract_api_url.clone(),
            default_api_key,
            client_info: config.client_info.clone(),
            timeout_ms: 110_000,
            default_adapter_token: config.adapter_token.clone(),
            default_adapter_preset: config.adapter_preset.clone(),
            default_zdr_bypass: config.zdr_bypass,
            s1_max_concurrency: DEFAULT_S1_MAX_CONCURRENCY,
            s1_acquire_timeout_ms: DEFAULT_S1_ACQUIRE_TIMEOUT_MS,
        };
        let runtime = ReflexRuntime::with_engine(rt_cfg, s1_engine.clone())
            .expect("build ReflexRuntime for ReflexMcpServer");
        Self {
            config,
            s1_engine,
            runtime,
        }
    }

    pub async fn handle_you_search(&self, raw_args: Value) -> CallToolResult {
        wire_to_call_result(
            self.runtime
                .search(SearchRequest::new(raw_args))
                .await
                .into_wire(),
        )
    }

    pub async fn handle_you_extract(&self, raw_args: Value) -> CallToolResult {
        wire_to_call_result(
            self.runtime
                .extract(ExtractRequest::new(raw_args))
                .await
                .into_wire(),
        )
    }

    pub async fn handle_reflex_search(&self, raw_args: Value) -> CallToolResult {
        self.handle_you_search(raw_args).await
    }

    pub async fn handle_reflex_extract(&self, raw_args: Value) -> CallToolResult {
        self.handle_you_extract(raw_args).await
    }

    pub async fn handle_you_calibrate(&self, raw_args: Value) -> CallToolResult {
        if self.config.ydc_api_key.trim().is_empty() {
            return CallToolResult::error(vec![ContentBlock::text(
                "Error: Authentication required. you-calibrate requires a valid You.com API key.",
            )]);
        }
        wire_to_call_result(self.runtime.calibrate(raw_args).await.into_wire())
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
        cfg.server_info = Implementation::new("you-reflex-mcp-stdio", env!("CARGO_PKG_VERSION"));
        cfg
    }

    fn get_tool(&self, name: &str) -> Option<Tool> {
        match name {
            YOU_SEARCH_TOOL_NAME | "reflex-search" => Some(build_search_tool()),
            YOU_EXTRACT_TOOL_NAME | "reflex-extract" => Some(build_extract_tool()),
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
            YOU_SEARCH_TOOL_NAME | "reflex-search" => Ok(CallToolResponse::Complete(
                self.handle_you_search(raw_args).await,
            )),
            YOU_EXTRACT_TOOL_NAME | "reflex-extract" => Ok(CallToolResponse::Complete(
                self.handle_you_extract(raw_args).await,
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
