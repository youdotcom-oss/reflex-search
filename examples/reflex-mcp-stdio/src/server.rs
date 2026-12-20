//! MCP framing and host access checks over a shared SDK runtime.

use crate::skills_ext::{
    get_reflex_skill, list_reflex_skills, read_reflex_skill_directory, read_reflex_skill_resource,
    skill_listed_resources,
};
use reflex_search::{
    adapter::list_reflex_adapter_resources,
    pipeline::ToolWireResponse,
    runtime::{ExecuteContext, ExecuteRequest, ReflexRuntime},
    search::SEARCH_META_KEY,
    tool_specs::{
        ToolProjection, YOU_CALIBRATE_TOOL_NAME, YOU_EXTRACT_TOOL_NAME, YOU_SEARCH_TOOL_NAME,
        project_tool_contracts,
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
        ServerConfig, Tool,
    },
    service::RequestContext,
};
use serde_json::Value;
use std::sync::LazyLock;

static TOOLS: LazyLock<Vec<Tool>> = LazyLock::new(|| {
    serde_json::from_value(project_tool_contracts(ToolProjection::Mcp, true))
        .expect("valid SDK MCP contracts")
});

#[derive(Clone)]
pub struct ReflexMcpServer {
    pub runtime: ReflexRuntime,
}

fn wire_to_call_result(w: ToolWireResponse) -> CallToolResult {
    let blocks = w.content.into_iter().map(ContentBlock::text).collect();
    let mut result = if w.is_error {
        CallToolResult::error(blocks)
    } else {
        CallToolResult::success(blocks)
    };
    result.structured_content = w.structured_content;
    result.meta = w.meta.map(MetaObject);
    result
}

fn tool(name: &str) -> Option<&'static Tool> {
    let canonical = match name {
        "reflex-search" => YOU_SEARCH_TOOL_NAME,
        "reflex-extract" => YOU_EXTRACT_TOOL_NAME,
        other => other,
    };
    TOOLS.iter().find(|t| t.name == canonical)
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
        tool(name).cloned()
    }

    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, McpError> {
        Ok(ListToolsResult::with_all_items(TOOLS.clone()))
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
        let resources = list_reflex_adapter_resources()
            .into_iter()
            .map(|d| {
                Resource::new(d.uri, d.name)
                    .with_title(d.title)
                    .with_description(d.description)
                    .with_mime_type(d.mime_type)
            })
            .chain(skill_listed_resources())
            .collect();
        Ok(ListResourcesResult::with_all_items(resources))
    }

    async fn read_resource(
        &self,
        request: ReadResourceRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<ReadResourceResponse, McpError> {
        if let Some(skill_res) = read_reflex_skill_resource(&request.uri) {
            return Ok(ReadResourceResponse::Complete(skill_res));
        }
        let (uri, mime, text) = self
            .runtime
            .read_adapter_resource(&request.uri)
            .ok_or_else(|| {
                McpError::resource_not_found(format!("Unknown resource '{}'", request.uri), None)
            })?;
        Ok(ReadResourceResponse::Complete(ReadResourceResult::new(
            vec![ResourceContents::text(text, uri).with_mime_type(mime)],
        )))
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, McpError> {
        let name = tool(&request.name)
            .ok_or_else(|| {
                McpError::invalid_params(format!("Unknown tool '{}'", request.name), None)
            })?
            .name
            .as_ref();
        let error = |message| {
            CallToolResponse::Complete(CallToolResult::error(vec![ContentBlock::text(message)]))
        };
        if name == YOU_CALIBRATE_TOOL_NAME && !self.runtime.has_default_api_key() {
            return Ok(error(
                "Error: Authentication required. you-calibrate requires a valid You.com API key."
                    .to_owned(),
            ));
        }
        let meta = |key: &str| {
            request
                .meta
                .as_ref()
                .and_then(|m| m.0.get(key))
                .or_else(|| context.meta.get(key))
        };
        let mut ctx = ExecuteContext {
            meta_adapter: meta("you/adapter")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(str::to_owned),
            ..Default::default()
        };
        if name == YOU_SEARCH_TOOL_NAME
            && let Some(value) = meta(SEARCH_META_KEY)
        {
            ctx.search_overrides = match serde_json::from_value(value.clone()) {
                Ok(v) => v,
                Err(err) => return Ok(error(format!("Invalid {SEARCH_META_KEY} override: {err}"))),
            };
        }
        let mut req =
            ExecuteRequest::new(name, Value::Object(request.arguments.unwrap_or_default()));
        req.context = Some(ctx);
        let response = self.runtime.execute(req).await;
        Ok(CallToolResponse::Complete(wire_to_call_result(
            response.into_wire(),
        )))
    }
}
