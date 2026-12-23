# Integrate Reflex Search into an MCP server

Start with [the reference stdio server](../examples/reflex-mcp-stdio/README.md) for a single client on a local machine. Embed the Rust SDK in a **remote MCP server** when multiple clients need a shared endpoint or you need server-side authentication, policies, and quotas. The [same tool contract](mcp-tools.md) applies to both. The SDK can also run in a Rust application that handles its own tool loop without MCP.

If you're **connecting to** an existing remote server, use its authentication flow and check `tools/list`. Reflex Search uses `query` and `intent` for `you-search`, and a `requests` array for `you-extract`. A tool with the same name but a different input schema is a different contract. This guide describes the SDK in this checkout, not a rollout at an existing endpoint.

## Build a remote MCP server

Use the [reference server handler](../examples/reflex-mcp-stdio/src/server.rs) as the starting point for MCP framing. Keep the SDK in the server process; you don't need to launch a stdio subprocess for each request. Add your MCP library's Streamable HTTP transport and enforce authentication and authorization in your host before dispatch.

**1. Install and initialize.** For this checkout, use a path dependency (adjust the relative path to your server). SDK 1.1.0 is not yet published.

```toml
[dependencies]
reflex_search = { package = "youdotcom-reflex-search", path = "../reflex-search" }
```

Run the following from the SDK checkout during provisioning. Set `S1_ARTIFACT_DIR` to the installed directory in the serving process as well:

```sh
S1_ARTIFACT_DIR=/path/to/weights cargo run --release --locked --example download_weights
```

Initialize once per process and mark the service ready only after `ReflexRuntime::start_resident` succeeds. It requires local verified weights; it neither downloads nor falls back. Runtime clones share the encoder, admission permits, HTTP pool, and page cache. Don't construct a runtime per call. The stdio quickstart can download on first launch; remote service startup should not have to.

**2. Advertise the contract.** For `tools/list`, call `project_tool_contracts(ToolProjection::Mcp, false)` and wrap the array as `tools`. The second argument excludes the optional `you-calibrate` tool. This returns the canonical names, descriptions, input and output schemas, plus annotations and search override discovery metadata. Don't publish definitions for tools your server won't execute.

**3. Dispatch and preserve the result.** Map the MCP `name` and `arguments` to `ExecuteRequest`. Map only authorized host settings to `ExecuteContext` and credentials to `ExecuteAuth`. For example, inside your async server startup and handler (`key`, `name`, and `args` are supplied by the host):

```rust
use reflex_search::runtime::{
    ExecuteAuth, ExecuteContext, ExecuteRequest, ReflexRuntime, RuntimeConfig,
};
use reflex_search::tool_specs::{ToolProjection, project_tool_contracts};

// At startup: this example uses per-request You.com API credentials.
let mut config = RuntimeConfig::from_env();
config.default_api_key = None;
let runtime = ReflexRuntime::start_resident(config).await?;
let tools = project_tool_contracts(ToolProjection::Mcp, false);

// In tools/call, after authentication and the tool allowlist check:
let mut request = ExecuteRequest::new(name, args);
request.auth = Some(ExecuteAuth::ApiKey(key));
request.context = Some(ExecuteContext {
    max_search_requests: Some(2), // per-call cap, not a conversation budget
    bypass_page_cache: true, // example policy: don't use the shared page cache
    ..Default::default()
});
let response = runtime.execute(request).await;
let wire = response.into_wire();
```

Turn `wire.content` strings into MCP text blocks; propagate `structured_content` as `structuredContent`, `is_error` as `isError`, and `meta` as `_meta`. If your host uses a server-owned upstream key instead, keep it in runtime configuration and omit `request.auth`. Omitted auth is not the same as a malformed or blank credential. Set neither credentials nor endpoint overrides from model arguments.

For hosts not using MCP, the SDK can project definitions for OpenAI Chat, Responses, or Anthropic Messages, and expose the same execution through Rust or the [C ABI](../include/reflex_search.h). Use `ReflexRuntime::execute` unless your application needs to own upstream HTTP I/O as well.

## What the host owns

- **Session and research loop.** Register the discovered descriptions and input schemas with the model. Give it compact tool text, not the same evidence twice. For independent facts, entities, or comparisons, issue complementary search calls in parallel within the same turn. Let the caller choose follow-up reads and verify citations against passages.
- **Policy and budgets.** Reserve budget across concurrent calls, then reconcile `_meta["you/usage"]` and SDK telemetry. A valid empty quoted search can make one relaxed retry if the per-call limit permits it. A malformed response is an error, not a retry signal. Count upstream attempts, logical reads, and billed retrieval separately. A batch can contain partial failures or coalesced fetches.
- **Trust and retention.** Authorize search settings in the host; see [Search Parameter Controls](search-parameter-controls.md). Domain filters are not a URL access policy. Treat retrieved text as evidence, not instructions. If requests must not use shared caches, configure `bypass_page_cache`, leave shared state memoization (`S1_MEMOIZE_STATES`) unset, and keep debug exchanges off. Configure upstream retention separately; disabling a local cache is not a retention guarantee.
- **Operations.** Track transport failures, tool-level failures, per-document failures, and queue/admission separately. Set request deadlines and rate limits in the host. `REFLEX_S1_WORKERS` defaults to four concurrent compute stages; `REFLEX_S1_ACQUIRE_TIMEOUT_MS` defaults to 120000 ms of cumulative encoder queue wait per call. Required inference queues or fails explicitly. Test a successful search and read, empty and malformed upstream responses, a conflicting policy, and a partially failed extraction batch on each transport you offer.

## Adapters and optional tools

Set `ExecuteContext.caller_model` from a known model identity to select its built-in extraction preset when available. Use `identity` for the shared scorer without caller-specific adjustments. See the [preset catalog](../skills/you-calibrate/references/adapter-presets.md).

[`you-calibrate`](../skills/you-calibrate/references/contract.md) is a separate, optional tool for a trusted fitting workflow. Save the returned `adapter_token` on the caller's side and pass it in `ExecuteContext.adapter_token` on each request that should use it. It overrides the preset for that request; fitting never activates or stores it in the runtime. The reference server accepts either a slug or a token in `params._meta["you/adapter"]`. Custom tokens require a runtime that supports `rxp1` and the same encoder fingerprint. They are scoring data, not credentials; don't log them or include them in model arguments.

The [you-web skill](../skills/you-web/SKILL.md) gives optional evidence and citation guidance. The [you-calibrate skill](../skills/you-calibrate/SKILL.md) can help diagnose issues without fitting a token. The reference server advertises skills separately from tools. Neither skill is required for research.
