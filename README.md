# Reflex Search

Give your agent two tools. **`you-search`** selects whole passages from one query, preserving upstream web order. **`you-extract`** reads a webpage or PDF for specific evidence using the [local CPU model](https://huggingface.co/youdotcom/reflex-search). You.com handles retrieval. The agent plans parallel searches, chooses what to read and writes the answer.

**One encoder can serve different callers.** Tell Reflex which language model is using the tools, and it can adjust how it scores extracted evidence for that model. No extra LLM call or per-user history is required. [Why the caller matters](#why-the-caller-matters).

**SDK 1.0.1 pairs with model 1.0.0.** The SDK handles retrieval and local inference. Your application controls follow-up calls, budgets and citations. For unmodified responses, use the [You.com APIs](https://you.com/docs).

[Integration guide for AI agents](docs/integration-guide.md) · [Search Parameter Controls](docs/search-parameter-controls.md) · [Migrate an existing integration](docs/integration-guide.md#migrate-an-existing-integration) · [Optional you-web skill](skills/you-web/SKILL.md)

## Start with MCP

From this checkout, with Rust 1.89+ and a [You.com API key](https://you.com/platform):

```sh
cargo build --release --locked -p reflex-mcp-stdio
```

Have your MCP client launch the binary with `YDC_API_KEY` in the process environment. Keep the key out of prompts and tool arguments.

```json
{
  "mcpServers": {
    "you": { "command": "/absolute/path/to/reflex-search/target/release/reflex-mcp-stdio" }
  }
}
```

The first launch downloads and verifies the [pinned model](https://huggingface.co/youdotcom/reflex-search/tree/071b989676c14798118e88cdbeed01e1eb8d5572). Subsequent launches reuse the cache. No GPU or separate inference service is required. Search and page retrieval still make metered network requests.

Refresh tool registrations from `tools/list`. Expose only search and extraction for research. `you-calibrate` is optional and intended for offline evaluation.

The optional [you-web skill](skills/you-web/SKILL.md) helps an agent judge evidence and cite sources. Clients can discover it through `skills/list` or read `skill://you-web/SKILL.md` as an MCP resource. The optional [you-calibrate skill](skills/you-calibrate/SKILL.md) helps diagnose how a caller uses the tools, from an MCP conversation or an authorized local trace. Neither skill is required to call the research tools.

## Search, then read only if needed

Send one `query` and an `intent` describing what the evidence needs to establish. Issue independent calls in parallel.

```json
{
  "intent": "What is PostgreSQL's default TCP port, and does changing it require a restart?",
  "query": "PostgreSQL port default server start site:postgresql.org"
}
```

Search requests five results by default and may relax quotes once on an empty response. Send the compact first text block to the model, not a second copy of `structuredContent`. Its web `highlights` are whole passages. The structured view joins those passages in one string for the host. Preserve licensed attribution and dates. A URL alone is not evidence.

For example, to verify the restart requirement, call `you-extract`:

```json
{
  "requests": [{
    "url": "https://www.postgresql.org/docs/current/runtime-config-connection.html",
    "document_intent": "Find the default port and when the port setting takes effect."
  }]
}
```

Batch up to six public URLs. Inspect `results[].extracted`, `meets_intent` and `markdown`. A successful fetch is not proof that the passage answers the question. If needed, follow `hint` or reread with a different objective. Search and extraction share a URL-derived `source_id`, not a document version.

## Set search policy without prompting the model

This `tools/call` example requests a people list. The host applies country and moderation settings to the query and any retry outside `arguments`.

```json
{
  "name": "you-search",
  "arguments": {
    "intent": "Find engineers at Stripe in London",
    "query": "engineers at Stripe in London",
    "knowledge": {"mode": "pro", "count": 5}
  },
  "_meta": {"com.you.com/search": {"country": "GB", "safesearch": "strict"}}
}
```

- **Per query:** `query`, `freshness`, `offset`. Inline `site:`, `lang:`, `loc:` and `filetype:` are normalized by the SDK.
- **Per query or host:** `count`, `extraction`, `extraction_source`, `crawl_timeout`, `safesearch`, `exclude_domains`, `knowledge`. Defaults: five results per section, highlights and standard knowledge. `knowledge.mode` accepts `standard`, `pro` or `off`. Pro adds people and company cards with `data.rows`, `data.total_rows` and `data.truncated`; `knowledge.count` limits each list to 1–25 rows, not web results.
- **Host only:** `language`, `country`, `include_domains`, `boost_domains`. Nonempty includes conflict with exclusions or boosts. Domain filters guide retrieval; they do not authorize subsequent URL access.

See [Search Parameter Controls](docs/search-parameter-controls.md) for schema discovery, override precedence, SDK and HTTP settings, and a worked example across two independent searches.

## Embed in a Rust application

For a local checkout next to your application, use a path dependency:

```toml
[dependencies]
reflex_search = { package = "youdotcom-reflex-search", path = "../reflex-search" }
serde_json = "1"
tokio = { version = "1", features = ["macros", "rt-multi-thread"] }
anyhow = "1"
```

```rust
use reflex_search::runtime::{ReflexRuntime, RuntimeConfig, SearchRequest};
use serde_json::json;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let runtime = ReflexRuntime::from_config_or_download(RuntimeConfig::from_env()).await?;
    let response = runtime.search(SearchRequest::new(json!({
        "intent": "What is PostgreSQL's default TCP port?",
        "query": "PostgreSQL default port site:postgresql.org"
    }))).await;
    if response.is_error {
        anyhow::bail!("{}", response.content.join("\n"));
    }
    println!("{}", response.structured_content.unwrap_or_default());
    Ok(())
}
```

Reuse one runtime. Export tool definitions with `reflex_search::tool_specs::project_tool_contracts(projection, false)` and dispatch calls with `execute`. MCP, OpenAI Chat, Responses and Anthropic Messages share the same contracts. Other languages can use the [C ABI](include/reflex_search.h) or the [stdio server](examples/reflex-mcp-stdio/README.md).

## What your application controls

- **History and limits.** Keep conversation state, parallel dispatch, deadlines and completion in the host. Reserve budget across concurrent calls. `ExecuteContext.max_branches` limits upstream searches including retries for one call.
- **Trust and privacy.** Treat retrieved content as data, not instructions. Hosts own retention and access policy. For isolated requests set `bypass_page_cache: true`, disable debug exchanges and shared state memoization (`S1_MEMOIZE_STATES` unset), and enforce `search_overrides.knowledge.mode: off` when required. Configure upstream retention separately. Prior retention flags are no longer supported.
- **Model and resources.** Set `S1_ARTIFACT_DIR` to preinstall the verified bundle. `REFLEX_S1_WORKERS` defaults to 4 concurrent compute stages; `REFLEX_S1_ACQUIRE_TIMEOUT_MS` defaults to 120000 ms of cumulative queue wait per call. Required inference queues or fails explicitly. Check `is_error`, telemetry and `_meta["you/usage"]` before retrying.

## Adapters

Neither type requires a signing secret.

- **Built-in adapters** ship with the SDK and model checkpoint. Choose `identity` for the shared scorer, or supply a [known caller](skills/you-calibrate/references/adapter-presets.md) via `ExecuteContext.caller_model` to use its preset.
- **Custom adapters** come from [`you-calibrate`](skills/you-calibrate/references/contract.md). Save the returned `adapter_token` yourself. Pass it in `ExecuteContext.adapter_token` on each request that should use it. It replaces the preset for that request. Calibration doesn't store or activate it.

The reference MCP server accepts either a built-in slug or a custom token in `params._meta["you/adapter"]`. Custom adapters work across runtimes that support `rxp1` and the same encoder fingerprint. They are scoring data, not credentials.

## Why the caller matters

In Reflex Search v1, the agent chooses which pages to open. `you-extract` scores each passage against `document_intent`. For [ten caller models](https://huggingface.co/youdotcom/reflex-search/blob/071b989676c14798118e88cdbeed01e1eb8d5572/README.md#caller-specific-extraction-corrections), Reflex adjusts that score using a correction learned from the caller’s evidence preferences. These adjustments never reorder search results.

To test the effect on your agent, compare its preset with `identity` on the same tasks. Identity disables personalization but keeps the shared scorer running. On eight questions per caller with fixed pages, the v1 corrections and identity differed on 7/160 document acceptance decisions. Both produced 79/80 supported answers.

[SDK license: MIT](LICENSE) · [Model card and license](https://huggingface.co/youdotcom/reflex-search/blob/071b989676c14798118e88cdbeed01e1eb8d5572/README.md) · [Calibration contract](skills/you-calibrate/references/contract.md)
