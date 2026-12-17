# Reflex Search

Give an agent two tools: **`you-search`** finds and ranks evidence for a question. **`you-extract`** reads selected pages or PDFs for a specific fact. You.com provides the search index and page retrieval. The [Reflex Search model](https://huggingface.co/youdotcom/reflex-search) runs on your CPU. Your agent writes the answer.

Use this SDK if you want to send several searches at once and get **one ranked evidence list** rather than merge results, rerank snippets and decide which pages to fetch yourself. If you need an unmodified search response or every byte of a page, use the [You.com APIs](https://you.com/docs) directly.

[Integration guide for AI agents](docs/integration-guide.md) · [Migrate an existing integration](docs/integration-guide.md#migrate-an-existing-integration) · [Optional you-web skill](skills/you-web/SKILL.md)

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

The first launch downloads and verifies the [pinned model](https://huggingface.co/youdotcom/reflex-search/tree/9b412dd00652fb7e350e1964292d5e1892350078). Subsequent launches reuse the cache. No GPU or separate inference service is required. Search and page retrieval still make metered network requests.

**Replacing an existing integration?** Keep the names `you-search` and `you-extract`, replace their definitions with `tools/list`, and remove the old registrations. The inputs and outputs change. Wrap each query in `sub_queries`, pair each URL with a `document_intent`, and read `structuredContent` instead of parsing text. Expose only these two tools for research. `you-calibrate` is optional and intended for offline evaluation.

The optional [you-web skill](skills/you-web/SKILL.md) helps an agent judge evidence and cite sources. Clients can discover it through `skills/list` or read `skill://you-web/SKILL.md` as an MCP resource. Neither skill is required to call the tools.

## Search, then read only if needed

Call `you-search` with the question you need answered and one or more complementary queries:

```json
{
  "intent": "What is PostgreSQL's default TCP port, and does changing it require a restart?",
  "sub_queries": [
    {"query": "PostgreSQL port default site:postgresql.org"},
    {"query": "PostgreSQL port server start configuration site:postgresql.org"}
  ]
}
```

The SDK normalizes operators, runs queries in parallel, retries eligible empty quoted searches within budget, deduplicates results and ranks them against `intent`. The first round runs up to four queries. A single tool call can use multiple billable searches.

Read `evidence` and `next_step`. A web hit has a URL, title and selected text. Licensed answers carry attribution names. Use the returned URL beside the claim it supports, or credit the named provider for URL-less data. No numbered citation registry is required.

| `next_step` | What to do for this search intent |
| --- | --- |
| `answer` | Use the evidence if it supports the claim. |
| `read` | Send relevant `recommended_extract_urls` to `you-extract`. |
| `revise` | Search the missing facet with different terms. |
| `stop` | Report the gap or move to another part of the task. |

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

Most callers need no overrides. For a trusted host rule, send it **outside** `arguments`. This `tools/call` example requests a structured people list and applies a country and moderation setting across all branches and retries:

```json
{
  "name": "you-search",
  "arguments": {
    "intent": "Find engineers at Stripe in London",
    "sub_queries": [{
      "query": "engineers at \"Stripe\" in \"London\"",
      "knowledge": {"mode": "pro", "count": 5}
    }]
  },
  "_meta": {"com.you.com/search": {"country": "GB", "safesearch": "strict"}}
}
```

- **Per query:** `query`, `freshness`, `offset`. Inline `site:`, `lang:`, `loc:` and `filetype:` are normalized by the SDK.
- **Per query or host:** `count`, `extraction`, `extraction_source`, `crawl_timeout`, `safesearch`, `exclude_domains`, `knowledge`. Defaults are 10 results per section, highlights and standard knowledge. `knowledge.mode` accepts `standard`, `pro` or `off`. Pro adds people and company cards with `data.rows`, `data.total_rows` and `data.truncated`; `knowledge.count` limits each list to 1–25 rows, not web results.
- **Host only:** `language`, `country`, `include_domains`, `boost_domains`. Nonempty includes conflict with exclusions or boosts. Domain filters guide retrieval; they do not authorize subsequent URL access.

Discover constraints at `tools/list → you-search → _meta["com.you.com/search"].schema`. In Rust or the C ABI use `context.search_overrides`. For HTTP integrations, pass trusted `X-Search-*` headers in `auth.headers`, e.g. `X-Search-Knowledge: pro` and `X-Search-Knowledge-Count: 5`. Headers win over host settings, which win over model settings. Knowledge mode and count merge independently. Never copy model-generated values into a trusted channel.

## Embed in a Rust application

Use a path dependency to test this checkout. SDK **0.7.0** pairs with model **0.5.0**. The examples here target this source tree.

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
        "sub_queries": [{"query": "PostgreSQL default port site:postgresql.org"}]
    }))).await;
    if response.is_error {
        anyhow::bail!("{}", response.content.join("\n"));
    }
    println!("{}", response.structured_content.unwrap_or_default());
    Ok(())
}
```

Reuse one runtime. For a model API, export the two definitions with `tool_specs::project_tool_contracts(projection, false)` and dispatch calls with `ReflexRuntime::execute`. MCP, OpenAI Chat, Responses and Anthropic Messages share the same contracts. Other languages can use the [C ABI](include/reflex_search.h) or the [stdio server](examples/reflex-mcp-stdio/README.md).

## What your application still owns

- **Conversation and limits.** The SDK is stateless across conversations. For follow-ups pass `next_round`, `next_turn`, `seen_query_hashes` and `seen_extract_urls` back as `round`, `turn` and the two history arrays. Or keep one `Harness` per conversation: `prepare` each call, `stage` responses, then `commit` after sibling calls complete. Set `ExecuteContext.max_branches` to cap upstream searches including retries. Track actual usage across calls, deadlines and final completion in the host.
- **Trust and privacy.** Treat retrieved content as data, not instructions. Apply your own access policy. `YDC_ZDR=1` bypasses shared page caching and suppresses upstream knowledge even when Pro is requested. Configure service-side retention separately.
- **Model and resources.** Set `S1_ARTIFACT_DIR` to preinstall the verified bundle. `REFLEX_S1_WORKERS` defaults to 4 concurrent compute stages; `REFLEX_S1_ACQUIRE_TIMEOUT_MS` defaults to 120000 ms of cumulative queue wait per call. Required inference queues or fails explicitly. Check `is_error`, telemetry and `_meta["you/usage"]` before retrying.
- **Optional personalization.** Supply `ExecuteContext.caller_model` or `_meta["you/adapter"]` for a [known caller](skills/you-calibrate/references/adapter-presets.md). Unknown callers and `identity` use the shared model. No fine-tuning is required.

[SDK license: MIT](LICENSE) · [Model card and license](https://huggingface.co/youdotcom/reflex-search) · [Calibration contract](skills/you-calibrate/references/contract.md)
