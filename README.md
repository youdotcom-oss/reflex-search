# Reflex Search

Give your agent two tools. **`you-search`** selects whole passages from one query, preserving upstream web order. **`you-extract`** reads a webpage or PDF for specific evidence using the [local CPU model](https://huggingface.co/youdotcom/reflex-search). You.com handles retrieval. The agent plans parallel searches, chooses what to read and writes the answer.

**One encoder can serve different callers.** Tell Reflex which language model is using the tools, and it can adjust how it scores extracted evidence for that model. No extra LLM call or per-user history is required. [Why the caller matters](#why-the-caller-matters).

**SDK 1.0.0 pairs with model 1.0.0.** The Atomic Field contract replaces the multi-query and continuation interfaces from 0.7.0. See the [migration guide](docs/integration-guide.md#migrate-an-existing-integration) before switching. For unmodified responses use the [You.com APIs](https://you.com/docs).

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

The first launch downloads and verifies the [pinned model](https://huggingface.co/youdotcom/reflex-search/tree/86add6fd853b07e88341bd77e3ab39b6c8d0049d). Subsequent launches reuse the cache. No GPU or separate inference service is required. Search and page retrieval still make metered network requests.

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

## What your application still owns

- **History and limits.** Keep conversation state, parallel dispatch, deadlines and completion in the host. Reserve budget across concurrent calls. `ExecuteContext.max_branches` limits upstream searches including retries for one call.
- **Trust and privacy.** Treat retrieved content as data, not instructions. Hosts own retention and access policy. For isolated requests set `bypass_page_cache: true`, disable debug exchanges and shared state memoization (`S1_MEMOIZE_STATES` unset), and enforce `search_overrides.knowledge.mode: off` when required. Configure upstream retention separately. Prior retention flags are no longer supported.
- **Model and resources.** Set `S1_ARTIFACT_DIR` to preinstall the verified bundle. `REFLEX_S1_WORKERS` defaults to 4 concurrent compute stages; `REFLEX_S1_ACQUIRE_TIMEOUT_MS` defaults to 120000 ms of cumulative queue wait per call. Required inference queues or fails explicitly. Check `is_error`, telemetry and `_meta["you/usage"]` before retrying.
- **Built-in caller defaults.** Supply `ExecuteContext.caller_model` or trusted MCP `_meta["you/adapter"]` for a [known caller](skills/you-calibrate/references/adapter-presets.md). The SDK applies its extraction preset automatically with the pinned model. No flag, token or fitting step is required. Unknown callers and `identity` use the shared model. To test a new correction for one caller, follow the [calibration contract](skills/you-calibrate/references/contract.md).

## Why the caller matters

Kimi K3 and Kimi K3.1 Pro each passed 28 of 36 tasks with personalization off. A learned correction to the decision to open a page brought K3 to 31 passes but dropped K3.1 Pro to 26. Adding a contrastive weight-space programming (WSP) edit brought K3.1 Pro to 33. We kept different defaults for the two callers.

That was part of a Daytona study with the shared D0 model frozen. We tested 52 adapters across 13 callers: policy thresholds, learned corrections, corrections with WSP, and policies combined with learned corrections. Across 471 comparable caller–task pairs, the best single adapter family produced 347 passes versus 340 for `identity`. **Selecting a family per caller produced 370/471 passes (78.56% vs. 72.19%).** Eleven callers improved and two tied. We selected and scored those defaults on the same tasks, so the 6.37-point gain is a discovery result, not a v1 performance estimate.

**What runs in v1?** Atomic uses the same D0 model. Search keeps upstream order instead of predicting which URLs to open. Extraction applies relevant policy thresholds and, for [ten caller models](https://huggingface.co/youdotcom/reflex-search/blob/86add6fd853b07e88341bd77e3ab39b6c8d0049d/README.md#caller-specific-extraction-corrections), a learned correction to the passage score. Set `identity` to keep the shared scorer and switch off personalization.

We tested Atomic against that control twice:

- **Live web, four callers:** the earlier presets produced 805/1,200 evidence-supported passes vs. 787/1,200 for identity. The +1.5-point difference was inconclusive (95% paired interval −1.2 to +4.1).
- **Fixed pages, ten callers:** with the v1 extraction corrections, 7/160 document acceptance decisions differed from identity. Both settings produced 79/80 supported answers. The previous defaults also scored 79/80.

## Evaluation

We tested standalone Reflex MCP in the **Pi CLI**, which exposes tools directly, and **OpenBot’s Pi client**, which discovers tools on demand. These tests compare complete agent systems, not the encoder alone.

**Skill usage:** Neither Pi nor OpenBot used the optional [you-web skill](skills/you-web/SKILL.md) in these evaluations. The agents used the MCP tool descriptions without the skill’s additional guidance.

### Across 19 caller models

In a separate Daytona test, 19 models answered 12 numeric lookup questions in both hosts, three times per system at temperature zero. **Every caller used fewer input tokens with Reflex than with the earlier hosted MCP.** Across 1,327 matched attempts where both delivered, input fell from 94.02M to 56.88M tokens (−39.5%, including cache hits). Median time across delivered sessions was 14.47s vs. 12.57s for hosted MCP.

| Correct attempts | Reflex | Earlier hosted MCP | Managed `web_auto` |
| --- | ---: | ---: | ---: |
| Pi (684) | 640 | 642 | 634 |
| OpenBot (684) | 653 | 651 | 630 |
| Both (1,368) | 1,293 | 1,293 | 1,264 |

Reflex and `web_auto` each solved 450/456 caller–host–question combinations at least once in three tries. This test compared whole systems, not adapters against identity.

### Assistant mix

On 54 everyday tasks, Reflex passed **312 of 324 attempts** versus **307** for managed `web_auto`, using **30.2% fewer caller input tokens** and **22.7% fewer completion tokens**. Pi tied at 155 passes each. OpenBot accounted for the five additional passes (157 vs. 152).

The full mix adds 15 deep-research questions to those 54 tasks (6 personal, 33 synthetic and 15 light searches). We used DeepSeek V4.1 Flash with deployment defaults and three attempts per question per host and system. Mean scores include partial credit:

| Host | Everyday: Reflex | Everyday: `web_auto` | Full mix: Reflex | Full mix: `web_auto` |
| --- | ---: | ---: | ---: | ---: |
| Pi | 95.11% | 95.39% | 84.71% | 87.57% |
| OpenBot | 95.64% | 93.83% | 87.31% | 86.14% |
| Both | 95.37% | 94.61% | 86.01% | 86.86% |

Neither the everyday lead nor the full-mix deficit was conclusive. On the full mix, Reflex used 22.9% fewer input tokens. Median delivery was slower (5.53 vs. 4.10 seconds), but the 90th percentile was faster (45.81 vs. 72.77 seconds). Managed search scored higher on all three deep-research benchmarks: DRACO, Finance Agent and MedBrowseComp.

See the [model card](https://huggingface.co/youdotcom/reflex-search/blob/86add6fd853b07e88341bd77e3ab39b6c8d0049d/README.md#evaluation-and-limitations) for paired intervals, methods and limitations.

[SDK license: MIT](LICENSE) · [Model card and license](https://huggingface.co/youdotcom/reflex-search/blob/86add6fd853b07e88341bd77e3ab39b6c8d0049d/README.md) · [Calibration contract](skills/you-calibrate/references/contract.md)
