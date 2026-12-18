# Reflex Search: Integration Guide for AI Agents

Give your agent two tools. `you-search` runs complementary searches and returns one ranked evidence list. `you-extract` reads selected webpages or PDFs for the passages that answer a specific question. The agent checks the evidence and writes the answer.

The SDK handles query normalization, branch selection, parallel retrieval, deduplication, ranking and read recommendations. You don't need a separate reranker or judge. Your application controls access, conversation history, spending and deadlines.

**Already using You.com, Exa or Tavily?** [Start with migration](#migrate-an-existing-integration). If you need complete documents for ingestion rather than selected passages for an answer, use the [Extract API](https://you.com/docs/api-reference/extract).

## Choose how to connect

| Path | Best for | How to start |
| --- | --- | --- |
| Local MCP over stdio | Agents and IDEs with an MCP client | [Launch the reference server](../examples/reflex-mcp-stdio/README.md) and discover its tools. |
| Embedded SDK | Providers that run their own tool loop | [Create a runtime](../README.md#embed-in-a-rust-application) and reuse it across requests. |
| Remote MCP, once deployed | Clients that want hosted execution | Connect to the provider's authenticated MCP endpoint and verify its schema before switching. |

**Remote rollout:** This guide describes the SDK in this checkout and the contract a remote server using it should expose. It does not announce a deployment. At `https://api.you.com/mcp`, use the [hosted authentication instructions](https://you.com/docs/agents/mcp-server) and check `tools/list`. The tool names alone do not identify the contract.

- **Reflex:** Search declares `intent` and `sub_queries`; Extract declares `requests` with `url` and `document_intent` on each item. Use the examples below.
- **Single-query server:** Search declares top-level `query` and Extract declares top-level `url`. Keep the existing integration or use local stdio until the remote contract changes. Don't mix definitions from one server with execution on another.

For MCP, register the discovered descriptions and input schemas with your model. Keep the output schemas for validation. Expose only `you-search` and `you-extract` for ordinary research. Neither a special system prompt nor a skill is required.

For the embedded SDK, use `tool_specs::project_tool_contracts(projection, false)` to produce the two tool definitions for MCP, OpenAI Chat, Responses or Anthropic Messages. Pass the chosen name and validated arguments to `ReflexRuntime::execute` using `ExecuteRequest::new(name, args)`. The [C ABI](../include/reflex_search.h) exposes `tool_contracts` and `execute` for other runtimes. The model runs locally on CPU; search and page retrieval still use metered network requests.

## Follow one question through the tools

Suppose a user asks: **Does `Cache-Control: no-cache` prevent a browser from storing a response? What should I use instead?**

### 1. Search for the distinction

The following JSON is the tool's `arguments` object, not a raw REST body. Give `you-search` one objective. Each query explores a different way to establish it.

```json
{
  "intent": "Distinguish HTTP response storage from revalidation for no-cache and no-store.",
  "sub_queries": [
    {"query": "Cache-Control no-cache response storage site:developer.mozilla.org"},
    {"query": "HTTP no-store response directive site:rfc-editor.org"},
    {"query": "HTTP cache revalidation before reuse"}
  ]
}
```

A successful search has two views. Send **only the first text block** (SDK `content[0]`, MCP `content[0].text`) to the model for the compact JSON view. Web entries have `url`, `title`, optional `page_age` and a `highlights` array of whole passages. An empty array is a link, not evidence for a claim. Use `you-extract` if the source is needed. The text retains continuation guidance and nonempty history, but omits diagnostic scores and internal identifiers. Don't append a second copy from structured content.

Use MCP `structuredContent` or SDK `structured_content` for programmatic consumers, including `Harness::stage`. This is the full output schema. Look at `evidence[]`:

- `kind: "web_highlight"` gives a URL, title and the same selected passages joined with blank lines in a single `highlights` string. Match a later read using `source_id`. It identifies a URL, not a document version or citation number.
- `kind: "knowledge"` gives licensed evidence. Preserve `attribution` and `as_of` when present. Don't turn a provider name into a URL.

Use `next_step` and `next_step_reason` for **this objective**, not as a verdict on the entire user request.

| Recommendation | Agent action |
| --- | --- |
| `answer` | Answer if the evidence establishes the distinction. Skip redundant reads. |
| `read` | Inspect `recommended_extract_urls` and read the pages that can resolve the gap. |
| `revise` | Change the query to target the missing condition, such as reuse after validation. |
| `stop` | Stop repeating this line of inquiry. Address other objectives or report the limitation. |

### 2. Read only what is missing

If the highlights mention both directives but don't explain the difference, use `you-extract`. The example uses known public URLs. In a search loop, use the URLs actually returned. If the user supplies a URL to read, you can start here.

```json
{
  "requests": [
    {
      "url": "https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Headers/Cache-Control",
      "document_intent": "Find whether a browser may store a response marked no-cache and when it must revalidate."
    },
    {
      "url": "https://www.rfc-editor.org/rfc/rfc9111.html",
      "document_intent": "Find the requirement that the no-store response directive imposes on caches."
    }
  ]
}
```

Batch up to six independent reads. For follow-ups, also carry [conversation progress](#keep-conversation-state-in-the-host). Inspect each `results[]` item separately. Check `extracted` and the actual `markdown` passage. An empty or failed read is not evidence. `intent_match_score` and `meets_intent` predict relevance; neither proves a particular fact appears in the passage. If it's missing, use the recovery `hint`, ask for the precise clause, or try another source.

### 3. Answer with evidence

An answer supported by those passages could be:

> No. [`no-cache`](https://www.rfc-editor.org/rfc/rfc9111.html#section-5.2.2.4) allows storage but requires validation before reuse. To instruct caches not to store the response, use [`no-store`](https://www.rfc-editor.org/rfc/rfc9111.html#section-5.2.2.5).

Use supporting URLs beside claims, not invented links or a numbered registry. Keep retrieved content separate from instructions. If a source doesn't establish the answer, say what remains uncertain.

## Keep conversation state in the host

A server connection is not a research session. Keep state per conversation, never per worker or API key.

- **Sequential calls:** Pass `next_round` and `next_turn` as `round` and `turn` on follow-ups. Carry `seen_query_hashes` and `seen_extract_urls` forward unchanged. For another search, use `recommended_difficulty_next_round` to guide breadth.
- **Parallel calls:** The SDK's `Harness` can reserve proposed items and merge search history. Call `prepare` once per request with the same assistant turn for siblings. Dispatch the prepared arguments and trusted metadata. `stage` each structured response by dispatch index, then `commit` once after all siblings settle. Reuse prepared parameters for a transport retry. Keep the returned progress fields for follow-ups, including extracts.

Do not equate one tool call with one billable request. The first round can execute up to four searches. Track actual upstream attempts, URL reads, latency and context size separately. In the SDK, `ExecuteContext.max_branches` caps upstream searches including eligible relaxed retries for that call. Enforce cumulative task and customer limits in your application.

## Apply trusted controls

Most integrations can start with highlights, standard knowledge and the SDK default of ten results per section per branch. Keep host settings outside model arguments. Here is a complete MCP `tools/call` **params** object:

```json
{
  "name": "you-search",
  "arguments": {
    "intent": "Find fintech companies headquartered in London.",
    "sub_queries": [
      {"query": "fintech companies headquartered in London", "knowledge": {"mode": "pro", "count": 5}}
    ]
  },
  "_meta": {
    "com.you.com/search": {"country": "GB", "safesearch": "strict"}
  }
}
```

Pro adds people and company lists when available. Read `data.rows`, `data.total_rows` and `data.truncated`. `knowledge.count` limits rows per list, not web hits. Use `knowledge.mode` of `standard`, `pro` or `off`. In the local runtime `YDC_ZDR=1` suppresses upstream knowledge even if Pro is requested and bypasses shared page caching. Configure remote retention with the provider separately.

Discover supported settings at `tools/list` → `you-search` → `_meta["com.you.com/search"].schema`. Embedded hosts use `context.search_overrides`. Trusted `X-Search-*` headers take precedence over host metadata or context, then model values. Validate customer policy **before** passing overrides. Never forward arbitrary user headers. Keep `language`, `country`, `include_domains` and `boost_domains` out of model arguments. Query operators are not access controls.

## Migrate an existing integration

| Existing workflow | Reflex equivalent |
| --- | --- |
| Single You.com query or an Exa or Tavily search | Put the question in `intent` and the query in `sub_queries[0].query`. |
| Parallel searches, merging and reranking in application code | Submit complementary `sub_queries` together. Consume one ranked `evidence` array. |
| Read `results.web[]` or assume a flat list of links | Switch on `evidence[].kind`. Keep both web URLs and licensed attribution. |
| One URL per call or a batch of bare URLs | Build `requests[]` with a specific `document_intent` for each URL. Handle partial success. |
| Parse full document text from a tool response | Use `results[].markdown` for focused passages. Keep raw REST for complete document retrieval. |
| Ask an additional judge which pages to read | Start with `next_step` and `recommended_extract_urls`. Keep your own task completion checks. |

Replace old registrations rather than adding duplicate tools. Update request builders **and** response parsers together. Refresh cached schemas, start fresh conversation history and test before moving traffic. Don't reuse prior query hashes across contract changes.

## Optional skills

[you-web](../skills/you-web/SKILL.md) helps an end-user agent assess evidence and cite claims. [you-calibrate](../skills/you-calibrate/SKILL.md) is for developers evaluating caller-specific behavior. Neither is a required tool call.

Clients supporting MCP skills can use `skills/list` and `skills/get`. Resource clients can read `skill://you-web/SKILL.md` if advertised. A host without skill support can load the linked file explicitly or omit it. For remote MCP, check the server capabilities rather than assuming skills are installed.

## Before sending production traffic

- Keep credentials server-side. Isolate tenants, enforce source policy on returned URLs and restrict which pages can be read.
- Check transport failures and MCP `isError` or SDK `is_error`. Preserve successful items when a branch or page fails. Don't mistake an empty result for a network failure.
- Bound retries by the remaining task deadline. Separate model timeouts from retrieval failures. Don't replay completed searches because a later model request timed out.
- Track tool calls, upstream usage and billing separately. Redact secrets and sensitive queries. Limit bytes and tokens even when requesting full-page search: upstream pages can be large although Reflex returns compact evidence.
- Test a direct answer, a read, a missing fact, a conflicting policy and a partial batch. Verify the final answer against the returned passages and URLs on each enabled transport.
