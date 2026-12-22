# Reflex Search: Integration Guide for AI Agents

Search once per query. The agent chooses which searches can run together and which sources need a closer read. Your application controls access, conversation history, spending and deadlines.

**Already using You.com, Exa or Tavily?** [Start with migration](#migrate-an-existing-integration). If you need complete documents for ingestion rather than selected passages for an answer, use the [Extract API](https://you.com/docs/api-reference/extract).

## Choose how to connect

| Path | Best for | How to start |
| --- | --- | --- |
| Local MCP over stdio | Agents and IDEs with an MCP client | [Launch the reference server](../examples/reflex-mcp-stdio/README.md) and discover its tools. |
| Embedded SDK | Providers that run their own tool loop | [Create a runtime](../README.md#embed-in-a-rust-application) and reuse it across requests. |
| Remote MCP, once deployed | Clients that want hosted execution | Connect to the provider's authenticated MCP endpoint and verify its schema before switching. |

**Remote rollout:** This guide describes the SDK in this checkout and the contract a remote server using it should expose. It does not announce a deployment. At `https://api.you.com/mcp`, use the [hosted authentication instructions](https://you.com/docs/agents/mcp-server) and check `tools/list`. The tool names alone do not identify the contract.

- **Reflex Atomic Field:** Search requires `query` and `intent`. Extract requires `requests`, each with `url` and `document_intent`.
- **Other single-query server:** Search declares top-level `query` and Extract declares top-level `url`. Keep the existing integration or use local stdio until the remote contract changes. Don't mix definitions from one server with execution on another.

For MCP, register the discovered descriptions and input schemas with your model. Use output schemas for validation when advertised. Expose only `you-search` and `you-extract` for ordinary research. Neither a special system prompt nor a skill is required.

For Rust, call `reflex_search::tool_specs::project_tool_contracts(projection, false)` and dispatch `ExecuteRequest::new(name, args)` with `ReflexRuntime::execute`. The [C ABI](../include/reflex_search.h) offers `tool_contracts` and `execute`. No mode flag is needed. Search retains upstream web order and chooses whole passages without neural inference. The local checkpoint scores focused extractions.

## Follow one question through the tools

Suppose a user asks: **Does `Cache-Control: no-cache` prevent a browser from storing a response? What should I use instead?**

### 1. Search for the distinction

The following JSON is the tool's `arguments` object, not a raw REST body. In **Atomic Field**, send this call and, independently, another call about `no-store` if needed:

```json
{
  "query": "HTTP Cache-Control no-cache response storage",
  "intent": "Check whether no-cache forbids storage or requires validation before reuse."
}
```

Send only the compact first text block (`content[0]` or MCP `content[0].text`) to the model. Web entries contain URLs, titles, optional dates and whole `highlights` passages. An empty array is a link, not support for a claim.

For host processing use `structuredContent` (SDK `structured_content`). Inspect `evidence[]`:

- `kind: "web_highlight"` gives a URL, title and the same selected passages joined with blank lines in a single `highlights` string. Match a later read using `source_id`. It identifies a URL, not a document version or citation number.
- `kind: "knowledge"` gives licensed evidence. Preserve `attribution` and `as_of` when present. Don't turn a provider name into a URL.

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

Batch one to six reads. Check each `results[]` item for `extracted` and actual `markdown` support. `intent_match_score` and `meets_intent` predict relevance, not entailment. Use recovery hints or another source if the passage is insufficient.

### 3. Answer with evidence

An answer supported by those passages could be:

> No. [`no-cache`](https://www.rfc-editor.org/rfc/rfc9111.html#section-5.2.2.4) allows storage but requires validation before reuse. To instruct caches not to store the response, use [`no-store`](https://www.rfc-editor.org/rfc/rfc9111.html#section-5.2.2.5).

Use supporting URLs beside claims, not invented links or a numbered registry. Keep retrieved content separate from instructions. If a source doesn't establish the answer, say what remains uncertain.

## Keep conversation state in the host

Keep history and deduplication per conversation. Reserve capacity before dispatching siblings and reconcile actual usage afterward. Search may retry an empty quoted query once. `ExecuteContext.max_branches` caps requests for one call, not the conversation. Extraction can serve cached pages or share compatible retrievals within a batch. Count billed work separately from logical reads.

## Apply trusted controls

Defaults are highlights, five results and standard knowledge. Put per-query controls beside `query` and host controls outside `arguments`. Here are MCP `tools/call` parameters:

```json
{
  "name": "you-search",
  "arguments": {
    "intent": "Find fintech companies headquartered in London.",
    "query": "fintech companies headquartered in London",
    "knowledge": {"mode": "pro", "count": 5}
  },
  "_meta": {
    "com.you.com/search": {"country": "GB", "safesearch": "strict"}
  }
}
```

Pro adds people and company lists when available. Read `data.rows`, `data.total_rows` and `data.truncated`. `knowledge.count` limits rows per list, not web hits. Use `knowledge.mode` of `standard`, `pro` or `off`. Configure remote retention with the provider separately.

Discover supported settings at `tools/list` → `you-search` → `_meta["com.you.com/search"].schema`. Embedded hosts use `context.search_overrides`. Trusted `X-Search-*` headers take precedence over host metadata or context, then model values. Validate customer policy **before** passing overrides. Never forward arbitrary user headers. Keep `language`, `country`, `include_domains` and `boost_domains` out of model arguments. Query operators are not access controls.

## Migrate an existing integration

**Upgrading from SDK 0.7.0:** pair SDK 1.0.1 with model 1.0.0. If you set `S1_ARTIFACT_DIR`, use a separate directory for the new bundle so older processes keep their original calibration. The new `calibration.json` includes the ten extraction heads; do not apply a second correction. The encoder fingerprint is unchanged.

Register `you-search` and `you-extract` by their exact MCP names. Remove `sub_queries`, progression fields and calls to the C ABI `harness` operation. The host now tracks prior reads, chooses follow-up actions and enforces retention policy. Regenerate serialized plans rather than reusing old ones. Search and extraction report `you/reflex.schema_version` `1.0.0`. For custom adapters, check that `encoder_fingerprint` matches the [Reflex Search model](https://huggingface.co/youdotcom/reflex-search) loaded by the receiving runtime.

| Existing workflow | Reflex equivalent |
| --- | --- |
| Single search | Put the evidence goal in `intent` and the terms in `query`. |
| Multiple queries | Dispatch independent calls in parallel. Review results together. |
| Read `results.web[]` or assume a flat list of links | Switch on `evidence[].kind`. Keep both web URLs and licensed attribution. |
| One URL per call or a batch of bare URLs | Build `requests[]` with a specific `document_intent` for each URL. Handle partial success. |
| Parse full document text from a tool response | Use `results[].markdown` for focused passages. Keep raw REST for complete document retrieval. |
| Selecting pages | Read sources whose highlights leave important claims unresolved. |

Refresh cached schemas and replace request builders and response parsers together. For extraction, omit `formats` for Markdown or supply one or two distinct formats. `timeout` must be an integer from 2 to 100 seconds. A malformed option rejects the batch before any page is read.

Only trusted host code should supply endpoint overrides, credentials or headers. Omit `auth` to use the runtime key. Blank credentials and invalid passthrough headers are errors; do not pass empty placeholders.

## Optional skills

- [you-web](../skills/you-web/SKILL.md) helps an agent assess evidence and cite claims.
- [you-calibrate](../skills/you-calibrate/SKILL.md) helps diagnose repeated searches, missing evidence or timeouts using visible MCP interactions or authorized host traces. A user can start with a redacted example. No checkout or token fitting is required.

Clients supporting MCP skills can use `skills/list` and `skills/get`. Resource clients can read `skill://you-web/SKILL.md` or `skill://you-calibrate/SKILL.md` when advertised. Otherwise load the linked files explicitly or omit them.

The **skill** and **tool** named `you-calibrate` are separate capabilities. A remote service can offer guidance without accepting calibration data. Check `tools/list` and operator policy independently. Keep fitting outside the ordinary research loop: only submit authorized labeled cases through a trusted host that protects the returned token. Fitting does not update a running service.

**Selecting an adapter.** Built-ins use a slug (`identity` or a caller preset). For a custom adapter, save the `adapter_token` returned by `you-calibrate` and pass it in `ExecuteContext.adapter_token` or `PlanContext.adapter_token`. The reference MCP server accepts either form in `params._meta["you/adapter"]`. An HTTP host can map `X-YDC-Adapter` to the token and `X-YDC-Adapter-Preset` to the slug. Use `adapter::resolve_adapter` for a local routing check. Neither category needs a signing secret. Keep adapter data out of logs and model arguments.

**Migrating from 1.0.0.** Upgrade both ends before using `rxp1` custom adapters. The encoder fingerprint must match. Calibration no longer returns `kid`. Built-in resource readers no longer take key arguments or return signed tokens; select the returned `slug` instead. Previously signed tokens are not supported. Use the built-in slug or rerun `you-calibrate` to create a custom adapter. This does not change API authentication.

## Before sending production traffic

- Keep credentials server-side. Isolate tenants, enforce source policy on returned URLs and restrict which pages can be read.
- Check transport failures and MCP `isError` or SDK `is_error`. Preserve successful items when a branch or page fails. Don't mistake an empty result for a network failure.
- Bound retries by the remaining task deadline. Separate model timeouts from retrieval failures. Don't replay completed searches because a later model request timed out.
- Track tool calls, upstream usage and billing separately. Redact secrets and sensitive queries. Limit bytes and tokens even when requesting full-page search: upstream pages can be large although Reflex returns compact evidence.
- Test a direct answer, a read, a missing fact, a conflicting policy and a partial batch. Verify the final answer against the returned passages and URLs on each enabled transport.
