# MCP tool input and output schemas

These are the Reflex Search SDK's MCP tools, not the upstream REST request and response shapes. The reference stdio server and HTTP servers that expose this SDK's canonical tool definitions use the same schemas. Validate against the definitions advertised by the server you're calling.

**Get the exact JSON Schemas from `tools/list`.** For each tool, register its `description` and `inputSchema` with the model. Use its `outputSchema` to validate successful `structuredContent`, not the text projection or the entire MCP response. A Rust server can get these same definitions without a running server via [`project_tool_contracts(ToolProjection::Mcp, false)`](../src/tool_specs.rs). The field tables below explain how to use those schemas; the server's advertised schemas and SDK validation govern actual calls.

## The MCP envelope

- **Input:** Send `name` and `arguments` in `tools/call` parameters. Keep credentials, tenant policy, and adapter selection out of model arguments. The [search override reference](search-parameter-controls.md) explains the `params._meta` host channel.
- **Model view:** Use the text blocks in `content`. The first block is a JSON string; search can append a separate zero-result recovery message. Search text is compact: web `highlights` are an array of whole passages, and host bookkeeping fields are omitted. Extraction text is the serialized structured payload. Don't also append `structuredContent` to the model prompt.
- **Host view:** Use `structuredContent` for processing, and `_meta["you/usage"]` for usage. The `billed` field, when present, is upstream-reported usage, not a count inferred from returned items. A failed call may still have usage. Missing billing metadata does not mean free.
- **Errors:** Distinguish transport/protocol errors from `isError: true` tool results, which may have only error text and any available usage. A valid empty search is not an error. An extraction batch may succeed as a tool call while individual items fail.

## `you-search`

Use it to find candidate sources for one evidence need. Example `tools/call` parameters:

```json
{
  "name": "you-search",
  "arguments": {
    "query": "HTTP Cache-Control no-cache response storage",
    "intent": "Check whether no-cache forbids storage or requires validation before reuse."
  }
}
```

### Input (`arguments`)

| Field | Type | Meaning |
| --- | --- | --- |
| `query` | string, required | Search terms for one query. Nonblank, at most 50 words and 400 characters after operator normalization. |
| `intent` | string, required | What the evidence should establish. Use a specific fact or distinction, not a restatement of the query. |
| `freshness` | string, optional | `day`, `week`, `month`, `year`, or `YYYY-MM-DDtoYYYY-MM-DD`. |
| `offset` | integer, optional | Page offset, 0–9. |
| `count`, `extraction`, `extraction_source`, `knowledge`, `safesearch`, `crawl_timeout`, `exclude_domains` | optional | Per-query retrieval controls. See [types, defaults and precedence](search-parameter-controls.md#choose-who-controls-each-field). |

One call is one logical query, not a batch. For independent facts, entities, or comparisons, issue complementary search calls in parallel within the same turn.

### Output (`structuredContent`)

`intent` (string) and `evidence` (array) are always present on success. Optional fields are `warnings` (strings), `zero_result_guidance` (string), `adapter_applied` (slug or `custom`), and `adapter_stale` (boolean). Adapter fields describe selection, not neural inference during search.

| `evidence[].kind` | Required fields besides `kind` | Optional fields |
| --- | --- | --- |
| `web_highlight` (web or news) | `source_id`, `url`, `domain`, `title`, `highlights`, `matched_query` (all strings) | `page_age` (upstream publication or crawl timestamp, string) |
| `knowledge` (licensed) | `title`, `description`, `matched_query` (strings); `attribution` (array of strings) | `type`, `as_of` (strings); `data` (list object with `rows` as provider-defined objects, `total_rows` as an integer, and `truncated` as a boolean) |

Example successful `structuredContent` (illustrative):

```json
{
  "intent": "Check whether no-cache forbids storage or requires validation before reuse.",
  "evidence": [
    {
      "kind": "web_highlight",
      "source_id": "example-source-id",
      "url": "https://www.rfc-editor.org/rfc/rfc9111.html",
      "domain": "rfc-editor.org",
      "title": "RFC 9111: HTTP Caching",
      "highlights": "The no-cache response directive indicates that the response MUST NOT be used to satisfy any other request without forwarding it for validation […]",
      "matched_query": "HTTP Cache-Control no-cache response storage"
    }
  ]
}
```

- `highlights` in the structured view joins selected passages with blank lines. Empty highlights identify a source link, not evidence. Match later reads by URL-derived `source_id`; it is not a document version or citation number. `matched_query` can reflect the executed relaxed query.
- Keep licensed `attribution` and `as_of` when present. Pro people/company cards carry rows when available; use `total_rows` and `truncated` rather than assuming you have the full list.
- A valid empty upstream result can trigger one relaxed retry for a quoted query, budget permitting. An upstream `results` object with no `web`, `news`, or `knowledge` array, or with a recognized member of the wrong type, is malformed and doesn't trigger that retry. If the successful tool output has `evidence: []`, follow `zero_result_guidance` instead of blindly repeating the call.

## `you-extract`

Use it to verify a missing detail on a webpage or PDF, or start here if the user already supplied the URL. Example `tools/call` parameters:

```json
{
  "name": "you-extract",
  "arguments": {
    "requests": [
      {
        "url": "https://www.rfc-editor.org/rfc/rfc9111.html",
        "document_intent": "Find the response directive that prohibits caches from storing a response."
      }
    ]
  }
}
```

### Input (`arguments`)

`requests` is required and contains **1–6** items. Each item has:

| Field | Type | Meaning |
| --- | --- | --- |
| `url` | string, required | Public HTTP(S) webpage or PDF URL. |
| `document_intent` | string, required | The evidence to locate on that page (at least two characters). |
| `formats` | array of strings, optional | One or two distinct values from `markdown`, `html`. Defaults to `["markdown"]`; keep Markdown for evidence scoring. |
| `extraction_source` | string, optional | `blend` (default: cached content, crawl on miss), `cache` (cached content only), or `fetch` (fresh retrieval). Use `fetch` when verifying the page's current state. |
| `timeout` | integer, optional | Crawl timeout in seconds, 2–100; default 25. Not the overall batch deadline. |
| `parse_effort` | string, optional | PDF parsing: `standard` (default) or `lite`. |

Malformed options reject the batch. Fetch failures are reported per item. Compatible requests for one URL can share retrieval, but the response keeps each request's own intent and result slot.

### Output (`structuredContent`)

Required fields: `documents_requested` (integer), `documents_meeting_intent` (integer), and `results` (array, in request order). Optional fields: `warnings` (strings), `adapter_applied` (slug or `custom`), `adapter_stale` (boolean).

| `results[]` field | Type | Meaning |
| --- | --- | --- |
| `url`, `document_intent`, `title` | strings | Resolved citation URL, echoed intent, and document title. |
| `extracted` | boolean | Nonempty Markdown or HTML was retrieved. |
| `intent_match_score`, `meets_intent` | number (0–1), boolean | Relevance score and decision at the applicable threshold. Neither proves a claim. |
| `markdown` | string | Selected Markdown; may be empty. |
| `source_id` | optional string | URL-derived identity on successful extraction. |
| `html` | optional string | Bounded HTML when requested and available. |
| `error` | optional string | Per-item failure reason. |
| `hint` | optional object | Recovery: `action: "search_site_scoped"`, `domain`, `suggested_query`. Use the suggested query with a focused `intent` if appropriate. |

Example successful `structuredContent` (illustrative):

```json
{
  "documents_requested": 1,
  "documents_meeting_intent": 1,
  "results": [
    {
      "source_id": "example-source-id",
      "url": "https://www.rfc-editor.org/rfc/rfc9111.html",
      "document_intent": "Find the response directive that prohibits caches from storing a response.",
      "title": "RFC 9111: HTTP Caching",
      "extracted": true,
      "intent_match_score": 0.82,
      "meets_intent": true,
      "markdown": "The no-store response directive indicates that a cache MUST NOT store any part of either the immediate request or the response […]"
    }
  ]
}
```

Check `extracted`, then read the actual passage before citing it. Keep successful items when another fetch fails. For an insufficient passage, try a more focused intent or a better source. `documents_requested` and the number of successful slots are not billable fetch counts.

## Optional: `you-calibrate`

This is not a retrieval tool. It consumes verified grouped labels and can return a portable adapter for a caller. Don't register it in the ordinary research loop. See the [calibration input/output contract](../skills/you-calibrate/references/contract.md) and `tools/list` if the server enables it.
