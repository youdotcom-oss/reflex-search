# Search Parameter Controls

Start with `query` and `intent` alone. This requests five results per section, highlights, and standard licensed knowledge where available. Add per-query options only when the task calls for them: `freshness` for recent material, `knowledge.mode: "pro"` for people or company lists, or a `site:` filter when you know the source. Use [`you-extract`](mcp-tools.md#you-extract) when you have a URL and need more detail.

**Use host controls for policy, not search strategy.** For example, enforce SafeSearch, a locale, or `knowledge.mode: "off"` outside model arguments. Overrides apply to the current call and its relaxed retry, not the conversation; resend persistent policy on every call. On a remote server, use only controls the operator advertises and authorizes.

## Example: apply one policy to two searches

For two independent searches, attach the same trusted `_meta` to each MCP `tools/call`. Here are the first call's parameters:

```json
{
  "name": "you-search",
  "arguments": {
    "intent": "Find engineers at Stripe in London",
    "query": "engineers at Stripe in London",
    "count": 10,
    "knowledge": {"mode": "pro", "count": 20}
  },
  "_meta": {
    "com.you.com/search": {
      "country": "GB",
      "count": 5,
      "knowledge": {"count": 2},
      "safesearch": "strict"
    }
  }
}
```

For the second call, use `query: Stripe UK operations news`, an intent asking for recent news, `freshness: month` and `count: 3`. Omit model knowledge settings.

| Effective setting | Engineers | News |
| --- | --- | --- |
| Country and SafeSearch | `GB`, `strict` | `GB`, `strict` |
| Results requested per section | 5 instead of 10 | 5 instead of 3 |
| Knowledge | Pro, up to 2 rows per list | Standard; list count ignored |
| Freshness | Unspecified | `month` |

Overrides replace values, rather than setting maxima. For a ceiling, validate or clamp each request in the host. `count` does not cap total cost or evidence items.

## Choose who controls each field

### Model-facing only

These fields belong directly in `arguments`, not in overrides.

| Field | Use |
| --- | --- |
| `query` | Required search phrase. Up to 50 words and 400 characters after operator normalization. |
| `intent` | Required evidence objective. Describe the fact or distinction the results should establish. |
| `freshness` | `day`, `week`, `month`, `year` or `YYYY-MM-DDtoYYYY-MM-DD`. |
| `offset` | Page offset, 0–9. Skips `offset × count` results using the effective count. |

### Hybrid: model or host

A trusted host value takes precedence over the model's value.

| Field | Values and behavior | HTTP header |
| --- | --- | --- |
| `count` | Default 5 per section. 1–50 with highlights, otherwise 1–100. | `X-Search-Count` |
| `extraction` | `highlights` (default), `none` for snippets, or `full_page`. | `X-Search-Extraction` |
| `extraction_source` | `blend`, `cache` or `fetch`. Requires `full_page`. | `X-Search-Extraction-Source` |
| `knowledge` | Object with optional `mode` (`standard` by default, `pro` or `off`) and `count` (1–25, default 10 per Pro list). The two fields merge independently. | `X-Search-Knowledge` for mode, `X-Search-Knowledge-Count` for rows |
| `exclude_domains` | Omit matching domains. A host list replaces model exclusions. | `X-Search-Exclude-Domains` |
| `safesearch` | `off`, `moderate` or `strict`. | `X-Search-Safesearch` |
| `crawl_timeout` | 1–60 seconds, default 10. Forwarded only for `full_page`. | `X-Search-Crawl-Timeout` |

`full_page` changes what Reflex retrieves upstream; it can add crawl work without returning entire documents to the model. Prefer highlights and targeted extraction for ordinary research. Use the raw API for complete content.

### Host-only structured fields

These fields appear in the override schema, not the model's input schema.

| Field | Use | HTTP header |
| --- | --- | --- |
| `language` | Search language, e.g. `EN-GB`. Defaults to `EN` without a language filter. | `X-Search-Language` |
| `country` | Geographic context, e.g. `GB`. | `X-Search-Country` |
| `include_domains` | Restrict results to specified domains. | `X-Search-Include-Domains` |
| `boost_domains` | Prefer domains without excluding other sources. | `X-Search-Boost-Domains` |

## Connect the host

1. **Discover:** Read `you-search.inputSchema` from `tools/list` for model arguments. The separate tool `_meta["com.you.com/search"].schema` describes host controls, including supported language and country codes. Don't register the override schema with the model.
2. **Send from a trusted MCP host:** Put the override values (not the schema) in `tools/call` → `params._meta["com.you.com/search"]`, as in the example. The reference stdio server maps this object to `ExecuteContext.search_overrides`.
3. **Apply in your server:** Set `ExecuteContext.search_overrides` in Rust or `context.search_overrides` in the C ABI. A remote server can also map authorized `X-Search-*` headers to `ExecuteAuth::Detailed.headers` (`auth.headers` in JSON); this is an opt-in host decision, not a requirement for remote MCP. Use comma-separated domains in headers and arrays in JSON. Stdio has no HTTP headers.

**Precedence:** trusted HTTP overrides → the host's SDK context (including authorized MCP metadata mapped into it) → model arguments → defaults. Top-level host fields replace their model counterparts; `knowledge.mode` and `knowledge.count` merge field by field. Validate the effective combination: e.g. `count: 100` is invalid in highlights mode. A host override to `highlights` or `none` clears a model's `extraction_source`.

## Avoid common integration mistakes

- **Visibility is not enforcement.** An override does not hide a hybrid field. To offer fewer model controls, narrow the schema shown to the model and validate generated arguments against that subset before dispatch. Remote servers must authorize metadata and headers before applying them: `_meta` is outside model arguments, but it is not proof of trust.
- **Check inline filters.** `site:`, `lang:` and `loc:` can express preferences inside `query`. Explicit host values replace the corresponding derived filters; an empty host include list clears query-derived includes. `filetype:.pdf` is normalized to `filetype:pdf` in the query. Search filters do not authorize URLs for `you-extract`; enforce access policy separately.
- **Check domain conflicts.** Each list accepts up to 500 domains. Includes (including effective `site:` filters) conflict with exclusions or boosts.
- Inspect warnings and tool errors independently for each call.
