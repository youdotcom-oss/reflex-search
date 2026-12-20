# Search Parameter Controls

Put per-query controls beside `query` and `intent`. The host can override them for one call including retries. Resend persistent preferences on each call.

For a remote server inspect `tools/list` first. Reflex requires both `query` and `intent`. A `query` alone does not identify the [Atomic Field contract](integration-guide.md).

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
| `freshness` | `day`, `week`, `month`, `year` or `YYYY-MM-DDtoYYYY-MM-DD`. |
| `offset` | Page offset, 0–9. Skips `offset × count` results using the effective count. |

`intent` describes what the evidence must establish. It is not a host override.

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

`full_page` changes what Reflex retrieves upstream. The model still receives selected passages, not a full document. Use `you-extract` for focused passages or the raw API for complete content.

### Host-only structured fields

These fields appear in the override schema, not the model's input schema.

| Field | Use | HTTP header |
| --- | --- | --- |
| `language` | Search language, e.g. `EN-GB`. Defaults to `EN` without a language filter. | `X-Search-Language` |
| `country` | Geographic context, e.g. `GB`. | `X-Search-Country` |
| `include_domains` | Restrict results to specified domains. | `X-Search-Include-Domains` |
| `boost_domains` | Prefer domains without excluding other sources. | `X-Search-Boost-Domains` |

## Connect the host

1. **MCP:** Read `you-search.inputSchema` from `tools/list` for model arguments. Read the tool's `_meta["com.you.com/search"].schema` for host settings, including supported language and country codes. Send the values, not the schema, in `params._meta` as above.
2. **Embedded SDK:** Set `ExecuteContext.search_overrides` in Rust or `context.search_overrides` in a C ABI execution request. Use the same object as the value of `com.you.com/search`.
3. **HTTP integration:** If supported by the service, pass trusted `X-Search-*` headers through `ExecuteAuth::Detailed.headers` (`auth.headers` in JSON). Use comma-separated domain names in headers and arrays in JSON. Stdio has no HTTP headers.

**Trusted HTTP headers win over MCP metadata or SDK context, then model arguments, then defaults.** ZDR suppresses knowledge even when the host requests Pro.

## Avoid common integration mistakes

- **Visibility is not enforcement.** An override does not hide a hybrid field. To offer fewer model controls, narrow the schema shown to the model and validate generated arguments against that subset before dispatch. Never promote model arguments or untrusted client headers into trusted overrides.
- **Check inline filters.** `site:`, `lang:` and `loc:` can express preferences inside `query`. Explicit host values replace the corresponding derived filters. Search filters do not authorize URLs for `you-extract`; enforce access policy separately.
- **Check domain conflicts.** Each list accepts up to 500 domains. Includes (including effective `site:` filters) conflict with exclusions or boosts.
- Inspect warnings and tool errors independently for each call.
