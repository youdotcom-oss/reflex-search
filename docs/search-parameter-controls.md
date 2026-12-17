# Search Parameter Controls

Use `you-search` controls to set application policy and user preferences without putting them in the model prompt. The model can vary each search in `sub_queries[]`. The host can override settings for **every branch of one call**, including retries. Send persistent preferences again on subsequent calls.

This guide covers the Reflex SDK and its reference MCP server. For a remote server, inspect `tools/list` first. Look for `intent` and `sub_queries` in the `you-search` input schema. A server accepting a single `query` uses a [different request format](integration-guide.md#migrate-an-existing-integration).

## Example: apply one policy to two searches

These are the `params` of an MCP `tools/call` request. The model supplies `arguments`. The host adds `_meta` **beside** `arguments`, not inside it.

```json
{
  "name": "you-search",
  "arguments": {
    "intent": "Find engineers at Stripe in London and recent news about its UK operations.",
    "sub_queries": [
      {
        "query": "engineers at \"Stripe\" in \"London\"",
        "count": 10,
        "knowledge": {"mode": "pro", "count": 20}
      },
      {
        "query": "Stripe UK operations news",
        "freshness": "month",
        "count": 3
      }
    ]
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

| Effective setting | Engineers | News |
| --- | --- | --- |
| Country and SafeSearch | `GB`, `strict` | `GB`, `strict` |
| Results requested per section | 5 instead of 10 | 5 instead of 3 |
| Knowledge | Pro, up to 2 rows per list | Standard; list count ignored |
| Freshness | Unspecified | `month` |

An override **replaces** a value; it is not a maximum. To allow fewer than five results but never more, validate or clamp each branch in the host instead. `count` does not limit the number of searches, total cost or final ranked evidence items.

## Choose who controls each field

### Model-facing only

These fields belong in `arguments.sub_queries[]`. They are not accepted as search overrides.

| Field | Use |
| --- | --- |
| `query` | Required search phrase. Up to 50 words and 400 characters after operator normalization. |
| `freshness` | `day`, `week`, `month`, `year` or `YYYY-MM-DDtoYYYY-MM-DD`. |
| `offset` | Page offset, 0–9. Skips `offset × count` results using the effective count. |

The shared `intent` describes what the evidence must establish. Difficulty, turn, round and history fields guide the [research loop](integration-guide.md); they are not search overrides either.

### Hybrid: model or host

The model can set these per branch. A trusted host value takes precedence.

| Field | Values and behavior | HTTP header |
| --- | --- | --- |
| `count` | Default 10 per section. 1–50 with highlights, otherwise 1–100. | `X-Search-Count` |
| `extraction` | `highlights` (default), `none` for snippets, or `full_page`. | `X-Search-Extraction` |
| `extraction_source` | `blend`, `cache` or `fetch`. Requires `full_page`. | `X-Search-Extraction-Source` |
| `knowledge` | Object with optional `mode` (`standard` by default, `pro` or `off`) and `count` (1–25, default 10 per Pro list). The two fields merge independently. | `X-Search-Knowledge` for mode, `X-Search-Knowledge-Count` for rows |
| `exclude_domains` | Omit matching domains. A host list replaces model exclusions. | `X-Search-Exclude-Domains` |
| `safesearch` | `off`, `moderate` or `strict`. | `X-Search-Safesearch` |
| `crawl_timeout` | 1–60 seconds, default 10. Forwarded only for `full_page`. | `X-Search-Crawl-Timeout` |

`full_page` changes what Reflex retrieves upstream. The model still receives ranked evidence, not a full document. Use `you-extract` for focused passages or the raw API for complete content.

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

For each field, **trusted HTTP headers win over MCP metadata or SDK context, then model arguments, then defaults**. For example, `X-Search-Count: 4` changes both branches above to 4. Privacy restrictions still apply: zero data retention (ZDR) suppresses knowledge even when the host requests Pro.

## Avoid common integration mistakes

- **Visibility is not enforcement.** An override does not hide a hybrid field. To offer fewer model controls, narrow the schema shown to the model and validate generated arguments against that subset before dispatch. Never promote model arguments or untrusted client headers into trusted overrides.
- **Check inline filters.** `site:`, `lang:` and `loc:` can express preferences inside `query`. Explicit host values replace the corresponding derived filters. Search filters do not authorize URLs for `you-extract`; enforce access policy separately.
- **Check domain conflicts.** Each list accepts up to 500 domains. Nonempty includes (including effective `site:` filters) conflict with exclusions or boosts. Without a host exclusion override, round-wide `arguments.exclude_domains` merges with branch exclusions except on `site:` queries.
- **Inspect warnings as well as errors.** An invalid branch can be skipped while valid siblings run. Identical effective searches can also collapse into one branch. For example, a host country override makes otherwise identical `loc:de` and `loc:us` queries equivalent.
