# `reflex-search`

Sans-I/O Rust SDK, C-ABI shared library (`libreflex_search`), and reference Model Context Protocol (`stdio`) server for **You.com Reflex Search, Extract, and Stateless System-1 Adapter Calibration (`v0.4.6`)**.

- **Code License (`reflex-search`, `reflex-mcp-stdio`, `skills/you-calibrate`):** [MIT](./LICENSE)
- **Companion System-1 Weights ([`youdotcom/reflex-search`](https://huggingface.co/youdotcom/reflex-search)):** Apache-2.0 (`int8` SIMD / Apple SME / AMX CPU inference in `~196 MB` RSS; zero GPU sidecars, zero external filter-LLM calls)

---

## Architecture & Capabilities

`reflex-search` separates pure CPU inference, ranking, BM25 windowing, SSRF validation, ZDR-safe caching, and adapter calibration from network transport I/O (`search_plan` / `search_reduce` and `extract_plan` / `extract_reduce`), so the exact same engine runs inside:
1. **Rust applications** (`cargo add youdotcom-reflex-search` — library module `reflex_search`),
2. **Python, TypeScript/Bun, Go, or C/C++ gateways** (`cdylib` shared library `libreflex_search.{so,dylib,dll}` — see [`include/reflex_search.h`](./include/reflex_search.h)), and
3. **Standalone MCP clients** ([`examples/reflex-mcp-stdio`](./examples/reflex-mcp-stdio) built on [`rmcp`](https://github.com/modelcontextprotocol/rust-sdk)).

### Three In-Process System-1 Stages (`youdotcom/reflex-search` `v0.4.6`)
1. **Gate 1 — Sub-Query Preflight (`search_plan`):** Fast-paths on-intent parallel sub-queries in `0 ms` (Unicode + CJK + short technical token aware), repairs malformed operators, deduplicates cross-turn `seen_query_hashes`, and prunes/ranks over-budget queries via `NoulHead` + `ChoiceHead` before spending upstream Search API calls.
2. **Gate 2 — Unified Ranking, Multilingual Set-Shape Detection, & Routing (`search_reduce`):** Scores web highlights and licensed knowledge cards on a single calibrated relevance scale (`ChoiceHead` + `ScoreHead`), estimates counterfactual full-page read utility (`noul_hit_worth_reading`), detects exhaustive list/count intents across 12+ languages (`noul_intent_is_set_shaped`), and emits `evidence_coverage_score` + `next_step` (`answer` | `read` | `revise` | `stop`) conditioned on cumulative `Progress: round=r | prior_queries=q | prior_extracts=e`.
3. **Parallel Extract Windowing & Intent Scoring (`extract_plan` / `extract_reduce`):** Enforces public-HTTP SSRF protections and a `128 MB` ZDR-safe `PublicPageLru`, selects coverage-complementary single or dual BM25 windows (`<= 16,000` total chars/batch), scores `score_extract_relevance` against each `document_intent`, and emits actionable `search_site_scoped` recovery hints on bare-root homepages or soft-404 shells.

### Stateless `< 4 KB` `int8` Adapter Calibration (`you-calibrate` & `X-YDC-Adapter`)
- Loads `calibration.json` from [`youdotcom/reflex-search`](https://huggingface.co/youdotcom/reflex-search) with pre-calibrated `< 4 KB` `int8` adapters (`reflex://adapters/catalog`, `reflex://adapters/model/<slug>`, plus `"identity"` pass-through for any uncataloged model).
- Supports stateless in-RAM calibration (`pipeline::calibrate` / `you-calibrate` tool + embedded [`skills/you-calibrate`](./skills/you-calibrate/SKILL.md)), minting HMAC-SHA256 signed `rxa1.*` tokens (`< 4,096` bytes for HTTP/2 HPACK header indexing, zero server-side state, OOD fallback to universal `v0.4.6` heads).
- **Production Multi-Tenant Note:** Set a private `REFLEX_ADAPTER_HMAC_SECRET` (and optional `REFLEX_ADAPTER_KID`) in production deployments.

---

## Quickstart

### 1. Add Crate or Build Workspace

```bash
cargo add youdotcom-reflex-search
```

Or build the full workspace (`rlib`, C-ABI `cdylib`, and `reflex-mcp-stdio`) from source:

```bash
cargo build --workspace --release
```

Build outputs:
- Rust library: `target/release/libreflex_search.rlib`
- C-ABI shared library: `target/release/libreflex_search.{dylib,so,dll}` (header: [`include/reflex_search.h`](./include/reflex_search.h))
- Standalone `stdio` MCP server: `target/release/reflex-mcp-stdio`

### 2. Model Weights (`Apache-2.0` on Hugging Face)

No weight files are stored in this repository. At startup, `reflex-mcp-stdio` (or any host calling `reflex_search::weights::plan_artifact_downloads`) resolves and SHA-256-verifies the 6 checkpoint files from [`huggingface.co/youdotcom/reflex-search`](https://huggingface.co/youdotcom/reflex-search) into `~/.cache/youdotcom/reflex-search/v0.4.6` (override via `S1_ARTIFACT_DIR`, or set `REFLEX_DISABLE_S1=1` for deterministic RRF-only mode).

### 3. Rust Sans-I/O Usage

```rust
use reflex_search::{
    pipeline::{PlanContext, SearchPlanOutcome, search_plan, search_reduce},
    s1_engine::S1Engine,
    tool_specs::{ToolProjection, project_tool_contracts},
    weights::default_artifact_cache_dir,
};
use serde_json::json;

// Project canonical tool schemas to MCP, OpenAI Chat, OpenResponses, or Anthropic Messages:
let openai_tools = project_tool_contracts(
    ToolProjection::OpenAiChat { include_output_schema: false },
    false,
);

// Load CPU System-1 engine (~196 MB RSS in int8 mode):
let engine = S1Engine::load(&default_artifact_cache_dir())?;

// Step 1 (Sans-I/O): Plan & preflight parallel sub-queries
let plan = search_plan(
    Some(&engine),
    json!({
        "intent": "What is the default TCP port for PostgreSQL?",
        "round": 1,
        "sub_queries": [{ "query": "PostgreSQL default TCP port" }]
    }),
    PlanContext::default(),
);
// Step 2: Execute `state.branches` over your HTTP client of choice, then call `search_reduce(...)`.
# let _ = (openai_tools, plan);
# Ok::<(), anyhow::Error>(())
```

### 4. C-ABI Shared Library (`libreflex_search`)

Include [`include/reflex_search.h`](./include/reflex_search.h) from C/C++, Python `ctypes`, Bun `bun:ffi`, or Go `cgo`:
- `reflex_search_load(path_ptr, path_len)` → `*mut ReflexSearchHandle` (`NULL` / `0` for RRF-only mode)
- `reflex_search_call(handle, op_ptr, op_len, req_ptr, req_len, &mut out_len)` → UTF-8 JSON buffer (`search_plan`, `search_reduce`, `extract_plan`, `extract_reduce`, `calibrate`, `tool_contracts`, `bm25_window`, `list_adapters`, `read_adapter`, `resolve_adapter`, `read_skill`, `plan_weights`, `decide_batch`, `last_error`)
- `reflex_search_buf_free(ptr, len)` & `reflex_search_free(handle)`

---

## Running Tests

```bash
# Runs all sans-I/O unit, schema, BM25, SSRF, adapter, C-ABI, and MCP wire tests
# (plus live v0.4.6 S1Engine tests automatically when weights are cached):
cargo test --workspace --release
```

---

## License

- **Source code & embedded skills in this repository:** Licensed under the **MIT License** ([`LICENSE`](./LICENSE)).
- **Model checkpoint weights (`huggingface.co/youdotcom/reflex-search`):** Licensed under **Apache-2.0** (derived from [`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2)).
