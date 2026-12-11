# `reflex-search`

Drop-in black-box Rust SDK, C-ABI shared library (`libreflex_search`), and reference Model Context Protocol (`stdio`) server for **You.com `you-search`, `you-extract`, and Stateless System-1 `you-calibrate` (`v0.5.2` SDK · `v0.4.7` Weights)**.

- **Code License (`reflex-search`, `reflex-mcp-stdio`, `skills/you-calibrate`):** [MIT](./LICENSE)
- **Companion System-1 Weights ([`youdotcom/reflex-search`](https://huggingface.co/youdotcom/reflex-search)):** Apache-2.0 (`int8` SIMD / Apple SME / AMX CPU inference in `~196 MB` RSS; zero GPU sidecars, zero external filter-LLM calls)

---

## Architecture & Capabilities

`reflex-search` (`youdotcom-reflex-search` on `crates.io`) powers three canonical agent tools:
- **`you-search`** — parallel multi-facet web + licensed knowledge search with System-1 Gate-1 preflight, Gate-2 unified relevance ranking, multilingual set-shape detection, and `next_step` routing (`answer` | `read` | `revise` | `stop`).
- **`you-extract`** — concurrent webpage & PDF extraction (`1–6` URLs/batch) with SSRF protection, `128 MB` ZDR-safe `PublicPageLru`, cache-first `blend` fallback, coverage-complementary BM25 windowing (`<= 16,000` chars), and `score_extract_relevance`.
- **`you-calibrate`** — stateless in-RAM `< 4 KB` `int8` `rxa1.*` System-1 adapter fitting (`5`-fold CV + `95%` Wilson gate).

Every consumer uses the **same progressive-disclosure runtime**:
1. **Rust SDK (`ReflexRuntime`, default `runtime` feature):** Pooled HTTP/2 + keep-alive execution (`runtime.search(...)`, `runtime.extract(...)`, `runtime.execute(...)`), plus Sans-I/O `search_plan`/`search_reduce` and `extract_plan`/`extract_reduce` (`default-features = false` for WASM/custom transports).
2. **Polyglot C-ABI (`libreflex_search.{so,dylib,dll}` — [`include/reflex_search.h`](./include/reflex_search.h)):** Drop-in `"search"`, `"extract"`, and `"execute"` ops for Python `ctypes`, Bun `bun:ffi`, Go `cgo`, and C/C++ — keeping multi-MB upstream SERP/document JSON inside Rust and crossing FFI once with the compact `<= 16 KB` windowed response.
3. **Standalone MCP Server ([`examples/reflex-mcp-stdio`](./examples/reflex-mcp-stdio)):** Thin ~320-LOC `rmcp` transport wrapper around `ReflexRuntime`.

### Three In-Process System-1 Stages (`youdotcom/reflex-search` `v0.4.7`)
1. **Gate 1 — Sub-Query Preflight:** Fast-paths on-intent parallel sub-queries in `0 ms` (Unicode + CJK + short technical token aware), repairs malformed operators, deduplicates cross-turn `seen_query_hashes`, and prunes/ranks over-budget queries via `NoulHead` + `ChoiceHead`.
2. **Gate 2 — Unified Ranking, Multilingual Set-Shape Detection, & Routing:** Scores web highlights and licensed knowledge cards on a single calibrated relevance scale (`ChoiceHead` + `ScoreHead`), estimates counterfactual full-page read utility (`noul_hit_worth_reading`), detects exhaustive list/count intents across 12+ languages (`noul_intent_is_set_shaped`), and emits `evidence_coverage_score` + `next_step` conditioned on cumulative `Progress: round=r | prior_queries=q | prior_extracts=e`.
3. **Parallel Extract Windowing & Intent Scoring:** Enforces public-HTTP SSRF protections, selects single or dual disjoint BM25 windows (`<= 16,000` total chars/batch), scores `score_extract_relevance` against each `document_intent`, and emits actionable `search_site_scoped` recovery hints on bare-root homepages or soft-404 shells.

### Stateless `< 4 KB` `int8` Adapter Calibration (`you-calibrate` & `X-YDC-Adapter`)
- Loads `calibration.json` from [`youdotcom/reflex-search`](https://huggingface.co/youdotcom/reflex-search) with pre-calibrated `< 4 KB` `int8` adapters (`reflex://adapters/catalog`, `reflex://adapters/model/<slug>`, plus `"identity"` pass-through for any uncataloged model).
- Supports stateless in-RAM calibration (`runtime.calibrate(...)` / `you-calibrate` tool + embedded [`skills/you-calibrate`](./skills/you-calibrate/SKILL.md)), minting HMAC-SHA256 signed `rxa1.*` tokens (`< 4,096` bytes for HTTP/2 HPACK header indexing, zero server-side state, OOD fallback to universal `v0.4.7` heads).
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

No weight files are stored in this repository. Calling `ReflexRuntime::from_config_or_download(RuntimeConfig::from_env()).await` (or C-ABI `"ensure_weights"`, or launching `reflex-mcp-stdio`) automatically streams and SHA-256-verifies all 6 checkpoint files from [`huggingface.co/youdotcom/reflex-search`](https://huggingface.co/youdotcom/reflex-search) into `~/.cache/youdotcom/reflex-search/v0.4.7` (override via `S1_ARTIFACT_DIR`, or set `REFLEX_DISABLE_S1=1` for deterministic RRF-only mode).

### 3. Rust Black-Box Usage (`ReflexRuntime`)

```rust,no_run
use reflex_search::{
    runtime::{ExtractRequest, ReflexRuntime, RuntimeConfig, SearchRequest},
    tool_specs::{ToolProjection, project_tool_contracts},
};
use serde_json::json;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // 1. Project `you-search` & `you-extract` tool definitions for your target wire format.
    //    `OpenAiChat { include_output_schema: false }`: the OpenAI Chat Completions `function` tool
    //    spec only accepts name/description/parameters — `output_schema` is rejected under strict
    //    function-calling, so it is omitted on the LLM wire. The output schema is NOT lost:
    //    `ToolProjection::Mcp` always carries `outputSchema`, and `include_output_schema: true`
    //    exposes it for SDK inspection / structuredContent validation. The runtime always returns
    //    structuredContent conforming to the output schema regardless of projection.
    let tools = project_tool_contracts(
        ToolProjection::OpenAiChat { include_output_schema: false },
        false,
    );

    // 2. Initialize pooled runtime (reads `YDC_API_KEY`, downloads/verifies v0.4.7 weights once):
    let runtime = ReflexRuntime::from_config_or_download(RuntimeConfig::from_env()).await?;

    // 3. Execute `you-search` end-to-end:
    let search_out = runtime
        .search(SearchRequest::new(json!({
            "intent": "What is the default TCP port for PostgreSQL?",
            "sub_queries": [{ "query": "PostgreSQL default TCP port" }]
        })))
        .await;

    // 4. Execute `you-extract` end-to-end:
    let extract_out = runtime
        .extract(ExtractRequest::new(json!({
            "round": 2,
            "requests": [{
                "url": "https://www.postgresql.org/docs/current/runtime-config-connection.html",
                "document_intent": "Default port parameter value"
            }]
        })))
        .await;

    let _ = (tools, search_out, extract_out);
    Ok(())
}
```

### 4. C-ABI Progressive-Disclosure Interface (`libreflex_search`)

Include [`include/reflex_search.h`](./include/reflex_search.h) from C/C++, Python `ctypes`, Bun `bun:ffi`, or Go `cgo`:

```jsonc
// 1. Open-Source / CLI (uses YDC_API_KEY + api.you.com defaults — pass raw args directly):
// reflex_search_call(h, "search", ...)
{
  "intent": "PostgreSQL default TCP port",
  "sub_queries": [{ "query": "PostgreSQL default TCP port" }]
}

// 2. Public MCP Server (per-user OAuth Bearer or API key; HTTP 402 payment challenges returned in `upstream_error`):
// reflex_search_call(h, "search" | "extract", ...)
{
  "args": { "intent": "...", "sub_queries": [{ "query": "..." }] },
  "auth": { "bearer": "eyJhbGci..." },
  "context": { "adapter_preset": "glm-5.4", "bypass_page_cache": true }
}

// 3. Internal Multi-Tenant Gateway (`"execute"` router + VPC endpoints + passthrough headers + budget cap):
// reflex_search_call(h, "execute", ...)
{
  "tool": "you-search",
  "args": { "intent": "...", "sub_queries": [{ "query": "..." }] },
  "endpoints": {
    "search_url": "http://index-nlb/v1/search",
    "extract_url": "http://index-nlb/v1/extract"
  },
  "auth": {
    "api_key": "ydc-...",
    "headers": {
      "X-Tenant-Id": "...",
      "X-Retention-TTL-Seconds": "0",
      "X-INTERNAL-CALLER": "grounded_inference",
      "X-Request-Id": "..."
    }
  },
  "context": {
    "caller_model": "glm-5.4",
    "max_branches": 8,
    "host_round": 1,
    "bypass_page_cache": true,
    "debug_exchanges": true
  }
}
```

---

## S1 admission & CPU tuning

System-1 (S1) compute is admitted by a permit held **only around the plan/reduce compute stages**, never
across the upstream HTTP fan-out. A call has a single wait budget (`s1_acquire_timeout_ms`) that counts
**only time spent waiting for a permit**, summed across its stages — network and compute time are never
charged. A free permit is always taken immediately at zero cost, so a budget of `0` means "never wait",
not "never use S1". Only when no permit is free and the wait budget is exhausted does the call fall back
to deterministic RRF (flagged via `telemetry.s1_degraded_concurrency`). Process-wide forward passes are
already bounded by the engine scheduler (`max_in_flight()` ≈ rayon threads), so the permit semaphore is
an **overload valve**, not the CPU guard — transient contention queues briefly instead of degrading
answer quality, and only sustained saturation (wait budget exhausted) degrades.

| Env / config | Default | Effect |
| :--- | :--- | :--- |
| `REFLEX_S1_WORKERS` / `RuntimeConfig.s1_max_concurrency` | `4` | Concurrent S1 compute stages admitted before queueing. |
| `REFLEX_S1_ACQUIRE_TIMEOUT_MS` / `RuntimeConfig.s1_acquire_timeout_ms` | `10_000` | Wait budget (ms) for a compute permit, counting only permit-wait time summed across stages, before RRF fallback. `0` = never wait (a free permit is still used). |
| `RAYON_NUM_THREADS` | auto (cgroup-aware) | Encoder thread pool; `max_in_flight()` derives from it. |
| `EG2_WEIGHTS` | `bf16` | `int8` halves weight memory (~196 MB RSS). Quantization is **lossy** vs `bf16` (not bit-identical); ranking is stable in practice but validate on your holdout before switching. |

Per-stage S1 timing and forward-pass/token counts are reported in `_meta["you/reflex"]["s1_stages"]`
(`plan`/`reduce`, each with `ms`, `state_passes`, `prompt_passes`, `state_tokens`, `prompt_tokens`) and
`_meta["you/reflex"]["s1_forward_passes"]`, plus `telemetry.s1_plan` / `telemetry.s1_reduce`.

**Pass-count reality (correcting the v0.5.10 report):** a typical search pays ~27 forward passes
(~13 state + ~14 prompt) on a cold engine. The fixed criterion prompts are pre-warmed at load and the
per-engine prompt cache memoizes them, but the **candidate scoring prompts are dynamic** (per search
result), so real traffic still pays ~27 passes/search in steady state — the warm-cache figure of ~14
passes is *not* the steady-state cost. Only the state encodings and fixed criteria benefit from caching.

**Small arm64 Linux pods (e.g. Graviton, 2 CPU / 6 GB):** S1 fits comfortably in memory (`int8` ≈ 196 MB
RSS), but Gate-2 ranking is CPU-bound (~7–15 s/search on 2 cores). Set `REFLEX_S1_WORKERS=2` to match the
core count and raise `REFLEX_S1_ACQUIRE_TIMEOUT_MS` (e.g. `20_000`–`30_000`) to ride out bursts, or scale to
4–8 CPU pods for S1-heavy load (ranking scales near-linearly with cores). On Graviton 3/4 the `BFMMLA`
path is the default. `EG2_WEIGHTS=int8` is recommended for memory-constrained pods; it is lossy vs `bf16`,
so confirm ranking parity on your own eval before adopting it.

**Admission semantics.** A single wait budget (`s1_acquire_timeout_ms`) is shared across a call's S1
stages and counts only permit-wait time (never network/compute): the plan stage only requests a permit
when Gate-1 actually needs the encoder (well-formed, within-budget sub-query sets fast-path with zero
passes), and `extract` plan never requests one. A free permit is always taken immediately, even at zero
budget; only when no permit is free and the budget is exhausted does the stage shed S1 and fall back to
RRF (rather than waiting twice).

**Calibration is independent of admission.** Adapter policy (ceilings/floors) is always resolved from the
loaded artifact, whether or not a stage holds an encoder permit — so a shed call keeps the same per-model
ceiling as an S1-on call. (Note: this changes shed-mode behaviour vs v0.5.9–v0.5.11, which dropped the
artifact calibration when S1 was skipped and fell back to default ceilings; shed mode now matches S1-on
policy. Only encoder use depends on admission.)

`telemetry.s1_degraded_concurrency` means exactly "this call's ranking ran without S1 because admission
could not be served in budget"; per-stage detail is in `s1_plan_admission_degraded` and the `s1_plan` /
`s1_reduce` perf blocks. The semaphore is an overload/admission valve only — `s1_engine::sched` already
bounds in-flight forward passes process-wide, so permits are held solely around compute, never across
HTTP fan-out. Invalid `REFLEX_S1_WORKERS` / `REFLEX_S1_ACQUIRE_TIMEOUT_MS` values are rejected by the
parse helpers and reported as warnings (falling back to defaults) rather than silently ignored.

---

## Running Tests

```bash
# Full workspace tests (Sans-I/O, black-box runtime, C-ABI, S1Engine v0.4.7, and stdio MCP):
cargo test --workspace --release

# Verify pure Sans-I/O build without tokio/reqwest:
cargo check --no-default-features
```

---

## License

- **Source code & embedded skills in this repository:** Licensed under the **MIT License** ([`LICENSE`](./LICENSE)).
- **Model checkpoint weights (`huggingface.co/youdotcom/reflex-search`):** Licensed under **Apache-2.0** (derived from [`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2)).
