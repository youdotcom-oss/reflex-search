---
name: you-calibrate
description: Calibrate Reflex Search (`reflex-search` and `reflex-extract`) for any `(model + harness)` combination using a Discovery/Holdout eval grader and `you-calibrate` to mint a stateless `< 4 KB` `X-YDC-Adapter` token.
license: MIT
compatibility: Any MCP-capable agent or harness (Python, TypeScript, Go, Rust, Ruby) connected to https://api.you.com/mcp/reflex, reflex-mcp-stdio, or libreflex_search
---

# `you-calibrate`: Stateless `(Model + Harness)` Search & Extract Calibration

Calibrate You.com Reflex Search's in-process System 1 (`v0.4.6`) decision heads (`worth_reading`, `extract_relevance`, `next_step_stop`) and bidirectional runtime policy bounds (`round2_hard_ceiling`, `round3_max_extract_urls`, `bm25_secondary_peak_ratio`, `doc_meets_intent_floor`, `min_answer_round`, `broad_taper_round`) for **your specific `(model + harness)` stack**—with **zero server-side state** and **zero LLM context tokens per call**.

Unlike runtime web-search skills (`reflex-search` and `reflex-extract` already govern Round-1 breadth, BM25 windowing, bare-root/soft-404 recovery hints, and cross-turn deduplication server-side), use `you-calibrate` **offline during evaluation/setup** to produce a signed `< 4 KB` `rxa1.*` token configured once in your MCP transport headers (`X-YDC-Adapter`).

---

## Workflow

### Step 1: Choose Whether to Set `base_adapter` (Optional — Defaults to `"identity"`)

`base_adapter` is **optional**:

- **Using a model NOT in the 17-model catalog (e.g., Claude, GPT, Gemini, Llama, Mistral, or a custom fine-tune):**
  - At runtime, unknown models automatically use **`identity`** (pure pass-through to the unshifted `v0.4.6` decision heads and harness).
  - When calling `you-calibrate`, **omit `base_adapter` (or pass `"base_adapter": "identity"`)**—`you-calibrate` fits your `(model + harness)` adapter directly from the `v0.4.6` `identity` prior and only graduates if 5-fold CV + 95% Wilson statistically beat `identity`.
- **Using one of the 17 cataloged models inside a custom harness:**
  - Read `reflex://adapters/catalog` via MCP `resources/read` (or `https://huggingface.co/youdotcom/reflex-search`) and pass `"base_adapter": "<slug>"` (e.g., `"qwen3.8-flash"`, `"minimax-m3"`, `"glm-5.4"`, or `"identity"` to force an unshifted start) so ridge calibration warm-starts from that model's `v0.4.6` adapter and learns only your harness residual.
  - Read [`references/adapter-presets.md`](references/adapter-presets.md) for System-2 failure archetypes (Over-Searchers vs. Snippet-Skimmers) and preset selection.

### Step 2: Run `20–50` Discovery Tasks & Grade Outcomes (Anti-Leakage Split)

Split your evaluation tasks into two disjoint sets **before** calibrating:
- **Discovery Split (`60%–70%`, `20–50` tasks):** Fed into `you-calibrate`.
- **Sealed Holdout Split (`30%–40%`, `15–30` tasks):** Never passed to `you-calibrate`; used strictly afterward to verify net accuracy, latency, and cost gains.

For each Discovery rollout, log:
- `task_passed` (`boolean` from your deterministic or rubric grader)
- `turns_used` and `max_turns` (detects Turn-cap exhaustion)
- `cited_urls` (public URLs cited in the passing answer, for provenance credit assignment)
- `tool_calls` (the `reflex-search` and `reflex-extract` `arguments` + `structuredContent` results)

Read [`references/eval-and-grader-template.md`](references/eval-and-grader-template.md) for a language-agnostic JSONL schema and starter grader template.

### Step 3: Call `you-calibrate`

Pass your Discovery `rollouts` (Option A — automatic provenance credit assignment + joint 3-head & policy tuning) **or** pre-labeled structured `items` (Option B) to `you-calibrate`:

```json
{
  "base_adapter": "qwen3.8-flash",
  "rollouts": [
    {
      "task_passed": true,
      "turns_used": 6,
      "max_turns": 15,
      "cited_urls": ["https://www.sec.gov/Archives/edgar/data/..."],
      "tool_calls": [
        {
          "tool": "reflex-search",
          "arguments": { "intent": "Compare FY2025 segment operating margins", "sub_queries": [{ "query": "..." }] },
          "result": { "evidence": [{ "kind": "web_highlight", "url": "https://www.sec.gov/...", "title": "Form 10-K", "snippet": "...", "worth_reading": true }] }
        }
      ]
    }
  ]
}
```

### Step 4: Inspect Graduation & Configure `X-YDC-Adapter` Once in `mcp.json`

`you-calibrate` runs 5-fold stratified cross-validation + a one-sided 95% Wilson confidence gate against `base_adapter` (or universal `v0.4.6`):

- **If `graduated === true`:** Copy `adapter_token` (`~3.6 KB` `int8`-packed `HMAC-SHA256` `rxa1.*` token) into your MCP client **transport header** (`HTTP`) or **environment variable** (`stdio`)—**never** pass `rxa1.*` inside LLM tool-call arguments:

  ```json
  {
    "mcpServers": {
      "you-reflex": {
        "type": "streamable-http",
        "url": "https://api.you.com/mcp/reflex",
        "headers": {
          "Authorization": "Bearer ${YDC_API_KEY}",
          "X-YDC-Adapter": "rxa1...."
        }
      }
    }
  }
  ```
  *(For local `reflex-mcp-stdio`, set `"env": { "YDC_API_KEY": "${YDC_API_KEY}", "REFLEX_ADAPTER": "rxa1...." }`.)*

- **If `graduated === false`:** Your calibration sample did not statistically beat the prior (`cv_report.wilson_lower_95 < 0.52` or `brier_delta > -0.003`). Keep `X-YDC-Adapter-Preset: <base_adapter>` (if `fallback_adapter_token` is returned) or default `v0.4.6` `identity` rather than overfitting, and collect `15–20` more contrasting calibration rollouts if needed.

### Step 5: Verify on Your Sealed Holdout Split

Re-run your **Sealed Holdout** tasks with `X-YDC-Adapter` enabled and confirm pass rate, turn-exhaustion rate, and latency improve over baseline before promoting to production.
