---
name: you-calibrate
description: Diagnose why an agent using Reflex Search repeats searches, reads too much or too little, misses evidence, or times out. Use to evaluate caller-specific behavior, compare configurations, or fit a supported adapter when authorized. For ordinary web research, use you-web instead.
license: MIT
compatibility: Works with a Reflex Search checkout, an embedded SDK integration, or a local or remote MCP client. Diagnosis needs only authorized observations. Fitting requires a compatible runtime and labeled cases.
---

# Calibrate how an agent uses Reflex Search

Start with the behavior the user wants to improve. A better document request, a host fix or no change may be the right outcome. **The skill is guidance. The `you-calibrate` tool fits a correction; it does not inspect conversations or change the server's defaults.**

## Choose the path you have

- **Connected MCP:** Inspect `tools/list`. Verify that search accepts `query` and `intent` and extraction accepts `requests` with document intents. Check for `you-calibrate` separately. Diagnosis does not require fitting.
- **Core checkout or embedded SDK:** Check the running build and its tool schemas, not just the files on disk. Use authorized host traces and runtime telemetry to compare what the agent requested with what actually ran. The [trace audit](references/trace-audit.md) includes an optional local script for larger comparisons.

For MCP clients, resolve the links below relative to `skill://you-calibrate/SKILL.md` using `resources/read` when available. If you cannot access a reference, don't assume a local path exists. Missing information is a limit on the diagnosis, not a reason to invent it.

## Diagnose one interaction first

Use an existing example with permission. If none is visible, ask for a redacted sequence of tool calls, evidence, subsequent actions and the expected result. Don't request credentials or private transcripts. Confirm scope and budget before any new live calls.

Trace **objective → returned evidence and extraction hints → agent action → outcome**. Identify the first point where the behavior diverged from what was needed.

| Symptom | Check before changing anything |
| --- | --- |
| Repeated searches | Did each search address an unresolved question? |
| A relevant source wasn't read | Was the highlight sufficient? Was reading allowed and within budget? |
| A read missed the fact | Compare `document_intent` with the actual passage. `meets_intent` is a prediction, not proof. Without the original page, don't claim the selector dropped the fact. |
| The same URL appeared twice | Distinguish a duplicate read from a new objective or a freshness requirement. |
| The task timed out | Separate caller inference, MCP transport, retrieval and local compute. A timeout after a completed tool call is not evidence that search failed. |

Report what you observed, what remains unknown, and the smallest change worth testing. For example, if an agent asked for “refunds” but needed an exception, test “Find the refund deadline and exceptions” before suggesting a new adapter. **Stop here if the user only needs a diagnosis.**

## Test one change

Use matched tasks and keep the caller model, instructions, tool definitions, budgets, sampling, cache settings and server version fixed except for the change under test. Repeat the baseline to measure variation. If the host cannot select or verify `identity`, call the baseline **observed default**, not identity. Don't attribute a difference to an adapter if the actual route or host budget differs or is unknown.

Compare task success, supported claims, searches, pages, latency and cost. Keep failures in scheduled results and show completed-only results separately. Fewer calls alone are not a win. See the [evaluation template](references/eval-and-grader-template.md) for controlled experiments.

## Fit only when requested and supported

Check the [calibration contract](references/contract.md) and [caller defaults](references/adapter-presets.md). Require exact decision inputs, direct labels, an authorized execution environment and a host that can protect the result. Ordinary MCP results are not a training dataset. Never upload raw traces or put an adapter token in chat.

If any prerequisite is missing, give the operator the observed problem, evidence gap, proposed test and success criterion. Otherwise:

1. Identify the exact caller ID. The pinned SDK already applies known extraction presets without an enable flag. Verify the current route, and use explicit `identity` as a separate control. Don't borrow another model's preset.
2. For live extraction, target `extract_relevance`, not search ranking. Check that the tool accepts `caller_model` and case `split`. Without them, the single-head fitter does not compare against the current preset.
3. Reserve disjoint fit, validation and final confirmation families before labeling. Label successful extraction windows directly, including relevant and irrelevant alternatives for the same objective. Keep all decisions for one root together. Skip uncertain labels, failures and timeouts.
4. Have a protected host submit `fit` and `validation` cases together. Each split needs at least 60 cases, 10 groups and five examples of each class. Inspect `cv_report` for changes in accepted positives, rejected negatives, Brier score and decision agreement against both controls. A null token is a stop, not a reason to relabel validation cases.
5. If a token is issued, verify the actual changed scores and decisions on matched inputs. Then run independent end-to-end tasks with the caller and check supported answers, coverage, latency and cost. Better agreement alone does not mean better answers. Keep the existing preset if evidence support regresses. Applying a new token is a separate host decision.
