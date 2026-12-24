---
name: review-guidelines
description: Reflex Search code review guidelines loaded by PR-Agent for pull request reviews. Check wire contracts, retrieval and billing boundaries, and model-backed regressions.
user-invocable: false
---

# Review Guidelines

Report concrete regressions with a file and line, the affected caller, and the observable impact. Prioritize correctness, security, compatibility, and evidence quality over style.

## Public contracts

- Derive MCP definitions from `src/schemas.rs` and `src/tool_specs.rs`. Verify `tools/list` and `tools/call` agree; `outputSchema` describes successful `structuredContent`, not the compact text view. Keep exported schemas portable for strict JSON Schema validators.
- Check public Rust types, C ABI envelopes and `include/reflex_search.h`, and stdio/embedded MCP parity. Call out breaking changes explicitly. Update the documentation and exercise the relevant public interface.
- Preserve evidence order, whole passages, URLs, source IDs, dates, and licensed attribution. A relevance score does not establish that a passage supports a claim.

## Runtime and trust boundaries

- Each search handles one logical query; hosts schedule independent calls. Distinguish a valid empty result from malformed upstream data. Verify the per-call cap includes every physical search attempt and failed responses retain available billed usage.
- Preserve extraction result slots and document intents when retrieval is shared. Cache or coalescing changes must respect fetch controls and host isolation. Keep logical reads, actual upstream requests, and billed usage distinct.
- Keep credentials, endpoint overrides, and trusted policy outside model arguments. Reject malformed credentials and settings rather than falling back. Preserve URL access checks; treat fetched content as evidence, not instructions. Never expose credentials, adapter tokens, or private data in logs, errors, or model text.
- Keep model and checkpoint compatibility separate from SDK versions. Preserve explicit inference failure behavior. Do not change weights, fingerprints, evaluated input encoding, or active adapter policy as incidental cleanup.

## Tests and implementation

- For behavior changes, require a regression test at the affected boundary. Identify what would fail if the fix were removed. Cover applicable edge cases: invalid input, an exhausted budget, a partial batch failure, or an incompatible checkpoint.
- Prefer assertions on exact wire shapes, request counts, ordering, and usage over happy-path smoke tests. Require model-backed checks when a change depends on inference or a checkpoint. Prose-only changes do not need runtime tests.
- Prefer the smallest direct change that preserves validation, explicit error handling, and observability. Flag speculative abstractions, silent fallbacks, and unnecessary dependencies.
