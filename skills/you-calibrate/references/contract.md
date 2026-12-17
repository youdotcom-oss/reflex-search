# Runtime contract check

Check the actual server build, advertised schema, runtime guard, fingerprint, and a negative fixture. Stop if unclear. Historical documentation can disagree with the executing build. A local diagnostic is not a token-generation endpoint.

## Reflex Search v0.5.0 · SDK v0.7.0

The `d0-v1` fitter with `d0:` fingerprint takes 1–300 `cases` of one target. Each needs nonempty `group_id`, Boolean `outcome`, matching `doc_kind`, and `text` containing the exact serialized payload below. Optional weight 0.1–5. Use trusted, model-attributable utility judgments, not model recommendations. Never infer utility from extraction, noncitation, a passing task, the last search or missing data.

|target|doc_kind|payload encoded as JSON string in text|
|---|---|---|
|worth_reading|search_hit|Object with `context` (complete captured Gate2Context) and `candidate_id` (web finalist in that exact list)|
|extract_relevance|extracted_doc|Exact displayed DocToScore with successful extraction, objective and selected Markdown|

No synthesized list from a response, fabricated activations, `rollouts`, `items`, `base_adapter`, `preset_base`, `policy_overrides` or stopping labels. **This fitter does not mint policy-only challengers.** Those require a separate local experimental configuration. If source captures are absent, stop at diagnosis. Segregate per caller and harness externally. Do not transmit study cases to a public service.

The runtime attempts fitting at ≥60 cases, ≥10 groups and ≥5 examples of each class. Five grouped folds evaluate the quantized correction; Brier delta ≤−.003, ECE ≤.08 and group-win Wilson lower bound ≥.52 are internal checks only. Validate classes per fold, independent calibration, fingerprint, token size <4 KiB, correct transport and held-out action effects. A null token leaves defaults unchanged; pass explicit identity for a control. Never put tokens in agent-visible arguments, prompts or logs.

Only the Reflex Search bundle is supported. Do not use tokens issued for another fingerprint. See [caller defaults](adapter-presets.md) and the [evaluation template](eval-and-grader-template.md).
