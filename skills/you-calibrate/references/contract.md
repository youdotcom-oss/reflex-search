# Calibration contract

## Check access first

- **Embedded SDK:** `ReflexRuntime::calibrate` and the C ABI `calibrate` operation fit in process using the loaded model. They don't fetch training data. A checkout alone is not a running model.
- **Reference stdio:** Check `tools/list` for `you-calibrate`, `caller_model` and the case `split` field. The server requires a configured You.com API key and loaded weights.
- **Remote MCP:** Check operator authorization, supported schemas, retention and adapter transport. Sending a case transmits its contents to that server. A published skill doesn't imply the fitting tool is enabled.

Use a trusted host that keeps the response private. Tool results can contain private custom adapters. If the client forwards them to an agent or logs them, stop at diagnosis. Never submit credentials, raw traces, customer data without authorization, evaluation-only material or unverifiable labels.

## Caller-specific extraction

The request takes `target: "extract_relevance"`, the exact `caller_model` ID and 1–300 `cases` total (16 MiB request limit). Use one caller and harness per request. Each `text` is the JSON serialization of the exact `DocToScore` passed to the scorer: `url`, `title`, `document_intent`, `extracted: true` and nonempty selected `markdown`. Do not substitute a search hit, full raw page, or a truncated chat rendering. `text` is limited to 131,072 UTF-8 bytes. Optional `weight` (0.1–5, default 1) affects fitting, not the counts used for acceptance.

Shape example only; these two illustrative cases cannot graduate:

```json
{
  "target": "extract_relevance",
  "caller_model": "reader-v1",
  "cases": [
    {
      "split": "fit", "group_id": "notice-a", "doc_kind": "extracted_doc", "outcome": true,
      "text": "{\"url\":\"https://example.org/notice\",\"title\":\"Notice\",\"document_intent\":\"Find the deadline\",\"extracted\":true,\"markdown\":\"Applications close on 30 June.\"}"
    },
    {
      "split": "validation", "group_id": "report-b", "doc_kind": "extracted_doc", "outcome": false,
      "text": "{\"url\":\"https://example.org/report\",\"title\":\"Report\",\"document_intent\":\"Find the annual total\",\"extracted\":true,\"markdown\":\"Results will be published next month.\"}"
    }
  ]
}
```

- Assign related tasks to a single nonempty `group_id`. Split by family before labeling. `split` defaults to `fit`; explicitly reserve `validation`. Never repeat a decision input. Groups and document URLs must not cross splits. Keep all intents for each canonical HTTP(S) document in one group, even in discovery. Ordinary anchors share a document; hash routes do not. Check semantic and mirrored-source overlap yourself.
- Each split needs at least 60 usable cases, 10 groups and five outcomes of each class. For `outcome`, label direct support for the intent, not retrieval success, citation, a passing answer or the system's own prediction. Exclude uncertain judgments and failures. If using caller preference rather than independent verification, report it as preference only.
- Five grouped discovery folds compare decoded INT8 candidates to identity and the exact caller's loaded preset (identity for unrecognized callers). The fitter tries a zero-intercept directional residual, a within-group contrast on 32 selected dimensions, temperature and document floor. `discovery.path` rows give those four settings in order. Selection uses discovery only. It is not a replay of the offline training campaign.
- For both discovery and independent validation, require at least **one percentage point** more correct document decisions than each control. No fewer true positives or true negatives, no worse Brier score, and no more than three percentage points of acceptance drift from identity. These are sample checks, not significance tests. A validation failure is a veto, not permission to tune on those cases.

Check errors first, then `structuredContent` (SDK `structured_content`). The `encoder_fingerprint` identifies the encoder used by the [Reflex Search model](https://huggingface.co/youdotcom/reflex-search). Inspect `cv_report.status`, split counts, discovery and validation metrics when available. Missing evidence or a failed gate gives `graduated: false` and a null token. A passing `adapter_token` is a custom adapter under 4 KiB. Save it on the client and pass it unchanged in `ExecuteContext.adapter_token` or MCP `params._meta["you/adapter"]` for each intended request. The SDK does not bind it to an account, store it or activate it automatically.

A compatible runtime understands `rxp1` and uses the same encoder fingerprint. It needs no signing secret. It checks the vector dimensions, scaling and allowed scoring parameters. The token is neither encrypted nor proof of who produced it or whether validation passed. Treat it as private, untrusted scoring data. Check for `adapter_applied: "custom"`; invalid or stale inputs yield a warning and base behavior. Confirm answer quality separately using the [evaluation template](eval-and-grader-template.md).

## Single-head calibration

Omitting `caller_model` selects the grouped fitter; do not include validation rows. It checks five-fold Brier delta ≤ −0.003, ECE ≤ 0.08 and group-win Wilson lower bound ≥ 0.52, not gains against a caller preset. Its report may be null for insufficient data. `worth_reading` with `doc_kind: "search_hit"` requires a serialized complete captured `context` and `candidate_id` for a web finalist. That is an offline checkpoint experiment: Live search does not generate these inputs or use this head. Never reconstruct the inputs from search results. Rollouts, `base_adapter`, `policy_overrides` and stopping labels are not accepted.
