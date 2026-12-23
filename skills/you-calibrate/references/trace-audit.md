# Audit a Reflex Search trace

For one authorized task, compare the facts requested, evidence shown to the model, subsequent reads and final claims. Distinguish a missing source from a missed passage or an unsupported conclusion. Record actual dispatch separately from generation of tool arguments. Same-turn calls need not overlap on the wire.

## Optional local audit

Use only reviewed local code and authorized traces. Never send tokens or private transcripts to a remote fitting service. From the SDK checkout:

```sh
python3 skills/you-calibrate/scripts/audit.py /path/to/trajectories.jsonl > audit.json
```

Supply one completed trace per line. Use one frozen configuration per arm and caller: `I` identity, `P` current preset, optionally `R` identity repeat and `C` independently qualified challenger. Use `light` or `deep` for `band`. Match attempt numbers across arms. A minimal input:

```json
{"model":"reader-v1","arm":"I","root":"example-1","band":"deep","attempt":1,"outcome":{"wallMs":180,"trajectory":[{"type":"tool_call","name":"you-search","turn":1,"durationMs":40}],"reflexCalls":[{"name":"you-search","arguments":{"query":"release date","intent":"verify the release date"},"durationMs":40,"structuredContent":{"evidence":[]}}]}}
```

Keep calls in event order with the same names and durations. For extraction, include `structuredContent.results` with the exact URL, document intent, extraction status, markdown and intent score. The script aggregates completed traces by model, arm and band. `matched` requires identity, preset and every other arm observed for that model on the same root, band and attempt. Check against the schedule independently: it cannot detect an entirely missing arm.

- `parallel` counts turns with multiple searches; verify actual overlap from timestamps.
- `dup_query` counts repeated whitespace-normalized terms, not duplicate effective requests. Compare filters before diagnosing waste.
- `repeat` and `changed` count successful nonempty reads of the same exact URL with a previously seen or new intent. They do not measure billing.
- `near_floor` counts scores in [0.41, 0.46), not verified changes to acceptance. Compare actual outcomes on identical inputs and separate label changes from evidence changes.

Do not infer answer quality from these counts. Report all scheduled failures separately and evaluate correctness, support and citation validity independently.
