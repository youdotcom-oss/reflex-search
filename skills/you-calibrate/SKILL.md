---
name: you-calibrate
description: Diagnose how a specific consuming model and harness use Reflex you-search and you-extract, propose and test tool-use adapters, or fit a verified calibration token. Use for trace analysis, repeated searches, premature answers, excessive reading, timeouts, or model-specific search behavior even when a token was not requested.
license: MIT
compatibility: Local audit uses Python 3.10+ and SQLite. Token fitting depends on the installed Reflex runtime and its exact calibration contract.
---

# Calibrate Reflex from observed behavior

Optimize **how this model uses these tools in this harness**. The output may be a harness fix, one policy experiment, a learned residual, or no change. A signed token is not the goal. Never select a strategy from the model name alone.

## 1. Freeze the unit and evidence

Record consuming model/version (not judge), system/tool instructions, sampling, effective budgets, harness, server fingerprint, policy and cache settings. Split task families into diagnostic, fit, calibration and untouched confirmation before looking at outcomes. Respect authorized uses: evaluation-only traces can motivate hypotheses, not supply labels, examples or tuned cutoffs. Confirm permission and budget before new live runs. Keep artifacts local and access restricted; omit secrets, raw queries and documents from reports.

Run explicit identity twice, paired by task with randomized order. Reconcile planned IDs, graded trajectories and stage-specific failures. No trace for an error means behavior unknown, not zero calls. Keep task failures in scheduled metrics but never turn a timeout into a negative training case.

## 2. Audit the interaction before proposing a knob

Use [trace format and metrics](references/trace-audit.md) and run from the skill directory:

```sh
umask 077
python3 scripts/audit.py /path/to/trajectories.jsonl > audit.json
```

For each model separately compare deep vs light, both identity runs and any treatment. Trace one decision through **available evidence → Reflex advice → next agent action → new evidence → outcome**. Inspect contrasting roots with the same behavior but different outcomes, not just failures. Count distinct roots and show denominators. Report missing events, parallel waves and whether effects recur across both controls. Audit duration by stage before attributing timeouts. Do not publish example text without permission.

**Block attribution on unequal progress.** Compare explicit arguments, host wave, effective round, historical query/URL counters, model preset and adapter fingerprint. The local preflight flags round asymmetries; no flag proves parity. Replay the same inputs, including stale/missing round, concurrent searches, empty results and changed objectives. Hold progress handling identical between arms: the host should advance once per sequential search wave, not per concurrent RPC. If a fix is needed, compare old identity to corrected identity *first*. Never insert a policy only to get host progress. A single field may switch additional logic.

## 3. Write one falsifiable experiment per model

Before viewing challenger outcomes, record: model+harness, behavior and opportunities in I and R, competing explanation, exact trigger, one intervention, predicted action change, quality/cost guardrails, and rejection condition. Label tests as existing policy, new runtime capability or harness change. Examples:

- **Repeated searches after answer/stop:** inspect whether later searches cover new facets. If redundant, test a bounded taper for broad research; if the agent ignores the signal, test the host's presentation instead. Never suppress unverified facts.
- **Read advice without uptake:** distinguish a different source, a new search and ending the task. If the agent already reads an alternative, test URL ordering against verified utility, not a blanket minimum round. If it stops on insufficient snippets, test the first-round sufficiency threshold alone.
- **High extraction volume:** separate exact URL+objective repeats from productive new objectives. Test batching independent reads or more selective recommendations. Preserve changed-intent rereads and freshness/ZDR behavior.
- **Few eligible opportunities:** avoid a dead knob. Check actual hard second-or-later rounds above a proposed ceiling, available late URLs, scores near the effective document threshold and alternate answer paths. A configured value equal to the default is not an intervention.

Use [contract and test design](references/contract.md) before fitting. Never assume that the deployed tool accepts trajectory policies, a study token or a historical schema.

## 4. Verify mechanism, then benefit

Run fixed-input identity vs one change: require the intended decision to change on eligible cases, no change on protected controls, same encoding work, exact spans and runtime consumption. Track **configured → eligible → recommendation changed → action changed → useful evidence changed → task improved** separately. A resolved adapter ID only proves routing.

Compare the challenger to **both** identity controls on disjoint, authorized tasks. Predeclare minimum benefit, subgroup and timeout safeguards, efficiency bounds, family-level uncertainty and multiple-test correction. Report scheduled and completed-only results separately, root-paired success/score, validated citations, turns, stage latency, tokens, tool SKUs and cost. Never graduate on fewer calls alone. Require independent confirmation before recommending deployment. If evidence is weak, retain identity and say precisely which hypothesis remains untested.
