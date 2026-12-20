# Evaluate one proposed change

## Compare behavior without fitting

Use an approved set of tasks. Before viewing results, record:

- **Question:** What should change for which caller? Name one alternative explanation and one observation that would disprove the hypothesis.
- **Setup:** Record caller/version, host and server versions, instructions, tool schemas, budgets, sampling, permissions, cache settings and verified adapter route. Mark unavailable details unknown. Keep local and remote results separate unless the deployment itself is the intervention.
- **Design:** Assign whole task families to diagnostic, fit, calibration and untouched confirmation sets before grading. Pair by task, randomize order and repeat the baseline. Keep the same progress handling across arms. If progress is the suspected issue, compare the original and corrected host first.
- **Decision:** Choose a success measure, minimum benefit, regression and cost limits, and a rejection condition. Account for multiple comparisons when testing several hypotheses.

On MCP, a change might be a clearer `document_intent` or a different way of presenting read guidance. In a core integration it might be a host state fix. Test one change at a time. Keep scheduling and completion decisions in the host.

Check the mechanism on fixed inputs before measuring benefit: **eligible decision → changed passages or extraction decisions → changed action → better evidence → better answer**. State which steps were visible. Compare protected controls and inspect exact passages. A server-reported route alone does not prove that a correction helped.

Report task counts, scheduled successes, missing outcomes, grading disagreements, supported claims, searches, pages, latency and cost. Show completed-only results separately. Average repeats within each task and estimate uncertainty across independent task families. Retain the existing configuration if the evidence is weak.

## Additional steps for supervised fitting

Only proceed after the [contract and authorization checks](contract.md). Evaluation-only traces can motivate hypotheses, not supply training labels, examples or tuned cutoffs.

1. Capture the exact decision input, not a reconstructed result list. Keep a protected mapping to its task root and caller. Don't log credentials or adapter tokens.
2. Ask a reviewer to judge the target directly. For `worth_reading`, would opening this specific web finalist be useful given the objective and the other candidates? For `extract_relevance`, does the selected Markdown directly satisfy the document intent? Require an explicit yes or no. Exclude unresolved cases. Keep reviewer identities and explanations out of model inputs.
3. Serialize each snapshot as `text`. For caller-specific extraction pass `caller_model` and mark each case `split: "fit"` or `split: "validation"`. Keep the same nonempty `group_id` for every decision from one root. Do not submit final confirmation cases. Never duplicate a snapshot across groups. Omit `weight` for unit weight. A missing grade, skipped document, timeout, citation choice or whole-task outcome is not a negative label.
4. Have the authorized host check `graduated` and `adapter_token`. A null token means no correction was issued. If issued, compare against the current default and repeated, verified identity controls on matched held-out tasks. If the host cannot apply or verify the correction, report that limitation rather than claiming a benefit.
5. Require independent confirmation before recommending deployment. Do not change live settings during evaluation.
