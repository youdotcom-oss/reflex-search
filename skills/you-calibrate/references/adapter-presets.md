# Reflex Search caller defaults

These defaults describe the bundled checkpoint, not a guarantee about every deployment. Use the model that consumes the evidence, not the grading model.

- **Embedded SDK:** The host supplies `ExecuteContext.caller_model` for built-in selection. A user-supplied custom adapter belongs in `ExecuteContext.adapter_token`.
- **Reference stdio:** The host can set `params._meta["you/adapter"]` on search and extraction. This is trusted request metadata, not a model argument.
- **Remote MCP:** Check the service's documented controls. The server may resolve the caller itself, restrict metadata or expose no selection control. Don't assume a generic MCP client can set a preset. Ask the operator for the effective route if needed.

Keep custom adapters out of prompts, logs and reports. Verify `adapter_applied` and `adapter_stale` where available. Omission is not necessarily identity.

**Compare one caller at a time.** Search selects whole passages without applying neural worth corrections. The pinned model includes ten caller-specific extraction heads in `calibration.json`. These heads adjust relevance scores and can move a document across its acceptance threshold. Custom adapters replace the selected preset for the request and require no signing secret. Verify evidence and decisions separately from route labels.

For iterative tuning, keep identity and the current preset as separate controls. Change one setting at a time on that caller's discovery tasks. Freeze the candidate before evaluating on different questions. Keep the existing configuration if the gain doesn't transfer or another quality check regresses. Don't adopt an average winner across callers.

The following models have a zero-intercept extraction correction: `deepseek-v4.1-flash-1214`, `deepseek-v4.1-flash-1017`, `ergo-1.0`, `deepseek-v4.1-flash`, `beam-501b-a23b`, `glm-5.3`, `glm-5.4`, `kimi-k3`, `kimi-k3.1-pro` and `minimax-m3`. The dated DeepSeek IDs are separate presets. The comparison measured extraction preferences, not an improvement in final answers.

| Original checkpoint correction | Caller slugs |
|---|---|
| Worth residual | `deepseek-v4.1-flash`, `glm-5.3`, `glm-5.4`, `kimi-k3`, `minimax-m3`, `qwen3.8-flash` |
| Worth residual with an offline contrast edit | `beam-501b-a23b`, `kimi-k3.1-pro` |
| Policy only | `deepseek-v4-pro`, `glm-5.3-flash` |
| Policy and worth residual | `mercury-3`, `qwen3.8-max`, `qwen4-max` |

Other callers use identity, including `gpt-oss-120b`, `muse-ember-1.0`, `muse-ember-1.1`, `muse-spark-1.3` and `muse-wonder-1.0`. The original checkpoint selections were retrospective. Test against identity on your own held-out tasks.

`you-calibrate` with `caller_model` compares extraction candidates against the in-memory default and identity. The host must select any winning token explicitly; it replaces rather than stacks on the default. A null token means no new correction was issued. Use explicit identity to suppress the default.