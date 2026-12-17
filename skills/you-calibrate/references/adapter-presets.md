# Reflex Search caller defaults

Pass the actual consuming model as `ExecuteContext.caller_model` in the Rust SDK. On stdio, the host can supply its model slug in `_meta["you/adapter"]`. Do not put a model name or a signed token in tool arguments. The same preset applies to search and extraction. Use `identity` explicitly for a paired control; this keeps the Reflex Search ranker, compact extraction and host progress handling.

| Correction selected | Caller slugs |
|---|---|
| Worth residual | `deepseek-v4.1-flash`, `glm-5.3`, `glm-5.4`, `kimi-k3`, `minimax-m3`, `qwen3.8-flash` |
| Worth residual with an offline contrast edit | `beam-501b-a23b`, `kimi-k3.1-pro` |
| Policy only | `deepseek-v4-pro`, `glm-5.3-flash` |
| Policy and worth residual | `mercury-3`, `qwen3.8-max`, `qwen4-max` |

Other callers use identity, including `gpt-oss-120b`, `muse-ember-1.0`, `muse-spark-1.3` and `muse-wonder-1.0`. The defaults were selected retrospectively on a discovery panel, not independently confirmed. Test against identity on your own held-out tasks.

`you-calibrate` fits one supervised residual at a time. It does not recreate the offline policy search, edit a preset, or stack a token on a default. A null token means no new correction was issued. Use explicit identity if you want to suppress the default.