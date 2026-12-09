# System-2 Archetypes, `base_adapter` Warm-Starting, & Graduation Diagnostics

## 1. Three System-2 Search/Extract Archetypes

Empirical evaluation across all `17` publicly listed You.com Inference Router models (`https://you.com/product/inference-router/models`, including `glm-5.4`) shows that different System-2 models exhibit opposite failure modes on the same universal System-1 thresholds:

| Archetype | Typical Symptom in Logs | What `you-calibrate` Tunes Automatically (`v0.4.6`) | `v0.4.6` Active / `identity` Examples |
| :--- | :--- | :--- | :--- |
| **1. Compulsive Over-Searchers** | High accuracy when finishing in `< max_turns`, but hits `turns_used >= max_turns` on `20%–50%` of tasks chasing marginal snippets | Tightens `worth_reading` / `extract_relevance`, caps `round3_max_extract_urls = 1`, lowers `round2_hard_ceiling` (`7–8`), and sets `broad_taper_round` (`5–6`) | Active: `qwen3.8-flash`, `kimi-k3.1-pro`, `muse-wonder-1.0` |
| **2. Premature Snippet-Skimmers** | Stops in `2–6` turns with `0` `reflex-extract` calls on `15%–30%` of tasks, guessing from short snippets | Boosts `worth_reading`, raises `round3_max_extract_urls` (`2`), lowers `doc_meets_intent_floor` (`0.41`), and sets `min_answer_round` (`3–4`) | Active: `minimax-m3` |
| **3. Balanced Synthesizers (`identity`)** | Strong multi-hop synthesis directly on `v0.4.6` RLCD+WSP base heads without extra probability shift | Explicit `identity` in `calibration.json` bypasses `consensus_shift` (`0` probability shift; 5-fold CV keeps `identity` unless a custom harness residual beats it) | `identity`: `glm-5.4`, `qwen4-max`, `glm-5.3`, `glm-5.3-flash`, `deepseek-v4.1-flash`, `qwen3.8-max`, `kimi-k3`, `muse-spark-1.3`, `muse-ember-1.0`, `beam-501b-a23b`, `deepseek-v4-pro`, `mercury-3`, `gpt-oss-120b` |

---

## 2. How `base_adapter` Residual Warm-Starting Works

- **Known Model + Unknown/Custom Harness:** Pass `base_adapter: "<model-slug>"` (or a signed `rxa1.*` token read from `reflex://adapters/model/<slug>` or `https://huggingface.co/youdotcom/reflex-search`). `you-calibrate` resolves the loaded `v0.4.6` artifact adapter first (`calibration.json["model_adapters"]`), evaluates prior probabilities $p_{\text{prior}}(z)$ from `base_adapter`, fits only your harness's residual $\Delta w$ with L2 shrinkage toward $w_{\text{prior}}$, and requires 5-fold CV + 95% Wilson to **beat `base_adapter`**—returning `fallback_adapter_token` (`base_adapter`) intact if your sample is too small to improve upon it.
- **Unknown Model + Unknown Harness:** Omit `base_adapter`. `you-calibrate` starts from universal `v0.4.6` base heads and fits both bidirectional trajectory policy overrides (`round2_hard_ceiling`, `round3_max_extract_urls`, `doc_meets_intent_floor`, `min_answer_round`, `broad_taper_round`) and `int8`-quantized `768`-d linear residuals from scratch.

---

## 3. Reading `cv_report` & Wire Footprint

- **Wire size (`~3.4–3.9 KB`):** Symmetric per-vector `int8` (`q_i8` + `scale`) packs all 3 calibrated heads (`worth_reading`, `extract_relevance`, `next_step_stop`) + the OOD unit centroid + bounded policy overrides under `4,096` bytes so HTTP/2 HPACK indexes `X-YDC-Adapter` after the first request on a connection (`< 0.0007` probability delta vs. `fp32`).
- **OOD Safety (`nn_floor`):** If a future production query embeds outside your calibration domain (`cosine(z, centroid) < nn_floor`), Reflex automatically falls back to universal `v0.4.6` base heads.
