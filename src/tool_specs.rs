//! Canonical Reflex tool descriptions, `inputSchema`, `outputSchema`, and multi-protocol wire projections.
//!
//! All four wire formats (`Mcp`, `OpenAiChat`, `OpenResponses`, and `AnthropicMessages`) are projected
//! from a single Rust source of truth so model-facing tool descriptions and parameter schemas never drift.

use crate::schemas::{
    CalibrateInput, CalibrateOutput, FanoutExtractInput, FanoutExtractOutput, FanoutSearchInput,
    FanoutSearchOutput,
};
use schemars::{JsonSchema, schema_for};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

pub const YOU_SEARCH_TOOL_NAME: &str = "you-search";
pub const YOU_EXTRACT_TOOL_NAME: &str = "you-extract";
pub const YOU_CALIBRATE_TOOL_NAME: &str = "you-calibrate";

pub const REFLEX_SEARCH_TOOL_NAME: &str = YOU_SEARCH_TOOL_NAME;
pub const REFLEX_EXTRACT_TOOL_NAME: &str = YOU_EXTRACT_TOOL_NAME;

pub const YOU_SEARCH_TITLE: &str = "You.com Parallel Web & Knowledge Search";
pub const YOU_EXTRACT_TITLE: &str = "You.com Parallel Web & PDF Extract with Intent Scoring";
pub const YOU_CALIBRATE_TITLE: &str =
    "Stateless ZDR System 1 Adapter Calibration (`X-YDC-Adapter`)";

pub const REFLEX_SEARCH_TITLE: &str = YOU_SEARCH_TITLE;
pub const REFLEX_EXTRACT_TITLE: &str = YOU_EXTRACT_TITLE;

pub const YOU_SEARCH_DESCRIPTION: &str = concat!(
    "Run parallel web and knowledge sub-queries in one round and receive a single deduplicated, relevance-ranked `evidence` list scored against your `intent`, plus stateless state (`round`, `turn`, `next_round`, `next_turn`) and routing guidance (`next_step`, `recommended_difficulty_next_round`, `recommended_extract_urls`, and `suggested_exclude_domains`).\n>\n",
    "How to use `you-search` across rounds:\n",
    "- Always call `you-search` at `round: 1` before answering factual, financial, clinical, legal, or time-sensitive tasks (skip `round: 1` search only when extracting an exact URL from the prompt or a deterministic canonical registry URL).\n",
    "- On `round: 1`: omit `perceived_difficulty` and issue `3–4` complementary sub-queries covering distinct facets or entities (Round 1 runs at `\"medium\"` breadth, up to `4` parallel sub-queries).\n",
    "- Follow `next_step`: when `answer`, cite returned evidence directly; when `read`, pass `recommended_extract_urls` (each with a focused `document_intent`, plus `round: next_round` and `turn: next_turn`) to `you-extract` in parallel.\n",
    "- On `round >= 2`: pass `round: next_round`, `turn: next_turn`, adopt `recommended_difficulty_next_round` (`\"easy\"` `1–2`, `\"medium\"` `3–4`, or `\"hard\"` `5–12` sub-queries), refine query phrasings, and pass `suggested_exclude_domains` into `exclude_domains` to surface fresh independent sources."
);

pub const YOU_EXTRACT_DESCRIPTION: &str = concat!(
    "Fetch full markdown/HTML from 1–6 public webpage or PDF URLs concurrently in a single call, centering each document BM25 window on its `document_intent` (`<= 16,000` total chars per batch) and returning stateless state (`round`, `turn`, `next_round`, `next_turn`), `intent_match_score` (`0..1`), `meets_intent`, and an optional recovery `hint` per document.\n>\n",
    "How to use:\n",
    "- Pass URLs from `recommended_extract_urls`, literal prompt URLs, or deterministic canonical registry URLs (such as `clinicaltrials.gov/study/NCT...`, `law.cornell.edu/ucc/...`, or `sec.gov` EDGAR feeds) together in `requests`.\n",
    "- Do NOT guess non-canonical deep paths or extract bare domain homepages (`https://example.com/`) to locate subpages — run `you-search` with `site:example.com` first, or follow `results[].hint.suggested_query` when returned.\n",
    "- Set a specific `document_intent` on each URL stating the exact fact, table, quote, or claim sought; distant uncovered query terms automatically unlock dual disjoint BM25 windows on long filings."
);

pub const REFLEX_SEARCH_DESCRIPTION: &str = YOU_SEARCH_DESCRIPTION;
pub const REFLEX_EXTRACT_DESCRIPTION: &str = YOU_EXTRACT_DESCRIPTION;

pub const YOU_CALIBRATE_DESCRIPTION: &str = concat!(
    "Fit a compact `< 4 KB` `int8` HMAC-SHA256 signed `rxa1.*` adapter token in RAM from development-split `rollouts[]` (Option A), structured `items[]` (Option B), or `cases[]` (`<= 8 MB` total, zero bytes persisted server-side), warm-starting on `base_adapter` and gating graduation via 5-fold stratified CV + 95% Wilson.\n>\n",
    "How to use `you-calibrate`:\n",
    "- Pass `rollouts` (`20–100` graded non-holdout trajectories) to fit all 3 System 1 heads (`worth_reading`, `extract_relevance`, `next_step_stop`) and bidirectional trajectory policy knobs (`round2_hard_ceiling`, `round3_max_extract_urls`, `doc_meets_intent_floor`, `min_answer_round`, `broad_taper_round`) jointly with provenance- & censoring-aware credit assignment.\n",
    "- Pass `base_adapter` (such as `\"glm-5.4\"`, `\"qwen3.8-flash\"`, `\"qwen4-max\"`, `\"minimax-m3\"`, or `\"identity\"`) to warm-start residual shrinkage (`w = w_prior + delta_w`) from the loaded `v0.4.6` artifact adapter and require 5-fold CV to beat that prior.\n",
    "- When `graduated === true`, configure `adapter_token` in your MCP client HTTP header `X-YDC-Adapter` (or `REFLEX_ADAPTER` on stdio) for `0` LLM context token overhead; when `graduated === false`, keep `fallback_adapter_token` or universal `v0.4.6` base heads."
);

/// Wire projection format for tool definitions exported by `reflex-search`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "format", rename_all = "snake_case")]
pub enum ToolProjection {
    /// Model Context Protocol `tools/list` (`inputSchema` + `outputSchema` + `annotations`).
    Mcp,
    /// OpenAI Chat Completions `tools[]` (`{ type: "function", function: { name, description, parameters, ... } }`).
    /// `include_output_schema` defaults to `false` for strict upstream LLM APIs and may be set `true` for SDK inspection.
    OpenAiChat {
        #[serde(default)]
        include_output_schema: bool,
    },
    /// OpenAI Responses / OpenResponses flat `FunctionTool` (`{ type: "function", name, description, parameters, ... }`).
    /// `include_output_schema` defaults to `false` for strict upstream APIs and may be set `true` for SDK inspection.
    OpenResponses {
        #[serde(default)]
        include_output_schema: bool,
    },
    /// Anthropic Messages API `/v1/messages` `tools[]` (`{ name, description, input_schema }`).
    /// `output_schema` is always omitted because `api.anthropic.com` rejects unknown tool keys with HTTP 400.
    AnthropicMessages,
}

/// Canonical, protocol-neutral contract for a single Reflex tool.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanonicalToolContract {
    pub name: &'static str,
    pub title: &'static str,
    pub description: &'static str,
    pub input_schema: Value,
    pub output_schema: Value,
    pub read_only_hint: bool,
    pub destructive_hint: bool,
    pub open_world_hint: bool,
}

fn populate_const_tag_descriptions(val: &mut Value) {
    match val {
        Value::Object(map) => {
            if let Some(c) = map
                .get("const")
                .and_then(Value::as_str)
                .map(ToString::to_string)
                && !map.contains_key("description")
            {
                map.insert(
                    "description".to_string(),
                    json!(format!("Variant discriminator tag (`\"{c}\"`).")),
                );
            }
            for v in map.values_mut() {
                populate_const_tag_descriptions(v);
            }
        }
        Value::Array(arr) => {
            for v in arr {
                populate_const_tag_descriptions(v);
            }
        }
        _ => {}
    }
}

fn inline_and_flatten_node(val: &mut Value, defs: &Map<String, Value>, strip_nulls: bool) {
    if let Some(ref_str) = val
        .as_object()
        .and_then(|o| o.get("$ref"))
        .and_then(Value::as_str)
        .map(ToString::to_string)
    {
        let def_key = ref_str
            .strip_prefix("#/$defs/")
            .or_else(|| ref_str.strip_prefix("#/definitions/"));
        if let Some(dk) = def_key
            && let Some(mut resolved) = defs.get(dk).cloned()
        {
            if let (Some(orig_obj), Some(res_obj)) = (val.as_object(), resolved.as_object_mut()) {
                if let Some(desc) = orig_obj.get("description") {
                    res_obj.insert("description".to_string(), desc.clone());
                }
                if let Some(def_v) = orig_obj.get("default") {
                    res_obj.insert("default".to_string(), def_v.clone());
                }
                res_obj.remove("title");
            }
            *val = resolved;
        }
    }

    match val {
        Value::Object(map) => {
            for v in map.values_mut() {
                inline_and_flatten_node(v, defs, strip_nulls);
            }
            if strip_nulls {
                if let Some(fmt_s) = map.get("format").and_then(Value::as_str)
                    && matches!(
                        fmt_s,
                        "uint8" | "uint16" | "uint32" | "uint64" | "uint" | "int32" | "int64"
                    )
                {
                    map.remove("format");
                }
                if let Some(Value::Array(ta)) = map.get("type").cloned() {
                    let non_null: Vec<Value> = ta
                        .into_iter()
                        .filter(|x| x.as_str() != Some("null"))
                        .collect();
                    if non_null.len() == 1 {
                        map.insert("type".to_string(), non_null.into_iter().next().unwrap());
                    } else {
                        map.insert("type".to_string(), Value::Array(non_null));
                    }
                }
                for comb in ["anyOf", "oneOf"] {
                    if let Some(Value::Array(branches)) = map.get(comb).cloned() {
                        let non_null: Vec<Value> = branches
                            .into_iter()
                            .filter(|b| {
                                b.as_object()
                                    .and_then(|o| o.get("type"))
                                    .and_then(Value::as_str)
                                    != Some("null")
                            })
                            .collect();
                        if non_null.len() == 1
                            && let Some(sub_obj) = non_null[0].as_object()
                        {
                            map.remove(comb);
                            let outer_desc = map.get("description").cloned();
                            let outer_def = map.get("default").cloned();
                            for (sk, sv) in sub_obj {
                                if sk == "title" {
                                    continue;
                                }
                                map.insert(sk.clone(), sv.clone());
                            }
                            if let Some(d) = outer_desc {
                                map.insert("description".to_string(), d);
                            }
                            if let Some(df) = outer_def {
                                map.insert("default".to_string(), df);
                            }
                        }
                    }
                }
            }
        }
        Value::Array(arr) => {
            for v in arr {
                inline_and_flatten_node(v, defs, strip_nulls);
            }
        }
        _ => {}
    }
}

fn clean_object_schema<T: JsonSchema>(strip_nulls: bool) -> Value {
    let mut val = serde_json::to_value(schema_for!(T)).expect("valid JsonSchema");
    populate_const_tag_descriptions(&mut val);
    let mut defs = Map::new();
    if let Some(obj) = val.as_object_mut() {
        obj.remove("$schema");
        if let Some(Value::Object(d)) = obj.remove("$defs") {
            defs.extend(d);
        }
        if let Some(Value::Object(d)) = obj.remove("definitions") {
            defs.extend(d);
        }
        obj.entry("type".to_string())
            .or_insert_with(|| json!("object"));
    }
    inline_and_flatten_node(&mut val, &defs, strip_nulls);
    val
}

pub fn canonical_search_contract() -> CanonicalToolContract {
    CanonicalToolContract {
        name: YOU_SEARCH_TOOL_NAME,
        title: YOU_SEARCH_TITLE,
        description: YOU_SEARCH_DESCRIPTION,
        input_schema: clean_object_schema::<FanoutSearchInput>(true),
        output_schema: clean_object_schema::<FanoutSearchOutput>(false),
        read_only_hint: true,
        destructive_hint: false,
        open_world_hint: true,
    }
}

pub fn canonical_extract_contract() -> CanonicalToolContract {
    CanonicalToolContract {
        name: YOU_EXTRACT_TOOL_NAME,
        title: YOU_EXTRACT_TITLE,
        description: YOU_EXTRACT_DESCRIPTION,
        input_schema: clean_object_schema::<FanoutExtractInput>(true),
        output_schema: clean_object_schema::<FanoutExtractOutput>(false),
        read_only_hint: true,
        destructive_hint: false,
        open_world_hint: true,
    }
}

pub fn canonical_calibrate_contract() -> CanonicalToolContract {
    CanonicalToolContract {
        name: YOU_CALIBRATE_TOOL_NAME,
        title: YOU_CALIBRATE_TITLE,
        description: YOU_CALIBRATE_DESCRIPTION,
        input_schema: clean_object_schema::<CalibrateInput>(true),
        output_schema: clean_object_schema::<CalibrateOutput>(false),
        read_only_hint: true,
        destructive_hint: false,
        open_world_hint: true,
    }
}

pub fn canonical_tool_contracts(include_calibrate: bool) -> Vec<CanonicalToolContract> {
    let mut v = vec![canonical_search_contract(), canonical_extract_contract()];
    if include_calibrate {
        v.push(canonical_calibrate_contract());
    }
    v
}

impl CanonicalToolContract {
    pub fn project(&self, projection: ToolProjection) -> Value {
        match projection {
            ToolProjection::Mcp => json!({
                "name": self.name,
                "title": self.title,
                "description": self.description,
                "inputSchema": self.input_schema,
                "outputSchema": self.output_schema,
                "annotations": {
                    "readOnlyHint": self.read_only_hint,
                    "destructiveHint": self.destructive_hint,
                    "openWorldHint": self.open_world_hint,
                }
            }),
            ToolProjection::OpenAiChat {
                include_output_schema,
            } => {
                let mut fn_obj = Map::new();
                fn_obj.insert("name".to_string(), json!(self.name));
                fn_obj.insert("description".to_string(), json!(self.description));
                fn_obj.insert("parameters".to_string(), self.input_schema.clone());
                if include_output_schema {
                    fn_obj.insert("output_schema".to_string(), self.output_schema.clone());
                }
                json!({
                    "type": "function",
                    "function": Value::Object(fn_obj),
                })
            }
            ToolProjection::OpenResponses {
                include_output_schema,
            } => {
                let mut obj = Map::new();
                obj.insert("type".to_string(), json!("function"));
                obj.insert("name".to_string(), json!(self.name));
                obj.insert("description".to_string(), json!(self.description));
                obj.insert("parameters".to_string(), self.input_schema.clone());
                if include_output_schema {
                    obj.insert("output_schema".to_string(), self.output_schema.clone());
                }
                Value::Object(obj)
            }
            ToolProjection::AnthropicMessages => json!({
                "name": self.name,
                "description": self.description,
                "input_schema": self.input_schema,
            }),
        }
    }
}

/// Projects Reflex tool contracts (`you-search`, `you-extract`, and optionally `you-calibrate`)
/// into the requested wire format (`Mcp`, `OpenAiChat`, `OpenResponses`, or `AnthropicMessages`).
pub fn project_tool_contracts(projection: ToolProjection, include_calibrate: bool) -> Value {
    Value::Array(
        canonical_tool_contracts(include_calibrate)
            .into_iter()
            .map(|c| c.project(projection))
            .collect(),
    )
}
