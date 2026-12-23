//! Canonical Reflex tool descriptions, `inputSchema`, `outputSchema`, and multi-protocol wire projections.
//!
//! All four wire formats (`Mcp`, `OpenAiChat`, `OpenResponses`, and `AnthropicMessages`) are projected
//! from a single Rust source of truth so model-facing tool descriptions and parameter schemas never drift.

use crate::schemas::{ExtractInput, ExtractOutput, SearchInput, SearchOutput};
use schemars::{JsonSchema, schema_for};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

pub const YOU_SEARCH_TOOL_NAME: &str = "you-search";
pub const YOU_EXTRACT_TOOL_NAME: &str = "you-extract";
pub const YOU_CALIBRATE_TOOL_NAME: &str = "you-calibrate";

pub const YOU_SEARCH_TITLE: &str = "You.com Web & Knowledge Search";
pub const YOU_EXTRACT_TITLE: &str = "You.com Parallel Web & PDF Extract with Intent Scoring";
pub const YOU_CALIBRATE_TITLE: &str =
    "Calibrate a Reflex Search residual from verified grouped outcomes";

pub const YOU_SEARCH_DESCRIPTION: &str = r#"Search the web for current information, facts, news, and sources.
>
Best for: current events, facts about people, companies, and organizations, finding primary sources, verifying claims.
Returns: ranked results with URLs and snippets — read them with you-extract before answering; snippets are not page content.
>
Query tips:
- One intent per search, phrased naturally: "effective date of the revised policy" — not a question, not a pile of synonyms.
- Inline filters are mapped automatically: `site:<domain>`, `lang:fr`, `loc:DE`.
- On zero results, don't repeat the query: drop exact-phrase ("quoted") constraints first, then widen — keep domain filters unless the domain itself was wrong. Or read the best prior result with you-extract.
- Use `query` for the search terms and `intent` for the specific evidence this search should find in support of the broader objective.
- For independent facts, entities, or comparisons, issue complementary search calls in parallel within the same turn."#;
pub const YOU_EXTRACT_DESCRIPTION: &str = "Extract focused passages from known webpages or PDFs. Use when you already have a URL and need more than a search highlight. Supply 1–6 URLs together in `requests`, each with a focused `document_intent`.";
pub const YOU_CALIBRATE_DESCRIPTION: &str = "Trusted host only: fit a portable custom adapter from grouped labels, not raw traces. For caller-specific extraction, supply caller_model, target extract_relevance and separate fit and validation groups from one caller. Compares document decisions against identity and the current preset, not final answers. No automatic activation. Protect the returned token. See skill://you-calibrate/references/contract.md.";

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
            // Strict validators can reject Rust integer formats on inputs and outputs.
            // Keep the portable type and bounds; null handling is independent.
            if matches!(
                map.get("format").and_then(Value::as_str),
                Some("uint8" | "uint16" | "uint32" | "uint64" | "uint" | "int32" | "int64")
            ) {
                map.remove("format");
            }
            if strip_nulls {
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
        input_schema: {
            let mut schema = clean_object_schema::<SearchInput>(true);
            schema["required"] = json!(["query", "intent"]);
            schema
        },
        output_schema: clean_object_schema::<SearchOutput>(false),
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
        input_schema: clean_object_schema::<ExtractInput>(true),
        output_schema: clean_object_schema::<ExtractOutput>(false),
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
        input_schema: json!({"type":"object","required":["target","cases"],"additionalProperties":false,
                "properties":{"caller_model":{"description":"Exact caller ID for extraction hill climbing. Omit for single-head calibration without a preset comparison.","type":"string","minLength":1,"maxLength":128},
                "target":{"description":"Use extract_relevance to score page reads. worth_reading is for offline checkpoint experiments only.","type":"string","enum":["worth_reading","extract_relevance"]},
                "cases":{"description":"Direct grouped labels; output counts accepted cases.","type":"array","minItems":1,"maxItems":300,"items":{"type":"object",
                    "required":["doc_kind","text","outcome","group_id"],"additionalProperties":false,
                    "properties":{"split":{"description":"Fit or independent validation. Keep all related cases in one group and split. Validation requires caller_model.","type":"string","enum":["fit","validation"],"default":"fit"},
                    "doc_kind":{"description":"Use search_hit for worth or extracted_doc for relevance.","type":"string","enum":["search_hit","extracted_doc"]},
                    "text":{"description":"Serialized finalist context and candidate_id or the exact displayed DocToScore.","type":"string","minLength":1,"maxLength":131072},"outcome":{"description":"Directly verified outcome for this target.","type":"boolean"},
                    "group_id":{"description":"Common task root kept together during cross-validation.","type":"string","minLength":1},"weight":{"description":"Optional relative importance.","type":"number","minimum":0.1,"maximum":5}}}}}}),
        output_schema: json!({"type":"object","required":["schema_version","graduated","encoder_fingerprint","target","cases","groups","adapter_token","byte_length","cv_report"],
                "properties":{"schema_version":{"description":"Version of the calibration response.","const":"d0-v1"},"graduated":{"description":"Whether the correction passed the grouped validation gates.","type":"boolean"},
                "encoder_fingerprint":{"description":"Checkpoint identity binding the correction.","type":"string"},"target":{"description":"Supervised decision head.","type":"string"},
                "cases":{"description":"Direct grouped labels; output counts accepted cases.","type":"integer"},"groups":{"description":"Distinct task groups.","type":"integer"},"adapter_token":{"description":"Custom adapter for compatible runtimes, null when not graduated. No signing secret or automatic activation.","type":["string","null"]},
                "byte_length":{"description":"Custom adapter length in bytes, otherwise null.","type":["integer","null"]},"cv_report":{"description":"Grouped diagnostics. With caller_model, includes control comparisons and independent validation status. May be null for insufficient grouped cases.","type":["object","null"]}}}),
        read_only_hint: true,
        destructive_hint: false,
        open_world_hint: false,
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
            ToolProjection::Mcp => {
                let mut tool = json!({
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
                });
                if self.name == YOU_SEARCH_TOOL_NAME {
                    let mut schema = clean_object_schema::<crate::search::SearchOverrides>(true);
                    let props = &mut schema["properties"];
                    props["country"]["enum"] = json!(crate::search::SUPPORTED_COUNTRIES);
                    props["language"]["enum"] = json!(crate::search::SUPPORTED_LANGUAGES);
                    tool["_meta"] = json!({(crate::search::SEARCH_META_KEY): {
                        "description":"Trusted tools/call _meta overrides for the query and retry. Host values win. Language, country, include_domains and boost_domains are host-only.",
                        "schema":schema
                    }});
                }
                tool
            }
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
