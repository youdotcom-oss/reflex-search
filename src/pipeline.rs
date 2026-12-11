//! Sans-I/O execution pipeline (`search_plan`/`search_reduce`, `extract_plan`/`extract_reduce`, `calibrate`)
//! shared across Rust `stdio` MCP, Bun HTTP MCP (`/mcp/reflex`), and Python `ydc_grounded_inference` (`web_auto`).

use crate::adapter::{
    AdapterPolicyWire, VerifiedReflexAdapter, expected_fingerprint_for_artifact,
    fit_calibrated_adapter_from_cases_with_artifact, fit_joint_calibrated_adapter_with_artifact,
    resolve_adapter_active_kid, resolve_adapter_hmac_secret,
    resolve_base_adapter_prior_with_artifact, resolve_inbound_reflex_adapter_with_artifact,
};
use crate::bm25::{
    compute_batch_extract_window_budget, select_bm25_judge_snippets,
    select_bm25_window_with_override,
};
use crate::judge::{
    CandidateKnowledgeHit, CandidateWebHit, DocToScore, build_extract_recovery_hint_with_floor,
    encode_calibration_cases_with_s1, preflight_sub_queries_with_s1,
    rank_and_route_with_s1_with_progress, score_extracted_docs_with_s1_adapted,
    short_url_with_path,
};
use crate::page_cache::PublicPageLru;
use crate::s1_engine::S1Engine;
use crate::schemas::{
    CalibrateCaseInput, CalibrateDocKind, CalibrateInput, CalibrateOutput, CalibrateRolloutInput,
    CalibrateStructuredItemInput, CalibrateStructuredKind, CalibrateTarget, ExtractFormat,
    ExtractionSource, FanoutExtractInput, FanoutExtractOutput, FanoutExtractedDocument,
    FanoutSearchInput, FanoutSearchOutput, FanoutSubQueryInput, NextStepHint, PerceivedDifficulty,
    SearchExtractionMode, UnifiedEvidenceItem,
};
use crate::search::{
    ZERO_RESULT_RETRY_GUIDANCE, compute_recommended_next_difficulty,
    compute_suggested_exclude_domains, dedupe_url_key, domain_of_url, hash_normalized_query_key,
    prepare_fanout_sub_query, relax_quoted_constraints,
};
use crate::ssrf::assert_public_http_url;
use crate::usage::{build_you_usage_meta, merge_billed_usage};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

fn truncate_chars(s: &str, max_chars: usize) -> String {
    s.chars().take(max_chars).collect()
}

fn collapse_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Structured pruning and gating trace event for host observability.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PruneTraceEvent {
    pub stage: String,
    pub kept: usize,
    pub dropped: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// Protocol-neutral tool outcome convertible to MCP `CallToolResult` or Chat Completions tool string.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolWireResponse {
    pub is_error: bool,
    pub content: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub structured_content: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub meta: Option<Map<String, Value>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prune_events: Vec<PruneTraceEvent>,
}

impl ToolWireResponse {
    pub fn error(msg: impl Into<String>) -> Self {
        Self {
            is_error: true,
            content: vec![msg.into()],
            structured_content: None,
            meta: None,
            prune_events: Vec::new(),
        }
    }
}

/// Request-scoped host context supplied to `search_plan` and `extract_plan`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PlanContext {
    #[serde(default)]
    pub caller_model: Option<String>,
    #[serde(default)]
    pub adapter_token: Option<String>,
    #[serde(default)]
    pub adapter_preset: Option<String>,
    #[serde(default)]
    pub meta_adapter: Option<String>,
    #[serde(default)]
    pub zdr_bypass: bool,
    /// Optional request-level search budget remaining (`None` = unbudgeted; `Some(0)` = exhausted).
    #[serde(default)]
    pub max_branches: Option<usize>,
    /// Optional host-tracked 1-based tool round used when the model omits `round`.
    #[serde(default)]
    pub host_round: Option<u8>,
    /// Loaded artifact calibration supplied by the runtime **independent of S1 admission**, so
    /// adapter policy (ceilings/floors) is identical whether or not a stage holds an encoder
    /// permit. `#[serde(skip)]`: runtime-provided; Sans-I/O callers pass calibration via the engine.
    #[serde(skip)]
    pub artifact_cal: Option<Arc<Value>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlannedSearchBranch {
    pub branch_idx: usize,
    pub sub_query: FanoutSubQueryInput,
    pub normalized_query: String,
    pub q_hash: String,
    pub primary_body: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub relaxed_query: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub relaxed_fallback_body: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchPlanState {
    pub intent: String,
    pub round: u8,
    pub turn: u8,
    pub turns_remaining: Option<u8>,
    pub caller_difficulty: Option<PerceivedDifficulty>,
    pub perceived_difficulty: PerceivedDifficulty,
    pub difficulty_source: String,
    pub proposed_count: usize,
    pub pruned_by_s1: usize,
    pub s1_latency_ms: u64,
    pub prior_query_hashes: Vec<String>,
    pub echoed_extract_urls: Vec<String>,
    pub warnings: Vec<String>,
    pub context: PlanContext,
    pub branches: Vec<PlannedSearchBranch>,
    pub prune_events: Vec<PruneTraceEvent>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum SearchPlanOutcome {
    Ready { state: Box<SearchPlanState> },
    BudgetExhausted,
    Error { response: ToolWireResponse },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpstreamSearchBranchResponse {
    pub branch_idx: usize,
    #[serde(default)]
    pub executed_query: Option<String>,
    #[serde(default)]
    pub used_relaxed_retry: bool,
    #[serde(default = "default_one")]
    pub calls_made: usize,
    #[serde(default)]
    pub data: Value,
    #[serde(default)]
    pub billed: Option<Value>,
    #[serde(default)]
    pub fatal_error: Option<String>,
    #[serde(default)]
    pub recoverable_error: Option<String>,
}

fn default_one() -> usize {
    1
}

fn strip_knowledge_if_zdr(mut body: Value, zdr: bool) -> Value {
    if zdr && let Some(obj) = body.as_object_mut() {
        obj.remove("knowledge");
    }
    body
}

fn coerce_uint_field(obj: &mut Map<String, Value>, key: &str) {
    let replace = match obj.get(key) {
        Some(Value::String(s)) => {
            let t = s.trim();
            if t.is_empty() {
                Some(Value::Null)
            } else if let Ok(v) = t.parse::<u64>() {
                Some(json!(v))
            } else if let Ok(f) = t.parse::<f64>()
                && f.is_finite()
                && f >= 0.0
            {
                Some(json!(f.round() as u64))
            } else {
                None
            }
        }
        _ => None,
    };
    if let Some(val) = replace {
        if val.is_null() {
            obj.remove(key);
        } else {
            obj.insert(key.to_string(), val);
        }
    }
}

fn coerce_array_field(obj: &mut Map<String, Value>, key: &str, wrap_plain_str: bool) {
    let replace = match obj.get(key) {
        Some(Value::String(s)) => {
            let t = s.trim();
            if t.is_empty() {
                Some(Value::Null)
            } else if let Ok(parsed) = serde_json::from_str::<Value>(t) {
                match parsed {
                    Value::Array(arr) => Some(Value::Array(arr)),
                    Value::Object(o) => Some(Value::Array(vec![Value::Object(o)])),
                    Value::String(inner) if wrap_plain_str => {
                        Some(Value::Array(vec![Value::String(inner)]))
                    }
                    _ => None,
                }
            } else if wrap_plain_str {
                Some(Value::Array(vec![Value::String(t.to_string())]))
            } else {
                None
            }
        }
        Some(Value::Object(o)) => Some(Value::Array(vec![Value::Object(o.clone())])),
        _ => None,
    };
    if let Some(val) = replace {
        if val.is_null() {
            obj.remove(key);
        } else {
            obj.insert(key.to_string(), val);
        }
    }
}

fn coerce_search_args(raw_args: &mut Value) {
    let Some(obj) = raw_args.as_object_mut() else {
        return;
    };
    for k in ["round", "turn", "turns_remaining"] {
        coerce_uint_field(obj, k);
    }
    coerce_array_field(obj, "sub_queries", true);
    coerce_array_field(obj, "seen_query_hashes", true);
    coerce_array_field(obj, "seen_extract_urls", true);
    coerce_array_field(obj, "exclude_domains", true);

    if let Some(arr) = obj.get_mut("sub_queries").and_then(Value::as_array_mut) {
        for item in arr.iter_mut() {
            if let Some(s) = item.as_str().map(ToString::to_string) {
                *item = json!({ "query": s });
            } else if let Some(sub_obj) = item.as_object_mut() {
                for nk in ["count", "offset", "crawl_timeout"] {
                    coerce_uint_field(sub_obj, nk);
                }
                coerce_array_field(sub_obj, "exclude_domains", true);
            }
        }
    }

    let intent_missing = obj
        .get("intent")
        .and_then(Value::as_str)
        .is_none_or(|s| s.trim().chars().count() < 3);
    if intent_missing && let Some(arr) = obj.get("sub_queries").and_then(Value::as_array) {
        let joined: Vec<&str> = arr
            .iter()
            .filter_map(|v| v.get("query").and_then(Value::as_str))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .take(3)
            .collect();
        if !joined.is_empty() {
            obj.insert("intent".to_string(), json!(joined.join(" ; ")));
        }
    }

    let subs_missing = obj
        .get("sub_queries")
        .and_then(Value::as_array)
        .is_none_or(Vec::is_empty);
    if subs_missing
        && let Some(intent_s) = obj
            .get("intent")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| s.chars().count() >= 3)
    {
        let q = truncate_chars(intent_s, 200);
        obj.insert("sub_queries".to_string(), json!([{ "query": q }]));
    }
}

fn coerce_extract_args(raw_args: &mut Value) {
    let Some(obj) = raw_args.as_object_mut() else {
        return;
    };
    if !obj.contains_key("requests")
        && let Some(req_alias) = obj.remove("request")
    {
        obj.insert("requests".to_string(), req_alias);
    }
    for k in ["round", "turn", "turns_remaining", "max_chars_per_document"] {
        coerce_uint_field(obj, k);
    }
    coerce_array_field(obj, "requests", true);
    coerce_array_field(obj, "seen_query_hashes", true);
    coerce_array_field(obj, "seen_extract_urls", true);

    let top_doc_intent = obj
        .get("document_intent")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| s.chars().count() >= 2)
        .map(ToString::to_string);

    if let Some(arr) = obj.get_mut("requests").and_then(Value::as_array_mut) {
        for item in arr.iter_mut() {
            if let Some(u) = item.as_str().map(ToString::to_string) {
                let di = top_doc_intent
                    .clone()
                    .unwrap_or_else(|| "Verify primary source facts".to_string());
                *item = json!({ "url": u, "document_intent": di });
            } else if let Some(r_obj) = item.as_object_mut() {
                coerce_uint_field(r_obj, "timeout");
                let di_missing = r_obj
                    .get("document_intent")
                    .and_then(Value::as_str)
                    .is_none_or(|s| s.trim().chars().count() < 2);
                if di_missing {
                    let fallback = top_doc_intent
                        .clone()
                        .unwrap_or_else(|| "Verify primary source facts".to_string());
                    r_obj.insert("document_intent".to_string(), json!(fallback));
                }
                if let Some(fmts) = r_obj.get("formats").cloned() {
                    let norm_fmts = match fmts {
                        Value::String(s) => Some(json!([s])),
                        Value::Object(m) => {
                            m.get("item").and_then(Value::as_str).map(|s| json!([s]))
                        }
                        Value::Array(fa) => {
                            let flat: Vec<Value> = fa
                                .into_iter()
                                .filter_map(|x| {
                                    if let Some(s) = x.as_str() {
                                        Some(json!(s))
                                    } else {
                                        x.get("item").and_then(Value::as_str).map(|s| json!(s))
                                    }
                                })
                                .collect();
                            Some(Value::Array(flat))
                        }
                        _ => None,
                    };
                    if let Some(nf) = norm_fmts {
                        r_obj.insert("formats".to_string(), nf);
                    }
                }
            }
        }
    }
}

/// Pure Sans-I/O `you-search` Stage 1: input validation, Round-1 governance, hash dedupe, and Gate-1 S1 preflight.
/// Shared round/difficulty/ceiling computation for `search_plan` and the `search_plan_needs_s1`
/// admission predicate (kept in one place so the predicate cannot drift from the planner).
fn search_round_and_ceiling(
    parsed: &FanoutSearchInput,
    ctx: &PlanContext,
    adapter: Option<&VerifiedReflexAdapter>,
    adapter_explicit: bool,
) -> (u8, PerceivedDifficulty, &'static str, usize) {
    let caller_difficulty = parsed.perceived_difficulty;
    let inferred_prior_round = if parsed
        .seen_query_hashes
        .as_ref()
        .is_some_and(|h| !h.is_empty())
    {
        Some(2u8)
    } else {
        None
    };
    let base_round = parsed.round.or(inferred_prior_round).unwrap_or(1);
    let bypass_host_round = adapter_explicit
        && adapter.is_some_and(|a| {
            a.next_step_stop.is_none()
                && a.policy.round2_hard_ceiling.is_none()
                && a.policy.round3_max_extract_urls.is_none()
                && a.policy.min_answer_round.is_none()
                && a.policy.broad_taper_round.is_none()
        });
    let round = if bypass_host_round {
        base_round.clamp(1, 15)
    } else {
        base_round.max(ctx.host_round.unwrap_or(1)).clamp(1, 15)
    };
    let (perceived_difficulty, difficulty_source) = if round == 1 {
        (PerceivedDifficulty::Medium, "round1_default")
    } else if let Some(cd) = caller_difficulty {
        (cd, "caller")
    } else {
        (PerceivedDifficulty::Medium, "default")
    };
    let raw_ceiling = perceived_difficulty.max_subqueries();
    let mut ceiling = if round >= 2
        && perceived_difficulty == PerceivedDifficulty::Hard
        && let Some(r2c) = adapter.and_then(|a| a.policy.round2_hard_ceiling)
    {
        raw_ceiling.min(r2c)
    } else {
        raw_ceiling
    };
    if let Some(mb) = ctx.max_branches {
        ceiling = ceiling.min(mb.max(1));
    }
    (round, perceived_difficulty, difficulty_source, ceiling)
}

/// Whether `search_plan`'s Gate-1 preflight will run the S1 encoder for these args/context.
///
/// Pure (no encoder work): mirrors the planner's normalization + ceiling, then applies the Gate-1
/// fast-path predicate. The runtime uses this to skip S1 admission entirely for well-formed,
/// within-budget searches (which fast-path with zero forward passes). Returns `false` on parse
/// error or when no valid sub-queries remain (the planner will error without S1).
/// Resolves the artifact calibration a stage must use, **independent of encoder admission**:
/// the runtime-supplied `ctx.artifact_cal` (always the loaded artifact) takes precedence, falling
/// back to the engine's calibration for Sans-I/O callers. Whether a stage holds an S1 permit must
/// never change which calibration it sees — only encoder use depends on admission.
fn artifact_calibration_for<'a>(
    ctx_cal: Option<&'a Arc<Value>>,
    engine: Option<&'a S1Engine>,
) -> Option<&'a Value> {
    ctx_cal
        .map(|c| c.as_ref())
        .or_else(|| engine.map(S1Engine::artifact_calibration))
}

pub fn search_plan_needs_s1(mut raw_args: Value, mut ctx: PlanContext) -> bool {
    if ctx.meta_adapter.is_none()
        && let Some(ma) = raw_args
            .get("__meta_adapter")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
    {
        ctx.meta_adapter = Some(ma.to_string());
    }
    if ctx.host_round.is_none()
        && let Some(hr) = raw_args.get("__host_round").and_then(Value::as_u64)
    {
        ctx.host_round = Some((hr as u8).clamp(1, 15));
    }
    if let Some(obj) = raw_args.as_object_mut() {
        obj.remove("__meta_adapter");
        obj.remove("__host_round");
    }
    coerce_search_args(&mut raw_args);
    let Ok(parsed) = serde_json::from_value::<FanoutSearchInput>(raw_args) else {
        return false;
    };
    if parsed.intent.trim().chars().count() < 3
        || parsed.sub_queries.is_empty()
        || parsed.sub_queries.len() > 12
        || ctx.max_branches == Some(0)
    {
        return false;
    }
    let secret = resolve_adapter_hmac_secret();
    let active_kid = resolve_adapter_active_kid();
    let resolved = resolve_inbound_reflex_adapter_with_artifact(
        artifact_calibration_for(ctx.artifact_cal.as_ref(), None),
        ctx.caller_model.as_deref(),
        ctx.adapter_token.as_deref(),
        ctx.adapter_preset.as_deref(),
        ctx.meta_adapter.as_deref(),
        &secret,
        &active_kid,
    );
    let (round, _, _, ceiling) =
        search_round_and_ceiling(&parsed, &ctx, resolved.adapter.as_ref(), resolved.explicit);
    let round_level_exclude = parsed
        .exclude_domains
        .as_ref()
        .filter(|d| !d.is_empty())
        .cloned();
    let prior_hash_set: HashSet<String> = parsed
        .seen_query_hashes
        .unwrap_or_default()
        .into_iter()
        .take(128)
        .collect();
    let mut seen_keys: HashSet<String> = HashSet::new();
    let mut valid_subs: Vec<FanoutSubQueryInput> = Vec::new();
    let mut had_repeat = false;
    for orig_sub in &parsed.sub_queries {
        let has_inline_site = orig_sub.query.to_ascii_lowercase().contains("site:");
        let mut merged_sub = orig_sub.clone();
        if let Some(ref r_exc) = round_level_exclude
            && !has_inline_site
        {
            let mut combined: Vec<String> = Vec::new();
            for d in merged_sub
                .exclude_domains
                .iter()
                .flatten()
                .chain(r_exc.iter())
            {
                if !combined.contains(d) && combined.len() < 500 {
                    combined.push(d.clone());
                }
            }
            merged_sub.exclude_domains = Some(combined);
        }
        if let Ok(prep) = prepare_fanout_sub_query(&merged_sub, round) {
            let key = format!(
                "{}|{}|{}|{}",
                prep.query.to_ascii_lowercase(),
                prep.include_domains.unwrap_or_default().join(","),
                merged_sub.freshness.as_deref().unwrap_or(""),
                merged_sub.offset.unwrap_or(0)
            );
            if seen_keys.insert(key.clone()) {
                if prior_hash_set.contains(&hash_normalized_query_key(&key)) {
                    had_repeat = true;
                } else {
                    valid_subs.push(merged_sub);
                }
            }
        }
    }
    if valid_subs.is_empty() {
        if had_repeat {
            // Planner re-runs the first repeat once; approximate with the first sub-query.
            if let Some(first) = parsed.sub_queries.first() {
                valid_subs.push(first.clone());
            } else {
                return false;
            }
        } else {
            return false;
        }
    }
    !crate::judge::gate1_fast_path(&parsed.intent, &valid_subs, ceiling)
}

pub fn search_plan(
    engine: Option<&S1Engine>,
    mut raw_args: Value,
    mut ctx: PlanContext,
) -> SearchPlanOutcome {
    if ctx.meta_adapter.is_none()
        && let Some(ma) = raw_args
            .get("__meta_adapter")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
    {
        ctx.meta_adapter = Some(ma.to_string());
    }
    if ctx.host_round.is_none()
        && let Some(hr) = raw_args.get("__host_round").and_then(Value::as_u64)
    {
        ctx.host_round = Some((hr as u8).clamp(1, 15));
    }
    if let Some(obj) = raw_args.as_object_mut() {
        obj.remove("__meta_adapter");
        obj.remove("__host_round");
    }
    coerce_search_args(&mut raw_args);

    let parsed: FanoutSearchInput = match serde_json::from_value(raw_args) {
        Ok(v) => v,
        Err(e) => {
            return SearchPlanOutcome::Error {
                response: ToolWireResponse::error(format!("Error: {e}")),
            };
        }
    };

    if parsed.intent.trim().chars().count() < 3 {
        return SearchPlanOutcome::Error {
            response: ToolWireResponse::error("Error: intent must be at least 3 characters."),
        };
    }
    if parsed.sub_queries.is_empty() || parsed.sub_queries.len() > 12 {
        return SearchPlanOutcome::Error {
            response: ToolWireResponse::error(
                "Error: sub_queries must contain between 1 and 12 items.",
            ),
        };
    }

    if ctx.max_branches == Some(0) {
        return SearchPlanOutcome::BudgetExhausted;
    }

    let secret = resolve_adapter_hmac_secret();
    let active_kid = resolve_adapter_active_kid();
    let resolved_adapter = resolve_inbound_reflex_adapter_with_artifact(
        artifact_calibration_for(ctx.artifact_cal.as_ref(), engine),
        ctx.caller_model.as_deref(),
        ctx.adapter_token.as_deref(),
        ctx.adapter_preset.as_deref(),
        ctx.meta_adapter.as_deref(),
        &secret,
        &active_kid,
    );
    let active_adapter = resolved_adapter.adapter;

    let caller_difficulty = parsed.perceived_difficulty;
    let (round, perceived_difficulty, difficulty_source, ceiling) = search_round_and_ceiling(
        &parsed,
        &ctx,
        active_adapter.as_ref(),
        resolved_adapter.explicit,
    );
    let turn = parsed.turn.unwrap_or(round).clamp(1, 50);
    let turns_remaining = parsed.turns_remaining.map(|tr| tr.min(50));

    let round_level_exclude = parsed
        .exclude_domains
        .as_ref()
        .filter(|d| !d.is_empty())
        .cloned();
    let prior_query_hashes: Vec<String> = parsed
        .seen_query_hashes
        .unwrap_or_default()
        .into_iter()
        .take(128)
        .collect();
    let prior_hash_set: HashSet<String> = prior_query_hashes.iter().cloned().collect();
    let mut echoed_extract_urls: Vec<String> = Vec::new();
    for u in parsed.seen_extract_urls.unwrap_or_default() {
        let k = dedupe_url_key(&u);
        if !k.is_empty() && !echoed_extract_urls.contains(&k) && echoed_extract_urls.len() < 128 {
            echoed_extract_urls.push(k);
        }
    }

    let mut fresh_subs: Vec<(FanoutSubQueryInput, String)> = Vec::new();
    let mut repeat_subs: Vec<(FanoutSubQueryInput, String)> = Vec::new();
    let mut warnings: Vec<String> = resolved_adapter.warning.into_iter().collect();
    let mut seen_keys: HashSet<String> = HashSet::new();

    for orig_sub in &parsed.sub_queries {
        let has_inline_site = orig_sub.query.to_ascii_lowercase().contains("site:");
        let mut merged_sub = orig_sub.clone();
        if let Some(ref r_exc) = round_level_exclude
            && !has_inline_site
        {
            let mut combined: Vec<String> = Vec::new();
            for d in merged_sub
                .exclude_domains
                .iter()
                .flatten()
                .chain(r_exc.iter())
            {
                if !combined.contains(d) && combined.len() < 500 {
                    combined.push(d.clone());
                }
            }
            merged_sub.exclude_domains = Some(combined);
        }

        if round == 1
            && let Some(ext) = merged_sub.extraction
            && ext != SearchExtractionMode::Highlights
        {
            warnings.push(format!(
                "Round 1 pinned sub-query \"{}\" to extraction:\"highlights\" (pass round >= 2 for Hybrid extraction).",
                merged_sub.query
            ));
        }

        match prepare_fanout_sub_query(&merged_sub, round) {
            Ok(prep) => {
                let key = format!(
                    "{}|{}|{}|{}",
                    prep.query.to_ascii_lowercase(),
                    prep.include_domains.unwrap_or_default().join(","),
                    merged_sub.freshness.as_deref().unwrap_or(""),
                    merged_sub.offset.unwrap_or(0)
                );
                if seen_keys.insert(key.clone()) {
                    let q_hash = hash_normalized_query_key(&key);
                    if prior_hash_set.contains(&q_hash) {
                        repeat_subs.push((merged_sub, q_hash));
                    } else {
                        fresh_subs.push((merged_sub, q_hash));
                    }
                }
            }
            Err(err) => {
                warnings.push(format!(
                    "Rejected sub-query \"{}\": {err}",
                    merged_sub.query
                ));
            }
        }
    }

    if !fresh_subs.is_empty() && !repeat_subs.is_empty() {
        for (rep, _) in &repeat_subs {
            warnings.push(format!(
                "Skipped cross-turn duplicate sub-query \"{}\"; issue a new facet or read prior evidence with you-extract.",
                rep.query
            ));
        }
    } else if fresh_subs.is_empty()
        && let Some((first_rep, first_h)) = repeat_subs.into_iter().next()
    {
        warnings.push(format!(
            "All proposed sub_queries matched prior seen_query_hashes; re-ran \"{}\" once.",
            first_rep.query
        ));
        fresh_subs.push((first_rep, first_h));
    }

    let hash_by_query: HashMap<String, String> = fresh_subs
        .iter()
        .map(|(s, h)| (s.query.clone(), h.clone()))
        .collect();
    let valid_subs: Vec<FanoutSubQueryInput> = fresh_subs.into_iter().map(|(s, _)| s).collect();

    if valid_subs.is_empty() {
        let msg = if warnings.is_empty() {
            "No valid sub_queries remained after normalization.".to_string()
        } else {
            warnings.join(" | ")
        };
        return SearchPlanOutcome::Error {
            response: ToolWireResponse::error(format!("Error: {msg}")),
        };
    }

    let mut s1_latency_ms = 0u64;
    let mut pruned_by_s1 = 0usize;
    let mut accepted_subs: Vec<FanoutSubQueryInput> =
        valid_subs.iter().take(ceiling).cloned().collect();
    let mut prune_events = Vec::new();

    if let Some(g1) = preflight_sub_queries_with_s1(engine, &parsed.intent, &valid_subs, ceiling)
        && !g1.accepted_sub_queries.is_empty()
    {
        accepted_subs = g1.accepted_sub_queries;
        pruned_by_s1 = g1.pruned_count;
        s1_latency_ms += g1.s1_latency_ms;
    }
    prune_events.push(PruneTraceEvent {
        stage: "gate1_preflight".to_string(),
        kept: accepted_subs.len(),
        dropped: parsed.sub_queries.len().saturating_sub(accepted_subs.len()),
        detail: Some(format!("ceiling={ceiling} pruned_by_s1={pruned_by_s1}")),
    });

    let mut branches = Vec::with_capacity(accepted_subs.len());
    for (branch_idx, sub) in accepted_subs.into_iter().enumerate() {
        let Ok(prep) = prepare_fanout_sub_query(&sub, round) else {
            continue;
        };
        let q_key = format!(
            "{}|{}|{}|{}",
            prep.query.to_ascii_lowercase(),
            prep.include_domains.clone().unwrap_or_default().join(","),
            sub.freshness.as_deref().unwrap_or(""),
            sub.offset.unwrap_or(0)
        );
        let q_hash = hash_by_query
            .get(&sub.query)
            .cloned()
            .unwrap_or_else(|| hash_normalized_query_key(&q_key));
        let primary_body = strip_knowledge_if_zdr(prep.body, ctx.zdr_bypass);

        let mut relaxed_query = None;
        let mut relaxed_fallback_body = None;
        if sub.query.contains('"') {
            let rq = relax_quoted_constraints(&sub.query);
            if !rq.is_empty() && rq != sub.query {
                let mut retry_sub = sub.clone();
                retry_sub.query = rq;
                if let Ok(retry_prep) = prepare_fanout_sub_query(&retry_sub, round) {
                    relaxed_query = Some(retry_prep.query);
                    relaxed_fallback_body =
                        Some(strip_knowledge_if_zdr(retry_prep.body, ctx.zdr_bypass));
                }
            }
        }

        branches.push(PlannedSearchBranch {
            branch_idx,
            sub_query: sub,
            normalized_query: prep.query,
            q_hash,
            primary_body,
            relaxed_query,
            relaxed_fallback_body,
        });
    }

    if branches.is_empty() {
        return SearchPlanOutcome::Error {
            response: ToolWireResponse::error(
                "Error: No valid sub_queries remained after normalization.",
            ),
        };
    }

    SearchPlanOutcome::Ready {
        state: Box::new(SearchPlanState {
            intent: parsed.intent,
            round,
            turn,
            turns_remaining,
            caller_difficulty,
            perceived_difficulty,
            difficulty_source: difficulty_source.to_string(),
            proposed_count: parsed.sub_queries.len(),
            pruned_by_s1,
            s1_latency_ms,
            prior_query_hashes,
            echoed_extract_urls,
            warnings,
            context: ctx,
            branches,
            prune_events,
        }),
    }
}

/// Pure Sans-I/O `you-search` Stage 2: RRF fusion, Gate-2 S1 ranking, and adapter calibration.
pub fn search_reduce(
    engine: Option<&S1Engine>,
    state: SearchPlanState,
    responses: &[UpstreamSearchBranchResponse],
) -> ToolWireResponse {
    let secret = resolve_adapter_hmac_secret();
    let active_kid = resolve_adapter_active_kid();
    let resolved_adapter = resolve_inbound_reflex_adapter_with_artifact(
        artifact_calibration_for(state.context.artifact_cal.as_ref(), engine),
        state.context.caller_model.as_deref(),
        state.context.adapter_token.as_deref(),
        state.context.adapter_preset.as_deref(),
        state.context.meta_adapter.as_deref(),
        &secret,
        &active_kid,
    );
    let active_adapter = resolved_adapter.adapter;

    let mut warnings = state.warnings;
    let mut s1_latency_ms = state.s1_latency_ms;
    let mut prune_events = state.prune_events;

    struct ValidBatch {
        query: String,
        data: Value,
    }

    let mut batches: Vec<ValidBatch> = Vec::with_capacity(responses.len());
    let mut search_calls = 0usize;
    let mut queries_relaxed = 0usize;
    let mut any_retry = false;
    let mut billed_list: Vec<Option<Value>> = Vec::new();
    let mut executed_hashes: Vec<String> = Vec::new();
    let mut first_branch_err: Option<String> = None;

    for resp in responses {
        if let Some(fatal) = &resp.fatal_error {
            return ToolWireResponse::error(format!("Error: {fatal}"));
        }
        let branch_opt = state
            .branches
            .iter()
            .find(|b| b.branch_idx == resp.branch_idx);
        let failed_q = branch_opt
            .map(|b| b.sub_query.query.as_str())
            .unwrap_or("unknown");

        if let Some(rec_err) = &resp.recoverable_error {
            if first_branch_err.is_none() {
                first_branch_err = Some(rec_err.clone());
            }
            warnings.push(format!(
                "Sub-query \"{failed_q}\" failed ({rec_err}); ranked surviving branches."
            ));
            continue;
        }

        search_calls += resp.calls_made.max(1);
        if resp.used_relaxed_retry {
            queries_relaxed += 1;
            any_retry = true;
        }
        billed_list.push(resp.billed.clone());
        if let Some(b) = branch_opt {
            executed_hashes.push(b.q_hash.clone());
        }
        let q_str = resp
            .executed_query
            .clone()
            .or_else(|| branch_opt.map(|b| b.normalized_query.clone()))
            .unwrap_or_default();
        batches.push(ValidBatch {
            query: q_str,
            data: resp.data.clone(),
        });
    }

    if batches.is_empty() {
        let err = first_branch_err
            .unwrap_or_else(|| "All parallel search sub-queries failed.".to_string());
        return ToolWireResponse::error(format!("Error: {err}"));
    }

    let prior_query_count = state.prior_query_hashes.len();
    let prior_extract_count = state.echoed_extract_urls.len();
    let mut updated_seen_query_hashes = state.prior_query_hashes;
    for h in executed_hashes {
        if !updated_seen_query_hashes.contains(&h) && updated_seen_query_hashes.len() < 128 {
            updated_seen_query_hashes.push(h);
        }
    }

    struct BranchRawHit {
        url: String,
        title: String,
        snippet: String,
        page_age: Option<String>,
    }

    let branch_hits: Vec<(String, Vec<BranchRawHit>)> = batches
        .iter()
        .map(|b| {
            let mut out = Vec::new();
            if let Some(webs) = b.data["results"]["web"].as_array() {
                for w in webs {
                    let Some(url) = w["url"].as_str().filter(|s| !s.is_empty()) else {
                        continue;
                    };
                    let hl = w["contents"]["highlights"]
                        .as_array()
                        .map(|arr| {
                            arr.iter()
                                .filter_map(Value::as_str)
                                .filter(|s| !s.is_empty())
                                .collect::<Vec<_>>()
                                .join(" ")
                        })
                        .unwrap_or_default();
                    let md = w["contents"]["markdown"]
                        .as_str()
                        .map(|s| truncate_chars(s, 560))
                        .unwrap_or_default();
                    let desc = w["description"].as_str().unwrap_or("");
                    let snips = w["snippets"]
                        .as_array()
                        .map(|arr| {
                            arr.iter()
                                .filter_map(Value::as_str)
                                .collect::<Vec<_>>()
                                .join(" ")
                        })
                        .unwrap_or_default();
                    let raw_sn = if !hl.is_empty() {
                        hl
                    } else if !md.is_empty() {
                        md
                    } else if !desc.is_empty() {
                        desc.to_string()
                    } else {
                        snips
                    };
                    out.push(BranchRawHit {
                        url: url.to_string(),
                        title: w["title"].as_str().unwrap_or("").to_string(),
                        snippet: collapse_ws(&raw_sn),
                        page_age: w["page_age"].as_str().map(ToString::to_string),
                    });
                }
            }
            if let Some(news) = b.data["results"]["news"].as_array() {
                for n in news {
                    let Some(url) = n["url"].as_str().filter(|s| !s.is_empty()) else {
                        continue;
                    };
                    out.push(BranchRawHit {
                        url: url.to_string(),
                        title: n["title"].as_str().unwrap_or("").to_string(),
                        snippet: collapse_ws(n["description"].as_str().unwrap_or("")),
                        page_age: n["page_age"].as_str().map(ToString::to_string),
                    });
                }
            }
            (b.query.clone(), out)
        })
        .collect();

    let max_len = branch_hits.iter().map(|(_, h)| h.len()).max().unwrap_or(0);
    let mut hit_map: HashMap<String, CandidateWebHit> = HashMap::new();
    for r_idx in 0..max_len {
        let rrf_contrib = 1.0 / (4.0 + r_idx as f64 + 1.0);
        for (b_idx, (q_str, hits)) in branch_hits.iter().enumerate() {
            let Some(h) = hits.get(r_idx) else { continue };
            let u_key = dedupe_url_key(&h.url);
            if let Some(prev) = hit_map.get_mut(&u_key) {
                prev.rrf_score += rrf_contrib;
                prev.branch_count += 1;
                if !prev.matched_branches.contains(&b_idx) {
                    prev.matched_branches.push(b_idx);
                }
                let probe = truncate_chars(&h.snippet, 80);
                if !h.snippet.is_empty()
                    && !prev.snippet.contains(&probe)
                    && prev.snippet.chars().count() < 520
                {
                    prev.snippet =
                        truncate_chars(&format!("{} | {}", prev.snippet, h.snippet), 560);
                }
            } else {
                hit_map.insert(
                    u_key,
                    CandidateWebHit {
                        query: q_str.clone(),
                        url: h.url.clone(),
                        title: h.title.clone(),
                        snippet: h.snippet.clone(),
                        page_age: h.page_age.clone(),
                        native_rank: r_idx + 1,
                        rrf_score: rrf_contrib,
                        branch_count: 1,
                        matched_branches: vec![b_idx],
                    },
                );
            }
        }
    }
    let mut deduped_web: Vec<CandidateWebHit> = hit_map.into_values().collect();
    deduped_web.sort_by(|a, b| {
        b.rrf_score
            .partial_cmp(&a.rrf_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut know_map: HashMap<String, CandidateKnowledgeHit> = HashMap::new();
    for b in &batches {
        if let Some(knows) = b.data["results"]["knowledge"].as_array() {
            for (k_idx, k) in knows.iter().enumerate() {
                let title = k["title"].as_str().unwrap_or("");
                let desc = k["description"].as_str().unwrap_or("");
                if title.is_empty() && desc.is_empty() {
                    continue;
                }
                let as_of = k["as_of"].as_str().map(ToString::to_string);
                let k_key = format!(
                    "{}|{}|{}",
                    title.to_ascii_lowercase(),
                    truncate_chars(desc, 140).to_ascii_lowercase(),
                    as_of.as_deref().unwrap_or("")
                );
                let rrf_contrib = 1.0 / (4.0 + k_idx as f64 + 1.0);
                if let Some(prev) = know_map.get_mut(&k_key) {
                    prev.rrf_score += rrf_contrib;
                    prev.branch_count += 1;
                } else {
                    let attr: Vec<String> = k["attribution"]
                        .as_array()
                        .map(|arr| {
                            arr.iter()
                                .filter_map(|a| a["name"].as_str())
                                .filter(|s| !s.is_empty())
                                .map(ToString::to_string)
                                .collect()
                        })
                        .unwrap_or_default();
                    know_map.insert(
                        k_key,
                        CandidateKnowledgeHit {
                            query: b.query.clone(),
                            knowledge_type: k["type"].as_str().map(ToString::to_string),
                            title: title.to_string(),
                            description: desc.to_string(),
                            attribution: attr,
                            as_of,
                            rrf_score: rrf_contrib,
                            branch_count: 1,
                        },
                    );
                }
            }
        }
    }
    let mut deduped_know: Vec<CandidateKnowledgeHit> = know_map.into_values().collect();
    deduped_know.sort_by(|a, b| {
        b.rrf_score
            .partial_cmp(&a.rrf_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let accepted_subs: Vec<FanoutSubQueryInput> =
        state.branches.iter().map(|b| b.sub_query.clone()).collect();
    let round = state.round;
    let perceived_difficulty = state.perceived_difficulty;
    let routing_difficulty =
        if round == 1 && state.caller_difficulty == Some(PerceivedDifficulty::Easy) {
            PerceivedDifficulty::Easy
        } else {
            perceived_difficulty
        };

    let mut evidence: Vec<UnifiedEvidenceItem> = Vec::new();
    let filtered_returns: usize;
    let mut coverage_score: Option<f64> = None;
    let mut set_shape_prob: Option<f64> = None;
    let mut highlights_sufficient_prob: Option<f64> = None;
    let mut next_step: NextStepHint;
    let mut next_step_reason: String;
    let mut recommended_extract_urls: Vec<String>;
    let used_s1: bool;
    let s1_backend: &'static str;

    if let Some(g2) = rank_and_route_with_s1_with_progress(
        engine,
        &state.intent,
        routing_difficulty,
        &deduped_web,
        &deduped_know,
        accepted_subs.len(),
        any_retry,
        round,
        prior_query_count,
        prior_extract_count,
        active_adapter.as_ref(),
    ) {
        used_s1 = true;
        s1_backend = g2.backend;
        s1_latency_ms += g2.s1_latency_ms;
        evidence = g2.evidence;
        filtered_returns = g2.filtered_count;
        coverage_score = Some(g2.evidence_coverage_score);
        set_shape_prob = g2.set_shape_prob;
        highlights_sufficient_prob = g2.highlights_sufficient_prob;
        next_step = g2.next_step;
        next_step_reason = g2.next_step_reason;
        recommended_extract_urls = g2.recommended_extract_urls;
    } else {
        used_s1 = false;
        s1_backend = "none";
        let max_items = if perceived_difficulty == PerceivedDifficulty::Hard {
            18
        } else {
            12
        };
        for (i, k) in deduped_know.iter().enumerate() {
            if evidence.len() >= max_items {
                break;
            }
            let rel = ((0.75 / (1.0 + i as f64 * 0.1)) * 1000.0).round() / 1000.0;
            evidence.push(UnifiedEvidenceItem::Knowledge {
                knowledge_type: k.knowledge_type.clone(),
                title: k.title.clone(),
                description: truncate_chars(&k.description, 460),
                attribution: k.attribution.clone(),
                as_of: k.as_of.clone(),
                matched_query: k.query.clone(),
                branch_hits: None,
                relevance_score: rel,
            });
        }
        for (i, h) in deduped_web.iter().enumerate() {
            if evidence.len() >= max_items {
                break;
            }
            let rel = ((0.8 / (1.0 + i as f64 * 0.08)) * 1000.0).round() / 1000.0;
            evidence.push(UnifiedEvidenceItem::WebHighlight {
                url: h.url.clone(),
                domain: domain_of_url(&h.url),
                title: h.title.clone(),
                highlights: truncate_chars(&h.snippet, 460),
                page_age: h.page_age.clone(),
                matched_query: h.query.clone(),
                branch_hits: None,
                relevance_score: rel,
                worth_reading_prob: None,
            });
        }
        filtered_returns = (deduped_web.len() + deduped_know.len()).saturating_sub(evidence.len());
        recommended_extract_urls = evidence
            .iter()
            .filter_map(|e| match e {
                UnifiedEvidenceItem::WebHighlight { url, .. } => Some(url.clone()),
                _ => None,
            })
            .take(2)
            .collect();

        if evidence.is_empty() {
            next_step = if any_retry {
                NextStepHint::Stop
            } else {
                NextStepHint::Revise
            };
            next_step_reason = if any_retry {
                "Zero results persisted after quote relaxation; answer what is supported and state the gap.".to_string()
            } else {
                ZERO_RESULT_RETRY_GUIDANCE.to_string()
            };
        } else if !recommended_extract_urls.is_empty()
            && routing_difficulty != PerceivedDifficulty::Easy
        {
            next_step = NextStepHint::Read;
            next_step_reason = "Read 1–2 selected primary URLs with you-extract when page details, tables, or full context are needed.".to_string();
        } else {
            next_step = NextStepHint::Answer;
            recommended_extract_urls.truncate(1);
            next_step_reason = "Focused intent with returned highlights/knowledge — answer directly citing source URLs/attribution.".to_string();
        }
    }

    prune_events.push(PruneTraceEvent {
        stage: "gate2_rank_and_route".to_string(),
        kept: evidence.len(),
        dropped: filtered_returns,
        detail: Some(format!(
            "used_s1={used_s1} next_step={}",
            next_step.as_str()
        )),
    });

    let deduped_urls: Vec<String> = deduped_web.iter().map(|h| h.url.clone()).collect();
    let suggested_exclude_domains = compute_suggested_exclude_domains(
        &state.intent,
        &accepted_subs,
        &evidence,
        &recommended_extract_urls,
        &deduped_urls,
    );
    let recommended_next_difficulty = compute_recommended_next_difficulty(
        perceived_difficulty,
        round,
        &state.intent,
        coverage_score,
        evidence.len(),
    );

    if round >= 3 && next_step == NextStepHint::Revise {
        if !recommended_extract_urls.is_empty() {
            next_step = NextStepHint::Read;
            next_step_reason = format!(
                "Round {round}: Avoid further search drift — extract recommended_extract_urls via you-extract, then synthesize your final answer."
            );
        } else {
            next_step = NextStepHint::Stop;
            next_step_reason = format!(
                "Round {round}: Repeated search rounds reached diminishing returns — synthesize from gathered evidence now and note any unverified part."
            );
        }
    }

    let zero_guidance = if evidence.is_empty() {
        Some(ZERO_RESULT_RETRY_GUIDANCE.to_string())
    } else {
        None
    };

    let next_round = if matches!(next_step, NextStepHint::Read | NextStepHint::Revise) {
        (round + 1).min(15)
    } else {
        round
    };
    let next_turn = (state.turn + 1).min(50);

    let adapter_applied = if resolved_adapter.explicit {
        active_adapter.as_ref().map(|a| a.preset_slug.clone())
    } else {
        None
    };

    let output = FanoutSearchOutput {
        intent: state.intent,
        round,
        turn: state.turn,
        next_round,
        next_turn,
        seen_query_hashes: updated_seen_query_hashes,
        seen_extract_urls: state.echoed_extract_urls,
        perceived_difficulty,
        recommended_difficulty_next_round: recommended_next_difficulty,
        evidence_coverage_score: coverage_score,
        next_step,
        next_step_reason,
        recommended_extract_urls,
        suggested_exclude_domains,
        evidence,
        adapter_applied,
        adapter_stale: resolved_adapter.stale.then_some(true),
        validation_warnings: if warnings.is_empty() {
            None
        } else {
            Some(warnings)
        },
        zero_result_guidance: zero_guidance.clone(),
    };

    let has_full_page = round >= 2
        && accepted_subs
            .iter()
            .any(|s| s.extraction == Some(SearchExtractionMode::FullPage));
    let all_none = round >= 2
        && !accepted_subs.is_empty()
        && accepted_subs
            .iter()
            .all(|s| s.extraction == Some(SearchExtractionMode::None));
    let eff_mode = if has_full_page {
        "full_page"
    } else if all_none {
        "none"
    } else {
        "highlights"
    };
    let explicit_sources: HashSet<ExtractionSource> = if round >= 2 {
        accepted_subs
            .iter()
            .filter_map(|s| s.extraction_source)
            .collect()
    } else {
        HashSet::new()
    };
    let eff_source = if has_full_page && explicit_sources.len() == 1 {
        explicit_sources.iter().next().map(|s| s.as_str())
    } else {
        None
    };
    let crawled_pages = if has_full_page {
        Some(
            batches
                .iter()
                .map(|b| {
                    b.data["results"]["web"].as_array().map_or(0, |arr| {
                        arr.iter()
                            .filter(|r| {
                                r["contents"].get("markdown").is_some_and(|v| !v.is_null())
                                    || r["contents"].get("html").is_some_and(|v| !v.is_null())
                            })
                            .count()
                    })
                })
                .sum::<usize>(),
        )
    } else {
        None
    };

    let usage_meta = build_you_usage_meta(
        "search",
        output.evidence.len(),
        Some(eff_mode),
        eff_source,
        crawled_pages,
        merge_billed_usage(&billed_list),
    );

    let mut reflex_meta = Map::new();
    reflex_meta.insert("schema_version".to_string(), json!("0.4.6"));
    reflex_meta.insert("round".to_string(), json!(round));
    reflex_meta.insert("turn".to_string(), json!(state.turn));
    if let Some(tr) = state.turns_remaining {
        reflex_meta.insert("turns_remaining".to_string(), json!(tr));
    }
    reflex_meta.insert(
        "perceived_difficulty".to_string(),
        json!(perceived_difficulty.as_str()),
    );
    if let Some(cd) = state.caller_difficulty {
        reflex_meta.insert(
            "caller_perceived_difficulty".to_string(),
            json!(cd.as_str()),
        );
    }
    reflex_meta.insert(
        "difficulty_source".to_string(),
        json!(state.difficulty_source),
    );
    reflex_meta.insert(
        "recommended_difficulty_next_round".to_string(),
        json!(recommended_next_difficulty.as_str()),
    );
    reflex_meta.insert("queries_proposed".to_string(), json!(state.proposed_count));
    reflex_meta.insert("queries_accepted".to_string(), json!(accepted_subs.len()));
    reflex_meta.insert(
        "queries_pruned_by_s1".to_string(),
        json!(state.pruned_by_s1),
    );
    reflex_meta.insert("queries_relaxed".to_string(), json!(queries_relaxed));
    reflex_meta.insert("search_calls".to_string(), json!(search_calls));
    reflex_meta.insert(
        "evidence_returned".to_string(),
        json!(output.evidence.len()),
    );
    reflex_meta.insert("filtered_returns".to_string(), json!(filtered_returns));
    if let Some(cs) = coverage_score {
        reflex_meta.insert("evidence_coverage_score".to_string(), json!(cs));
    }
    if let Some(sp) = set_shape_prob {
        reflex_meta.insert("set_shape_prob".to_string(), json!(sp));
        reflex_meta.insert("set_answer".to_string(), json!(sp >= 0.5));
    }
    if let Some(hsp) = highlights_sufficient_prob {
        reflex_meta.insert("highlights_sufficient_prob".to_string(), json!(hsp));
    }
    reflex_meta.insert("next_step".to_string(), json!(next_step.as_str()));
    reflex_meta.insert("used_s1".to_string(), json!(used_s1));
    reflex_meta.insert("s1_backend".to_string(), json!(s1_backend));
    reflex_meta.insert("s1_latency_ms".to_string(), json!(s1_latency_ms));

    let mut meta_map = Map::new();
    meta_map.insert("you/usage".to_string(), usage_meta);
    meta_map.insert("you/reflex".to_string(), Value::Object(reflex_meta));

    let structured_val = serde_json::to_value(&output).unwrap_or(Value::Null);
    let mut content = vec![serde_json::to_string(&structured_val).unwrap_or_default()];
    if let Some(zg) = zero_guidance {
        content.push(zg);
    }

    ToolWireResponse {
        is_error: false,
        content,
        structured_content: Some(structured_val),
        meta: Some(meta_map),
        prune_events,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlannedExtractSlot {
    pub slot_idx: usize,
    pub url: String,
    pub document_intent: String,
    pub formats: Vec<String>,
    pub can_use_lru: bool,
    pub prefer_upstream_cache: bool,
    pub primary_source: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub primary_body: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blend_fallback_body: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timeout_cache_fallback_body: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pre_resolved: Option<PreResolvedExtractSlot>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreResolvedExtractSlot {
    pub url: String,
    pub title: String,
    pub extracted: bool,
    pub markdown: String,
    pub html: Option<String>,
    pub error: Option<String>,
    pub ssrf_blocked: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtractPlanState {
    pub round: u8,
    pub turn: u8,
    pub turns_remaining: Option<u8>,
    pub perceived_difficulty: PerceivedDifficulty,
    pub per_doc_max_chars: usize,
    pub cache_hits: usize,
    pub echoed_query_hashes: Vec<String>,
    pub prior_seen_extract_vec: Vec<String>,
    pub context: PlanContext,
    pub slots: Vec<PlannedExtractSlot>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ExtractPlanOutcome {
    Ready { state: Box<ExtractPlanState> },
    Error { response: ToolWireResponse },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpstreamExtractSlotResponse {
    pub slot_idx: usize,
    #[serde(default)]
    pub raw_json: Option<Value>,
    #[serde(default)]
    pub billed: Option<Value>,
    #[serde(default)]
    pub upstream_zdr: bool,
    #[serde(default)]
    pub http_status_error: Option<u16>,
    #[serde(default)]
    pub transport_error: Option<String>,
}

/// Pure Sans-I/O `you-extract` Stage 1: SSRF check, ZDR-safe `PublicPageLru` lookup, and `/v1/extract` body planning.
pub fn extract_plan(
    engine: Option<&S1Engine>,
    page_cache: &mut PublicPageLru,
    mut raw_args: Value,
    mut ctx: PlanContext,
) -> ExtractPlanOutcome {
    if ctx.meta_adapter.is_none()
        && let Some(ma) = raw_args
            .get("__meta_adapter")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
    {
        ctx.meta_adapter = Some(ma.to_string());
    }
    if let Some(obj) = raw_args.as_object_mut() {
        obj.remove("__meta_adapter");
        obj.remove("__host_round");
    }
    coerce_extract_args(&mut raw_args);

    let parsed: FanoutExtractInput = match serde_json::from_value(raw_args) {
        Ok(v) => v,
        Err(e) => {
            return ExtractPlanOutcome::Error {
                response: ToolWireResponse::error(format!("Error: {e}")),
            };
        }
    };

    if parsed.requests.is_empty() || parsed.requests.len() > 8 {
        return ExtractPlanOutcome::Error {
            response: ToolWireResponse::error(
                "Error: requests must contain between 1 and 8 items.",
            ),
        };
    }
    for r in &parsed.requests {
        if r.document_intent.trim().chars().count() < 2 {
            return ExtractPlanOutcome::Error {
                response: ToolWireResponse::error(
                    "Error: document_intent must be at least 2 characters.",
                ),
            };
        }
    }

    let secret = resolve_adapter_hmac_secret();
    let active_kid = resolve_adapter_active_kid();
    let resolved_adapter = resolve_inbound_reflex_adapter_with_artifact(
        artifact_calibration_for(ctx.artifact_cal.as_ref(), engine),
        ctx.caller_model.as_deref(),
        ctx.adapter_token.as_deref(),
        ctx.adapter_preset.as_deref(),
        ctx.meta_adapter.as_deref(),
        &secret,
        &active_kid,
    );
    let secondary_peak_override = resolved_adapter
        .adapter
        .as_ref()
        .and_then(|a| a.policy.bm25_secondary_peak_ratio);

    let round = parsed.round.unwrap_or(1).clamp(1, 15);
    let turn = parsed.turn.unwrap_or(round).clamp(1, 50);
    let turns_remaining = parsed.turns_remaining.map(|tr| tr.min(50));
    let perceived_difficulty = parsed
        .perceived_difficulty
        .unwrap_or(PerceivedDifficulty::Medium);

    let mut echoed_query_hashes: Vec<String> = Vec::new();
    for qh in parsed.seen_query_hashes.unwrap_or_default() {
        if !echoed_query_hashes.contains(&qh) && echoed_query_hashes.len() < 128 {
            echoed_query_hashes.push(qh);
        }
    }
    let mut prior_seen_extract_vec: Vec<String> = Vec::new();
    let mut prior_seen_extract_set: HashSet<String> = HashSet::new();
    for u in parsed.seen_extract_urls.unwrap_or_default() {
        let k = dedupe_url_key(&u);
        if !k.is_empty()
            && prior_seen_extract_set.insert(k.clone())
            && prior_seen_extract_vec.len() < 128
        {
            prior_seen_extract_vec.push(k);
        }
    }

    let bounded: Vec<_> = parsed.requests.into_iter().take(6).collect();
    let per_doc_max_chars = compute_batch_extract_window_budget(bounded.len());
    let mut cache_hits = 0usize;
    let mut slots = Vec::with_capacity(bounded.len());

    for (slot_idx, req) in bounded.into_iter().enumerate() {
        let url = req.url.trim().to_string();
        let formats: Vec<String> = req
            .formats
            .as_ref()
            .filter(|f| !f.is_empty())
            .map(|f| f.iter().map(|x| x.as_str().to_string()).collect())
            .unwrap_or_else(|| vec![ExtractFormat::Markdown.as_str().to_string()]);
        let fmt_refs: Vec<&str> = formats.iter().map(String::as_str).collect();

        if let Err(ssrf_err) = assert_public_http_url(&url) {
            slots.push(PlannedExtractSlot {
                slot_idx,
                url: url.clone(),
                document_intent: req.document_intent,
                formats,
                can_use_lru: false,
                prefer_upstream_cache: false,
                primary_source: None,
                primary_body: None,
                blend_fallback_body: None,
                timeout_cache_fallback_body: None,
                pre_resolved: Some(PreResolvedExtractSlot {
                    url,
                    title: String::new(),
                    extracted: false,
                    markdown: String::new(),
                    html: None,
                    error: Some(ssrf_err),
                    ssrf_blocked: true,
                }),
            });
            continue;
        }

        let u_key = dedupe_url_key(&url);
        let can_use_lru = !ctx.zdr_bypass && req.extraction_source != Some(ExtractionSource::Fetch);
        if can_use_lru && let Some(cached) = page_cache.get(&url, &fmt_refs) {
            cache_hits += 1;
            let windowed_md = if !cached.full_md.is_empty() {
                select_bm25_window_with_override(
                    &cached.full_md,
                    Some(&req.document_intent),
                    per_doc_max_chars,
                    perceived_difficulty,
                    secondary_peak_override,
                )
                .content
            } else {
                String::new()
            };
            slots.push(PlannedExtractSlot {
                slot_idx,
                url,
                document_intent: req.document_intent,
                formats,
                can_use_lru,
                prefer_upstream_cache: false,
                primary_source: None,
                primary_body: None,
                blend_fallback_body: None,
                timeout_cache_fallback_body: None,
                pre_resolved: Some(PreResolvedExtractSlot {
                    url: cached.canonical_url,
                    title: cached.title,
                    extracted: true,
                    markdown: windowed_md,
                    html: cached
                        .full_html
                        .map(|h| truncate_chars(&h, per_doc_max_chars)),
                    error: None,
                    ssrf_blocked: false,
                }),
            });
            continue;
        }

        let mut base_body = Map::new();
        base_body.insert("url".to_string(), json!(url));
        base_body.insert(
            "full_page".to_string(),
            json!({ "extraction_formats": fmt_refs }),
        );
        if let Some(to) = req.timeout {
            base_body.insert("timeout".to_string(), json!(to.clamp(2, 100)));
        }
        if let Some(pe) = req.parse_effort {
            base_body.insert("parse_effort".to_string(), json!(pe.as_str()));
        }

        let prefer_upstream_cache =
            req.extraction_source.is_none() && prior_seen_extract_set.contains(&u_key);
        let primary_src: Option<&str> =
            req.extraction_source
                .map(|s| s.as_str())
                .or(if prefer_upstream_cache {
                    Some("cache")
                } else {
                    None
                });

        let mut p_body = base_body.clone();
        if let Some(s) = primary_src {
            p_body.insert("extraction_source".to_string(), json!(s));
        }
        let blend_fallback_body = if prefer_upstream_cache {
            let mut b = base_body.clone();
            b.insert("extraction_source".to_string(), json!("blend"));
            Some(Value::Object(b))
        } else {
            None
        };
        let timeout_cache_fallback_body = if primary_src != Some("cache") {
            let mut b = base_body;
            b.insert("extraction_source".to_string(), json!("cache"));
            Some(Value::Object(b))
        } else {
            None
        };

        slots.push(PlannedExtractSlot {
            slot_idx,
            url,
            document_intent: req.document_intent,
            formats,
            can_use_lru,
            prefer_upstream_cache,
            primary_source: primary_src.map(ToString::to_string),
            primary_body: Some(Value::Object(p_body)),
            blend_fallback_body,
            timeout_cache_fallback_body,
            pre_resolved: None,
        });
    }

    ExtractPlanOutcome::Ready {
        state: Box::new(ExtractPlanState {
            round,
            turn,
            turns_remaining,
            perceived_difficulty,
            per_doc_max_chars,
            cache_hits,
            echoed_query_hashes,
            prior_seen_extract_vec,
            context: ctx,
            slots,
        }),
    }
}

/// Pure Sans-I/O `you-extract` Stage 2: LRU population, BM25 windowing, `ScoreHead` scoring, and bare-root hints.
///
/// Backward-compatible signature: the caller owns exclusive (`&mut`) cache access and is responsible
/// for any locking around the call. For lock-free scoring under a shared cache (the runtime path),
/// use [`extract_reduce_shared`], which holds the cache lock only around each write, never scoring.
pub fn extract_reduce(
    engine: Option<&S1Engine>,
    page_cache: &mut PublicPageLru,
    state: ExtractPlanState,
    responses: &[UpstreamExtractSlotResponse],
) -> ToolWireResponse {
    extract_reduce_impl(engine, state, responses, |url, formats, title, md, html| {
        page_cache.put(url, formats, title, md, html);
    })
}

/// Like [`extract_reduce`] but takes a shared `&Mutex<PublicPageLru>`: S1 scoring runs **without**
/// the cache lock held; the lock is taken only around each individual cache write.
pub fn extract_reduce_shared(
    engine: Option<&S1Engine>,
    page_cache: &Mutex<PublicPageLru>,
    state: ExtractPlanState,
    responses: &[UpstreamExtractSlotResponse],
) -> ToolWireResponse {
    extract_reduce_impl(engine, state, responses, |url, formats, title, md, html| {
        page_cache
            .lock()
            .expect("page_cache lock")
            .put(url, formats, title, md, html);
    })
}

fn extract_reduce_impl(
    engine: Option<&S1Engine>,
    state: ExtractPlanState,
    responses: &[UpstreamExtractSlotResponse],
    mut write_cache: impl FnMut(&str, &[&str], String, String, Option<String>),
) -> ToolWireResponse {
    let secret = resolve_adapter_hmac_secret();
    let active_kid = resolve_adapter_active_kid();
    let resolved_adapter = resolve_inbound_reflex_adapter_with_artifact(
        artifact_calibration_for(state.context.artifact_cal.as_ref(), engine),
        state.context.caller_model.as_deref(),
        state.context.adapter_token.as_deref(),
        state.context.adapter_preset.as_deref(),
        state.context.meta_adapter.as_deref(),
        &secret,
        &active_kid,
    );
    let active_adapter = resolved_adapter.adapter;
    let secondary_peak_override = active_adapter
        .as_ref()
        .and_then(|a| a.policy.bm25_secondary_peak_ratio);

    let resp_by_slot: HashMap<usize, &UpstreamExtractSlotResponse> =
        responses.iter().map(|r| (r.slot_idx, r)).collect();

    struct ResolvedItem {
        url: String,
        document_intent: String,
        title: String,
        extracted: bool,
        markdown: String,
        html: Option<String>,
        error: Option<String>,
        ssrf_blocked: bool,
    }

    let mut raw_items: Vec<ResolvedItem> = Vec::with_capacity(state.slots.len());
    let mut billed_list: Vec<Option<Value>> = Vec::with_capacity(state.slots.len());

    for slot in &state.slots {
        if let Some(pre) = &slot.pre_resolved {
            billed_list.push(None);
            raw_items.push(ResolvedItem {
                url: pre.url.clone(),
                document_intent: slot.document_intent.clone(),
                title: pre.title.clone(),
                extracted: pre.extracted,
                markdown: pre.markdown.clone(),
                html: pre.html.clone(),
                error: pre.error.clone(),
                ssrf_blocked: pre.ssrf_blocked,
            });
            continue;
        }

        let Some(resp) = resp_by_slot.get(&slot.slot_idx) else {
            billed_list.push(None);
            raw_items.push(ResolvedItem {
                url: slot.url.clone(),
                document_intent: slot.document_intent.clone(),
                title: String::new(),
                extracted: false,
                markdown: String::new(),
                html: None,
                error: Some("Missing upstream extract response".to_string()),
                ssrf_blocked: false,
            });
            continue;
        };

        billed_list.push(resp.billed.clone());

        if let Some(code) = resp.http_status_error {
            raw_items.push(ResolvedItem {
                url: slot.url.clone(),
                document_intent: slot.document_intent.clone(),
                title: String::new(),
                extracted: false,
                markdown: String::new(),
                html: None,
                error: Some(format!("Extract API request failed. Error code: {code}")),
                ssrf_blocked: false,
            });
            continue;
        }
        if let Some(terr) = &resp.transport_error {
            raw_items.push(ResolvedItem {
                url: slot.url.clone(),
                document_intent: slot.document_intent.clone(),
                title: String::new(),
                extracted: false,
                markdown: String::new(),
                html: None,
                error: Some(terr.clone()),
                ssrf_blocked: false,
            });
            continue;
        }

        let raw_json = resp.raw_json.as_ref().unwrap_or(&Value::Null);
        if let Some(err_val) = raw_json.get("error") {
            raw_items.push(ResolvedItem {
                url: slot.url.clone(),
                document_intent: slot.document_intent.clone(),
                title: String::new(),
                extracted: false,
                markdown: String::new(),
                html: None,
                error: Some(
                    err_val
                        .as_str()
                        .unwrap_or("Extract API returned an error")
                        .to_string(),
                ),
                ssrf_blocked: false,
            });
            continue;
        }

        let full_md = raw_json["contents"]["full_page"]["markdown"]
            .as_str()
            .unwrap_or("");
        let full_html = raw_json["contents"]["full_page"]["html"].as_str();
        let extracted = !full_md.is_empty() || full_html.is_some_and(|h| !h.is_empty());
        let resolved_url = raw_json["url"].as_str().unwrap_or(&slot.url).to_string();
        let resolved_title = raw_json["title"].as_str().unwrap_or("").to_string();

        if extracted && slot.can_use_lru && !resp.upstream_zdr {
            let fmt_refs: Vec<&str> = slot.formats.iter().map(String::as_str).collect();
            // Cache write only; S1 scoring below runs without any cache lock held.
            write_cache(
                &resolved_url,
                &fmt_refs,
                resolved_title.clone(),
                full_md.to_string(),
                full_html.map(ToString::to_string),
            );
        }

        let windowed_md = if !full_md.is_empty() {
            select_bm25_window_with_override(
                full_md,
                Some(&slot.document_intent),
                state.per_doc_max_chars,
                state.perceived_difficulty,
                secondary_peak_override,
            )
            .content
        } else {
            String::new()
        };

        raw_items.push(ResolvedItem {
            url: resolved_url,
            document_intent: slot.document_intent.clone(),
            title: resolved_title,
            extracted,
            markdown: windowed_md,
            html: full_html.map(|h| truncate_chars(h, state.per_doc_max_chars)),
            error: None,
            ssrf_blocked: false,
        });
    }

    let docs_to_score: Vec<DocToScore> = raw_items
        .iter()
        .map(|it| DocToScore {
            url: it.url.clone(),
            title: it.title.clone(),
            markdown: it.markdown.clone(),
            extracted: it.extracted,
            document_intent: it.document_intent.clone(),
        })
        .collect();
    let scored =
        score_extracted_docs_with_s1_adapted(engine, &docs_to_score, active_adapter.as_ref());
    let bare_root_floor = active_adapter
        .as_ref()
        .and_then(|a| a.policy.bare_root_min_score)
        .unwrap_or(0.65);

    let results: Vec<FanoutExtractedDocument> = raw_items
        .into_iter()
        .enumerate()
        .map(|(idx, it)| {
            let sc = scored.scores.get(idx);
            let intent_match_score = sc.map_or(0.0, |s| s.intent_match_score);
            let meets_intent = sc.is_some_and(|s| s.meets_intent);
            let hint = build_extract_recovery_hint_with_floor(
                &it.url,
                &it.document_intent,
                it.extracted,
                meets_intent,
                intent_match_score,
                &it.title,
                &it.markdown,
                bare_root_floor,
                it.ssrf_blocked,
            );
            FanoutExtractedDocument {
                url: it.url,
                document_intent: it.document_intent,
                title: it.title,
                extracted: it.extracted,
                intent_match_score,
                meets_intent,
                markdown: it.markdown,
                html: it.html,
                error: it.error,
                read_payoff_prob: None,
                hint,
            }
        })
        .collect();

    let pages_extracted = results.iter().filter(|r| r.extracted).count();
    let meeting_intent = results.iter().filter(|r| r.meets_intent).count();
    let next_round = if results.iter().any(|r| !r.meets_intent) {
        (state.round + 1).min(15)
    } else {
        state.round
    };
    let next_turn = (state.turn + 1).min(50);
    let mut updated_seen_extract = state.prior_seen_extract_vec;
    for r in &results {
        if r.extracted {
            let k = dedupe_url_key(&r.url);
            if !k.is_empty()
                && !updated_seen_extract.contains(&k)
                && updated_seen_extract.len() < 128
            {
                updated_seen_extract.push(k);
            }
        }
    }

    let adapter_applied = if resolved_adapter.explicit {
        active_adapter.as_ref().map(|a| a.preset_slug.clone())
    } else {
        None
    };

    let structured = FanoutExtractOutput {
        round: state.round,
        turn: state.turn,
        next_round,
        next_turn,
        seen_query_hashes: state.echoed_query_hashes,
        seen_extract_urls: updated_seen_extract,
        documents_requested: results.len(),
        documents_meeting_intent: meeting_intent,
        adapter_applied,
        adapter_stale: resolved_adapter.stale.then_some(true),
        results,
    };

    let usage_meta = build_you_usage_meta(
        "extract",
        pages_extracted,
        None,
        None,
        Some(pages_extracted),
        merge_billed_usage(&billed_list),
    );

    let mut reflex_meta = Map::new();
    reflex_meta.insert("schema_version".to_string(), json!("0.4.6"));
    reflex_meta.insert("round".to_string(), json!(state.round));
    reflex_meta.insert("turn".to_string(), json!(state.turn));
    if let Some(tr) = state.turns_remaining {
        reflex_meta.insert("turns_remaining".to_string(), json!(tr));
    }
    reflex_meta.insert(
        "perceived_difficulty".to_string(),
        json!(state.perceived_difficulty.as_str()),
    );
    reflex_meta.insert(
        "documents_requested".to_string(),
        json!(structured.documents_requested),
    );
    reflex_meta.insert("pages_extracted".to_string(), json!(pages_extracted));
    reflex_meta.insert("cache_hits".to_string(), json!(state.cache_hits));
    reflex_meta.insert(
        "documents_meeting_intent".to_string(),
        json!(meeting_intent),
    );
    reflex_meta.insert(
        "per_doc_char_budget".to_string(),
        json!(state.per_doc_max_chars),
    );
    reflex_meta.insert("used_s1".to_string(), json!(scored.used_s1));
    reflex_meta.insert("s1_backend".to_string(), json!(scored.backend));
    reflex_meta.insert("s1_latency_ms".to_string(), json!(scored.s1_latency_ms));

    let mut meta_map = Map::new();
    meta_map.insert("you/usage".to_string(), usage_meta);
    meta_map.insert("you/reflex".to_string(), Value::Object(reflex_meta));

    let structured_val = serde_json::to_value(&structured).unwrap_or(Value::Null);
    let prune_events = vec![PruneTraceEvent {
        stage: "extract_score_head".to_string(),
        kept: meeting_intent,
        dropped: structured
            .documents_requested
            .saturating_sub(meeting_intent),
        detail: Some(format!(
            "pages_extracted={pages_extracted} cache_hits={}",
            state.cache_hits
        )),
    }];

    ToolWireResponse {
        is_error: false,
        content: vec![serde_json::to_string(&structured_val).unwrap_or_default()],
        structured_content: Some(structured_val),
        meta: Some(meta_map),
        prune_events,
    }
}

/// Desugars Option A `rollouts[]` and Option B `items[]` into canonical `v0.4.6` `st.z` templates + inferred policy.
pub fn desugar_rollouts_and_structured_items(
    rollouts: &[CalibrateRolloutInput],
    items: &[CalibrateStructuredItemInput],
) -> (
    Vec<CalibrateCaseInput>,
    Vec<CalibrateCaseInput>,
    Vec<CalibrateCaseInput>,
    Option<AdapterPolicyWire>,
) {
    let mut worth_cases = Vec::new();
    let mut ext_cases = Vec::new();
    let mut stop_cases = Vec::new();

    for it in items.iter().take(300) {
        let intent_clean = it.intent.split_whitespace().collect::<Vec<_>>().join(" ");
        let intent_trunc: String = intent_clean.chars().take(380).collect();
        match it.kind {
            CalibrateStructuredKind::SearchHit => {
                let u_short = short_url_with_path(it.url.as_deref().unwrap_or("https://web/"), 75);
                let title_trunc: String = it
                    .title
                    .as_deref()
                    .unwrap_or("")
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .chars()
                    .take(95)
                    .collect();
                let snip_trunc: String = it
                    .snippet
                    .as_deref()
                    .unwrap_or("")
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .chars()
                    .take(360)
                    .collect();
                let sq_trunc: String = it
                    .sub_query
                    .as_deref()
                    .unwrap_or(&intent_trunc)
                    .chars()
                    .take(240)
                    .collect();
                let rank = it.native_rank.unwrap_or(1).max(1);
                worth_cases.push(CalibrateCaseInput {
                    doc_kind: CalibrateDocKind::SearchHit,
                    text: format!(
                        "Intent: {intent_trunc}\nSub-query: {sq_trunc}\nReturn kind: web_highlight\nSource: [#{rank}] {u_short} | {title_trunc}\nExcerpt: {snip_trunc}"
                    ),
                    outcome: it.outcome,
                    weight: it.weight,
                    group_id: None,
                });
            }
            CalibrateStructuredKind::ExtractedDoc => {
                let u_short = short_url_with_path(it.url.as_deref().unwrap_or("https://web/"), 80);
                let title_trunc =
                    truncate_chars(&collapse_ws(it.title.as_deref().unwrap_or(&u_short)), 140);
                let md_raw = it.markdown.as_deref().unwrap_or("");
                let snip = select_bm25_judge_snippets(md_raw, Some(&intent_trunc), 220, 680);
                ext_cases.push(CalibrateCaseInput {
                    doc_kind: CalibrateDocKind::ExtractedDoc,
                    text: format!(
                        "Intent: {intent_trunc}\nSource: {u_short} | {title_trunc}\nLead: {}\nMatched Window: {}",
                        truncate_chars(&snip.lead, 220),
                        truncate_chars(&snip.matched_window, 680)
                    ),
                    outcome: it.outcome,
                    weight: it.weight,
                    group_id: None,
                });
            }
            CalibrateStructuredKind::RoundSummary => {
                let sum_trunc: String = it
                    .snippet
                    .as_deref()
                    .unwrap_or("")
                    .chars()
                    .take(1200)
                    .collect();
                let summary_text = format!(
                    "Intent: {intent_trunc}\nDifficulty: medium\nProgress: round=1 | prior_queries=0 | prior_extracts=0\nSub-queries (1): {intent_trunc}\nTop fused returns (5 total):\n{sum_trunc}"
                );
                stop_cases.push(CalibrateCaseInput {
                    doc_kind: CalibrateDocKind::EvidencePack,
                    text: summary_text,
                    outcome: it.outcome,
                    weight: it.weight,
                    group_id: None,
                });
            }
        }
    }

    let mut exhausted_count = 0usize;
    let mut zero_ext_count = 0usize;
    for (r_idx, r) in rollouts.iter().take(150).enumerate() {
        let rollout_group = r
            .task_id
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(|s| format!("task:{}", s.trim()))
            .unwrap_or_else(|| format!("rollout:{r_idx}"));
        let max_t = r.max_turns.unwrap_or(15).max(1);
        let exhausted = r.turns_used >= max_t && !r.task_passed;
        if exhausted {
            exhausted_count += 1;
        }
        let cited_keys: HashSet<String> = r.cited_urls.iter().map(|u| dedupe_url_key(u)).collect();

        let mut extracted_meta: HashMap<String, (bool, f64)> = HashMap::new();
        let mut extract_call_count = 0usize;
        for tc in &r.tool_calls {
            if matches!(
                tc.tool.as_str(),
                "you-extract" | "you_extract" | "reflex-extract" | "reflex_extract" | "extract"
            ) {
                extract_call_count += 1;
                let doc_intent = tc
                    .arguments
                    .get("document_intent")
                    .and_then(Value::as_str)
                    .unwrap_or("Verify primary source facts");
                if let Some(docs) = tc.result.get("results").and_then(Value::as_array) {
                    for d in docs {
                        let Some(url) = d.get("url").and_then(Value::as_str) else {
                            continue;
                        };
                        let key = dedupe_url_key(url);
                        let meets = d
                            .get("meets_intent")
                            .and_then(Value::as_bool)
                            .unwrap_or(false);
                        let score = d
                            .get("intent_match_score")
                            .and_then(Value::as_f64)
                            .unwrap_or(0.5);
                        extracted_meta.insert(key.clone(), (meets, score));

                        let is_cited = cited_keys.contains(&key);
                        let ext_outcome = if r.task_passed {
                            if is_cited || (cited_keys.is_empty() && meets) {
                                Some(true)
                            } else if !cited_keys.is_empty() {
                                Some(false)
                            } else {
                                None
                            }
                        } else if !is_cited && (!meets || exhausted || !cited_keys.is_empty()) {
                            Some(false)
                        } else {
                            None
                        };

                        if let Some(out_b) = ext_outcome
                            && ext_cases.len() < 240
                        {
                            let per_doc_intent = d
                                .get("document_intent")
                                .and_then(Value::as_str)
                                .filter(|s| !s.trim().is_empty())
                                .unwrap_or(doc_intent);
                            let u_short = short_url_with_path(url, 80);
                            let raw_title = d.get("title").and_then(Value::as_str).unwrap_or("");
                            let t_clean = truncate_chars(
                                &collapse_ws(if raw_title.trim().is_empty() {
                                    &u_short
                                } else {
                                    raw_title
                                }),
                                140,
                            );
                            let intent_clean = truncate_chars(&collapse_ws(per_doc_intent), 380);
                            let md_raw = d.get("markdown").and_then(Value::as_str).unwrap_or("");
                            let snip =
                                select_bm25_judge_snippets(md_raw, Some(per_doc_intent), 220, 680);
                            ext_cases.push(CalibrateCaseInput {
                                doc_kind: CalibrateDocKind::ExtractedDoc,
                                text: format!(
                                    "Intent: {intent_clean}\nSource: {u_short} | {t_clean}\nLead: {}\nMatched Window: {}",
                                    truncate_chars(&snip.lead, 220),
                                    truncate_chars(&snip.matched_window, 680)
                                ),
                                outcome: out_b,
                                weight: Some(1.0),
                                group_id: Some(rollout_group.clone()),
                            });
                        }
                    }
                }
            }
        }
        if extract_call_count == 0 {
            zero_ext_count += 1;
        }

        let last_search_idx = r.tool_calls.iter().rposition(|tc| {
            matches!(
                tc.tool.as_str(),
                "you-search" | "you_search" | "reflex-search" | "reflex_search" | "search"
            )
        });

        let mut running_prior_queries = 0usize;
        let mut running_prior_extracts = 0usize;
        for (tc_idx, tc) in r.tool_calls.iter().enumerate() {
            if matches!(
                tc.tool.as_str(),
                "you-extract" | "you_extract" | "reflex-extract" | "reflex_extract" | "extract"
            ) {
                let n_ext = tc
                    .arguments
                    .get("requests")
                    .or_else(|| tc.arguments.get("urls"))
                    .and_then(Value::as_array)
                    .map_or(1, Vec::len);
                running_prior_extracts = (running_prior_extracts + n_ext).min(128);
                continue;
            }
            if !matches!(
                tc.tool.as_str(),
                "you-search" | "you_search" | "reflex-search" | "reflex_search" | "search"
            ) {
                continue;
            }
            let cur_prior_queries = tc
                .arguments
                .get("seen_query_hashes")
                .and_then(Value::as_array)
                .map_or(running_prior_queries, Vec::len)
                .min(128);
            let cur_prior_extracts = tc
                .arguments
                .get("seen_extract_urls")
                .and_then(Value::as_array)
                .map_or(running_prior_extracts, Vec::len)
                .min(128);
            let is_last_search = last_search_idx == Some(tc_idx);
            let intent = tc
                .arguments
                .get("intent")
                .and_then(Value::as_str)
                .unwrap_or("");
            let sq_vec: Vec<String> = tc
                .arguments
                .get("sub_queries")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|q| q.get("query").and_then(Value::as_str))
                        .filter(|s| !s.trim().is_empty())
                        .map(ToString::to_string)
                        .collect()
                })
                .unwrap_or_default();
            let first_sq = sq_vec.first().map_or(intent, String::as_str);
            let round = tc
                .arguments
                .get("round")
                .and_then(Value::as_u64)
                .unwrap_or(1) as usize;
            let diff_str = tc
                .result
                .get("perceived_difficulty")
                .or_else(|| tc.arguments.get("perceived_difficulty"))
                .and_then(Value::as_str)
                .unwrap_or("medium");

            if let Some(ev) = tc.result.get("evidence").and_then(Value::as_array) {
                let intent_380 = truncate_chars(&collapse_ws(intent), 380);
                let mut summary_lines = Vec::new();
                for (idx, hit) in ev.iter().enumerate() {
                    let Some(url) = hit.get("url").and_then(Value::as_str) else {
                        continue;
                    };
                    let key = dedupe_url_key(url);
                    let u_short = short_url_with_path(url, 75);
                    let title = collapse_ws(hit.get("title").and_then(Value::as_str).unwrap_or(""));
                    let snippet = collapse_ws(
                        hit.get("highlights")
                            .or_else(|| hit.get("snippet"))
                            .and_then(Value::as_str)
                            .unwrap_or(""),
                    );
                    let matched_sq = hit
                        .get("matched_query")
                        .and_then(Value::as_str)
                        .filter(|s| !s.trim().is_empty())
                        .unwrap_or(first_sq);
                    if summary_lines.len() < 5 {
                        summary_lines.push(format!(
                            "{}. [{}] {}: {}",
                            summary_lines.len() + 1,
                            u_short,
                            truncate_chars(&title, 95),
                            truncate_chars(&snippet, 210)
                        ));
                    }

                    if let Some(&(meets, _)) = extracted_meta.get(&key) {
                        let is_cited = cited_keys.contains(&key);
                        let w_outcome = if r.task_passed {
                            if is_cited || (cited_keys.is_empty() && meets) {
                                Some(true)
                            } else if !cited_keys.is_empty() {
                                Some(false)
                            } else {
                                None
                            }
                        } else if !is_cited && (!meets || exhausted || !cited_keys.is_empty()) {
                            Some(false)
                        } else {
                            None
                        };
                        if let Some(out_b) = w_outcome
                            && worth_cases.len() < 240
                        {
                            let rank = idx + 1;
                            worth_cases.push(CalibrateCaseInput {
                                doc_kind: CalibrateDocKind::SearchHit,
                                text: format!(
                                    "Intent: {intent_380}\nSub-query: {}\nReturn kind: web_highlight\nSource: [#{rank}] {u_short} | {}\nExcerpt: {}",
                                    truncate_chars(matched_sq, 240),
                                    truncate_chars(&title, 95),
                                    truncate_chars(&snippet, 360)
                                ),
                                outcome: out_b,
                                weight: Some(1.0),
                                group_id: Some(rollout_group.clone()),
                            });
                        }
                    }
                }

                if !summary_lines.is_empty() && stop_cases.len() < 240 {
                    let stop_outcome = if is_last_search && r.task_passed && !exhausted {
                        Some(true)
                    } else if (!is_last_search && r.task_passed) || (exhausted && round <= 2) {
                        Some(false)
                    } else {
                        None
                    };
                    if let Some(s_out) = stop_outcome {
                        let sub_joined = truncate_chars(
                            &sq_vec
                                .iter()
                                .take(4)
                                .cloned()
                                .collect::<Vec<_>>()
                                .join(" ; "),
                            260,
                        );
                        let sub_hdr = if sub_joined.is_empty() {
                            "(none)"
                        } else {
                            &sub_joined
                        };
                        let ev_text = format!(
                            "Intent: {intent_380}\nDifficulty: {diff_str}\nProgress: round={} | prior_queries={cur_prior_queries} | prior_extracts={cur_prior_extracts}\nSub-queries ({}): {sub_hdr}\nTop fused returns ({} total):\n{}",
                            round.max(1),
                            sq_vec.len().max(1),
                            ev.len(),
                            summary_lines.join("\n")
                        );
                        stop_cases.push(CalibrateCaseInput {
                            doc_kind: CalibrateDocKind::EvidencePack,
                            text: ev_text,
                            outcome: s_out,
                            weight: Some(1.0),
                            group_id: Some(rollout_group.clone()),
                        });
                    }
                }
            }
            running_prior_queries = (running_prior_queries + sq_vec.len().max(1)).min(128);
        }
    }

    let inferred_pol = if !rollouts.is_empty() {
        let total = rollouts.len() as f64;
        let ex_rate = (exhausted_count as f64) / total;
        let z_rate = (zero_ext_count as f64) / total;
        if ex_rate >= 0.22 {
            Some(AdapterPolicyWire {
                round2_hard_ceiling: Some(7),
                round3_max_extract_urls: Some(1),
                bm25_secondary_peak_ratio: Some(0.64),
                bare_root_min_score: None,
                broad_taper_round: Some(6),
                ..Default::default()
            })
        } else if z_rate >= 0.15 {
            Some(AdapterPolicyWire {
                round2_hard_ceiling: None,
                round3_max_extract_urls: Some(2),
                bm25_secondary_peak_ratio: Some(0.55),
                bare_root_min_score: None,
                doc_meets_intent_floor: Some(0.42),
                min_answer_round: Some(3),
                ..Default::default()
            })
        } else {
            None
        }
    } else {
        None
    };

    (worth_cases, ext_cases, stop_cases, inferred_pol)
}

/// Stateless `you-calibrate` execution over `S1Engine`.
pub fn calibrate(engine: Option<&S1Engine>, mut raw_args: Value) -> ToolWireResponse {
    if let Some(obj) = raw_args.as_object_mut() {
        obj.remove("__meta_adapter");
    }
    let payload_len = serde_json::to_vec(&raw_args).map_or(0, |b| b.len());
    if payload_len > 16 * 1024 * 1024 {
        return ToolWireResponse::error(format!(
            "Error: Calibration payload exceeds 16777216 byte limit ({payload_len} bytes)."
        ));
    }
    let parsed: CalibrateInput = match serde_json::from_value(raw_args) {
        Ok(v) => v,
        Err(e) => return ToolWireResponse::error(format!("Error: {e}")),
    };

    let base_adapter_ref = parsed
        .base_adapter
        .as_deref()
        .or(parsed.preset_base.as_deref());
    let secret = resolve_adapter_hmac_secret();
    let kid = resolve_adapter_active_kid();

    let artifact_cal = engine.map(S1Engine::artifact_calibration);
    let active_fp = expected_fingerprint_for_artifact(artifact_cal).to_string();
    let schema_ver = "0.4.6";

    if !parsed.rollouts.is_empty() || !parsed.items.is_empty() {
        let (worth_raw, ext_raw, stop_raw, inferred_pol) =
            desugar_rollouts_and_structured_items(&parsed.rollouts, &parsed.items);
        if worth_raw.is_empty() && ext_raw.is_empty() && stop_raw.is_empty() {
            return ToolWireResponse::error(
                "Error: No observable search/extract calibration states found in supplied rollouts/items.",
            );
        }

        let mut s1_latency_ms = 0u64;
        let mut enc_worth = Vec::new();
        let mut enc_ext = Vec::new();
        let mut enc_stop = Vec::new();

        if !worth_raw.is_empty() {
            let Some((v, dt)) =
                encode_calibration_cases_with_s1(engine, CalibrateTarget::WorthReading, &worth_raw)
            else {
                return ToolWireResponse::error(
                    "Error: System 1 encoder unavailable for you-calibrate.",
                );
            };
            enc_worth = v;
            s1_latency_ms += dt;
        }
        if !ext_raw.is_empty() {
            let Some((v, dt)) = encode_calibration_cases_with_s1(
                engine,
                CalibrateTarget::ExtractRelevance,
                &ext_raw,
            ) else {
                return ToolWireResponse::error(
                    "Error: System 1 encoder unavailable for you-calibrate.",
                );
            };
            enc_ext = v;
            s1_latency_ms += dt;
        }
        if !stop_raw.is_empty() {
            let Some((v, dt)) =
                encode_calibration_cases_with_s1(engine, CalibrateTarget::NextStepStop, &stop_raw)
            else {
                return ToolWireResponse::error(
                    "Error: System 1 encoder unavailable for you-calibrate.",
                );
            };
            enc_stop = v;
            s1_latency_ms += dt;
        }

        let joint = match fit_joint_calibrated_adapter_with_artifact(
            artifact_cal,
            &enc_worth,
            &enc_ext,
            &enc_stop,
            base_adapter_ref,
            inferred_pol.as_ref(),
            parsed.policy_overrides.as_ref(),
            40,
            &secret,
            &kid,
        ) {
            Ok(j) => j,
            Err(e) => return ToolWireResponse::error(format!("Error: {e}")),
        };

        let byte_length = joint.adapter_token.as_ref().map(String::len);
        let out = CalibrateOutput {
            graduated: joint.graduated,
            encoder_fingerprint: active_fp,
            kid,
            cv_report: joint.cv_report,
            blind_spots_summary: joint.blind_spots_summary,
            adapter_token: joint.adapter_token,
            fallback_adapter_token: joint.fallback_adapter_token,
            byte_length,
        };

        let mut reflex_meta = Map::new();
        reflex_meta.insert("schema_version".to_string(), json!(schema_ver));
        reflex_meta.insert("mode".to_string(), json!("joint-int8"));
        reflex_meta.insert("graduated".to_string(), json!(out.graduated));
        reflex_meta.insert("s1_backend".to_string(), json!("rust-cpu"));
        reflex_meta.insert("s1_latency_ms".to_string(), json!(s1_latency_ms));

        let mut meta_map = Map::new();
        meta_map.insert("you/reflex".to_string(), Value::Object(reflex_meta));

        let out_val = serde_json::to_value(&out).unwrap_or(Value::Null);
        return ToolWireResponse {
            is_error: false,
            content: vec![serde_json::to_string(&out_val).unwrap_or_default()],
            structured_content: Some(out_val),
            meta: Some(meta_map),
            prune_events: Vec::new(),
        };
    }

    if parsed.cases.is_empty() || parsed.cases.len() > 300 {
        return ToolWireResponse::error(
            "Error: Provide non-empty `rollouts`, `items`, or `cases` (1..300 items).",
        );
    }

    let Some((encoded, s1_latency_ms)) =
        encode_calibration_cases_with_s1(engine, parsed.target, &parsed.cases)
    else {
        return ToolWireResponse::error("Error: System 1 encoder unavailable for you-calibrate.");
    };

    let (_, fallback_tok) =
        resolve_base_adapter_prior_with_artifact(artifact_cal, base_adapter_ref, &secret, &kid);
    let fit = match fit_calibrated_adapter_from_cases_with_artifact(
        artifact_cal,
        parsed.target.as_str(),
        &encoded,
        base_adapter_ref,
        parsed.policy_overrides.as_ref(),
        60,
        &secret,
        &kid,
    ) {
        Ok(f) => f,
        Err(e) => return ToolWireResponse::error(format!("Error: {e}")),
    };

    let byte_length = fit.adapter_token.as_ref().map(String::len);
    let out = CalibrateOutput {
        graduated: fit.graduated,
        encoder_fingerprint: active_fp,
        kid,
        cv_report: fit.cv_report,
        blind_spots_summary: fit.blind_spots_summary,
        adapter_token: fit.adapter_token,
        fallback_adapter_token: (!fit.graduated).then_some(fallback_tok).flatten(),
        byte_length,
    };

    let mut reflex_meta = Map::new();
    reflex_meta.insert("schema_version".to_string(), json!(schema_ver));
    reflex_meta.insert("target".to_string(), json!(parsed.target.as_str()));
    reflex_meta.insert("cases".to_string(), json!(parsed.cases.len()));
    reflex_meta.insert("graduated".to_string(), json!(out.graduated));
    reflex_meta.insert("s1_backend".to_string(), json!("rust-cpu"));
    reflex_meta.insert("s1_latency_ms".to_string(), json!(s1_latency_ms));

    let mut meta_map = Map::new();
    meta_map.insert("you/reflex".to_string(), Value::Object(reflex_meta));

    let out_val = serde_json::to_value(&out).unwrap_or(Value::Null);
    ToolWireResponse {
        is_error: false,
        content: vec![serde_json::to_string(&out_val).unwrap_or_default()],
        structured_content: Some(out_val),
        meta: Some(meta_map),
        prune_events: Vec::new(),
    }
}
