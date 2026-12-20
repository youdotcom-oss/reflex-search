//! Sans-I/O execution pipeline (`search_plan`/`search_reduce`, `extract_plan`/`extract_reduce`, `calibrate`)
//! shared across Rust `stdio` MCP, Bun HTTP MCP (`/mcp/reflex`), and Python `ydc_grounded_inference` (`web_auto`).

use crate::adapter::{
    resolve_adapter_active_kid, resolve_adapter_hmac_secret,
    resolve_inbound_reflex_adapter_with_artifact,
};
use crate::bm25::{compute_batch_extract_window_budget, select_bm25_window_with_override};
use crate::judge::{
    DocToScore, build_extract_recovery_hint_with_floor, score_extracted_docs_with_s1_adapted,
};
use crate::page_cache::{PublicPageLru, document_url};
use crate::s1_engine::S1Engine;
use crate::schemas::{
    ExtractFormat, ExtractionSource, FanoutExtractInput, FanoutExtractOutput,
    FanoutExtractedDocument, FanoutSearchInput, FanoutSearchOutput, FanoutSubQueryInput,
    PerceivedDifficulty, SearchExtractionMode, UnifiedEvidenceItem,
};
use crate::search::{
    SearchOverrides, ZERO_RESULT_RETRY_GUIDANCE, dedupe_url_key, domain_of_url,
    hash_normalized_query_key, prepare_branch, relax_quoted_constraints,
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
    pub search_overrides: SearchOverrides,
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
    pub adapter_applied: Option<String>,
    pub adapter_stale: Option<bool>,
    pub warnings: Vec<String>,
    pub context: PlanContext,
    pub branches: Vec<PlannedSearchBranch>,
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

fn coerce_extract_args(raw_args: &mut Value) {
    if let Some(arr) = raw_args.get_mut("requests").and_then(Value::as_array_mut) {
        for item in arr {
            if let Some(r_obj) = item.as_object_mut() {
                coerce_uint_field(r_obj, "timeout");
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

fn branch_hash(prep: &crate::search::PreparedSubQuery, ctx: &PlanContext) -> String {
    let mut body = prep.body.clone();
    body["query"] = Value::String(prep.query.to_ascii_lowercase());
    if ctx.zdr_bypass {
        body.as_object_mut().unwrap().remove("knowledge");
    }
    hash_normalized_query_key(&body.to_string())
}
/// Validate and plan a single search, including its optional relaxed retry.
pub fn search_plan(
    engine: Option<&S1Engine>,
    mut raw_args: Value,
    ctx: PlanContext,
) -> SearchPlanOutcome {
    if let Some(fields) = raw_args.as_object_mut() {
        for key in ["count", "offset", "crawl_timeout"] {
            coerce_uint_field(fields, key);
        }
        coerce_array_field(fields, "exclude_domains", true);
    }

    let mut parsed: FanoutSearchInput = match serde_json::from_value(raw_args) {
        Ok(v) => v,
        Err(e) => {
            return SearchPlanOutcome::Error {
                response: ToolWireResponse::error(format!("Error: {e}")),
            };
        }
    };
    if let Err(msg) = ctx.search_overrides.apply(&mut parsed.search) {
        return SearchPlanOutcome::Error {
            response: ToolWireResponse::error(format!("Error: {msg}")),
        };
    }

    if parsed.intent.trim().is_empty() || parsed.search.query.trim().is_empty() {
        return SearchPlanOutcome::Error {
            response: ToolWireResponse::error("Error: query and intent must be nonempty."),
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
    let adapter_applied = if resolved_adapter.explicit {
        resolved_adapter.adapter.map(|a| a.preset_slug.clone())
    } else {
        None
    };
    let sub = parsed.search;
    let prep = match prepare_branch(&sub, &ctx.search_overrides) {
        Ok(p) => p,
        Err(e) => {
            return SearchPlanOutcome::Error {
                response: ToolWireResponse::error(format!("Error: {e}")),
            };
        }
    };
    let q_hash = branch_hash(&prep, &ctx);
    let primary_body = strip_knowledge_if_zdr(prep.body, ctx.zdr_bypass);

    let mut relaxed_query = None;
    let mut relaxed_fallback_body = None;
    if ctx.max_branches != Some(1) && sub.query.contains('"') {
        let rq = relax_quoted_constraints(&sub.query);
        if !rq.is_empty() && rq != sub.query {
            let mut retry_sub = sub.clone();
            retry_sub.query = rq;
            if let Ok(retry_prep) = prepare_branch(&retry_sub, &ctx.search_overrides) {
                relaxed_query = Some(retry_prep.query);
                relaxed_fallback_body =
                    Some(strip_knowledge_if_zdr(retry_prep.body, ctx.zdr_bypass));
            }
        }
    }

    let branch = PlannedSearchBranch {
        branch_idx: 0,
        sub_query: sub,
        normalized_query: prep.query,
        q_hash,
        primary_body,
        relaxed_query,
        relaxed_fallback_body,
    };
    SearchPlanOutcome::Ready {
        state: Box::new(SearchPlanState {
            intent: parsed.intent,
            adapter_applied,
            adapter_stale: resolved_adapter.stale.then_some(true),
            warnings: resolved_adapter.warning.into_iter().collect(),
            context: ctx,
            branches: vec![branch],
        }),
    }
}

/// Reduce one final upstream response. A relaxed retry replaces the empty primary result.
pub fn search_reduce(
    _engine: Option<&S1Engine>,
    state: SearchPlanState,
    responses: &[UpstreamSearchBranchResponse],
) -> ToolWireResponse {
    let ([branch], [response]) = (state.branches.as_slice(), responses) else {
        return ToolWireResponse::error("Error: expected one search response.");
    };
    if branch.branch_idx != 0 || response.branch_idx != 0 {
        return ToolWireResponse::error("Error: unexpected search response index.");
    }
    if let Some(error) = response
        .fatal_error
        .as_ref()
        .or(response.recoverable_error.as_ref())
    {
        return ToolWireResponse::error(format!("Error: {error}"));
    }
    let query = response
        .executed_query
        .as_ref()
        .unwrap_or(&branch.normalized_query);
    let results = &response.data["results"];
    let mut evidence = Vec::new();
    let mut knowledge = HashSet::new();
    const MAX_ITEMS: usize = 12;
    if !state.context.zdr_bypass {
        for k in results["knowledge"].as_array().into_iter().flatten() {
            let title = k["title"].as_str().unwrap_or_default();
            let description = k["description"].as_str().unwrap_or_default();
            let data = k
                .get("data")
                .and_then(|d| serde_json::from_value(d.clone()).ok());
            if (title.is_empty() && description.is_empty() && data.is_none())
                || crate::judge::has_no_data_disclaimer(description, data.as_ref())
            {
                continue;
            }
            let key = (
                k["type"].as_str(),
                title.to_lowercase(),
                description.to_lowercase(),
                k["as_of"].as_str(),
                k["data"].to_string(),
            );
            if !knowledge.insert(key) || evidence.len() >= MAX_ITEMS {
                continue;
            }
            let attribution = k["attribution"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|a| a["name"].as_str().or_else(|| a.as_str()))
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect();
            evidence.push(UnifiedEvidenceItem::Knowledge {
                knowledge_type: k["type"].as_str().map(str::to_owned),
                data,
                title: title.into(),
                description: description.into(),
                attribution,
                as_of: k["as_of"].as_str().map(str::to_owned),
                matched_query: query.clone(),
            });
        }
    }
    let mut passages = crate::passages::Passages::default();
    let mut indices = HashMap::<String, usize>::new();
    for hit in ["web", "news"]
        .into_iter()
        .flat_map(|section| results[section].as_array().into_iter().flatten())
    {
        let Some(url) = hit["url"].as_str().filter(|s| !s.trim().is_empty()) else {
            continue;
        };
        let key = dedupe_url_key(url);
        let age = hit["page_age"].as_str().map(str::to_owned);
        if let Some(&i) = indices.get(&key) {
            if let Some(UnifiedEvidenceItem::WebHighlight { page_age, .. }) = evidence.get_mut(i) {
                if page_age.is_none() {
                    *page_age = age;
                }
                passages.add(&key, hit);
            }
            continue;
        }
        indices.insert(key.clone(), evidence.len());
        if evidence.len() >= MAX_ITEMS {
            continue;
        }
        passages.add(&key, hit);
        evidence.push(UnifiedEvidenceItem::WebHighlight {
            source_id: crate::search::source_id(url),
            url: url.into(),
            domain: domain_of_url(url),
            title: hit["title"].as_str().unwrap_or_default().into(),
            highlights: String::new(),
            page_age: age,
            matched_query: query.clone(),
        });
    }
    let mut warnings = state.warnings;
    let selected = passages.select(&state.intent, &mut evidence);
    if evidence.iter().any(|item|matches!(item, UnifiedEvidenceItem::WebHighlight{highlights,..} if highlights.is_empty())) {
        warnings.push("Empty highlights indicate a source link only. Use you-extract for required facts not shown.".into());
    }
    let output = FanoutSearchOutput {
        intent: state.intent,
        adapter_applied: state.adapter_applied,
        adapter_stale: state.adapter_stale,
        warnings: (!warnings.is_empty()).then_some(warnings),
        zero_result_guidance: evidence
            .is_empty()
            .then(|| ZERO_RESULT_RETRY_GUIDANCE.to_string()),
        evidence,
    };
    let mode = branch.sub_query.extraction.unwrap_or_default();
    let crawled = (mode == SearchExtractionMode::FullPage).then(|| {
        results["web"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|hit| {
                !hit["contents"]["markdown"].is_null() || !hit["contents"]["html"].is_null()
            })
            .count()
    });
    let source = crawled
        .and(branch.sub_query.extraction_source)
        .map(|s| s.as_str());
    let usage = build_you_usage_meta(
        "search",
        output.evidence.len(),
        Some(mode.as_str()),
        source,
        crawled,
        merge_billed_usage(std::slice::from_ref(&response.billed)),
    );
    let meta = json!({"you/usage":usage,"you/reflex":{
        "schema_version":"0.5.0","atomic":"field","queries_proposed":1,"queries_accepted":1,
        "queries_relaxed":usize::from(response.used_relaxed_retry),"search_calls":response.calls_made.max(1),
        "evidence_returned":output.evidence.len(),"filtered_returns":indices.len()+knowledge.len()-output.evidence.len(),
        "used_s1":false,"s1_backend":"none","s1_latency_ms":0
    }});
    let structured = json!(output);
    let mut content = vec![crate::passages::caller_text(&structured, selected)];
    content.extend(output.zero_result_guidance);
    ToolWireResponse {
        is_error: false,
        content,
        structured_content: Some(structured),
        meta: meta.as_object().cloned(),
        prune_events: Vec::new(),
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
    #[serde(skip)]
    indexed_source: Option<(String, Arc<crate::evidence::Index>)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtractPlanState {
    pub per_doc_max_chars: usize,
    pub cache_hits: usize,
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

impl ExtractPlanState {
    // At most six slots. Compare effective requests after validation, not just URLs.
    fn fetch_for(&self, slot: &PlannedExtractSlot) -> usize {
        self.slots
            .iter()
            .find(|other| {
                other.pre_resolved.is_none()
                    && slot.primary_body.is_some()
                    && other.primary_body == slot.primary_body
                    && other.prefer_upstream_cache == slot.prefer_upstream_cache
                    && other.blend_fallback_body == slot.blend_fallback_body
                    && other.timeout_cache_fallback_body == slot.timeout_cache_fallback_body
            })
            .map_or(slot.slot_idx, |first| first.slot_idx)
    }

    /// Dispatch these slots once per batch. Reduction still returns one result per intent.
    pub fn fetch_slots(&self) -> impl Iterator<Item = &PlannedExtractSlot> {
        self.slots
            .iter()
            .filter(|slot| slot.pre_resolved.is_none() && self.fetch_for(slot) == slot.slot_idx)
    }
}

fn citation_url(resolved: &str, requested: &str) -> String {
    let anchor = &requested[document_url(requested).len()..];
    if anchor.is_empty() {
        resolved.to_owned()
    } else {
        format!("{}{anchor}", document_url(resolved))
    }
}

/// Pure Sans-I/O `you-extract` Stage 1: SSRF check, ZDR-safe `PublicPageLru` lookup, and `/v1/extract` body planning.
pub fn extract_plan(
    engine: Option<&S1Engine>,
    page_cache: &mut PublicPageLru,
    mut raw_args: Value,
    ctx: PlanContext,
) -> ExtractPlanOutcome {
    coerce_extract_args(&mut raw_args);

    let parsed: FanoutExtractInput = match serde_json::from_value(raw_args) {
        Ok(v) => v,
        Err(e) => {
            return ExtractPlanOutcome::Error {
                response: ToolWireResponse::error(format!("Error: {e}")),
            };
        }
    };

    if !(1..=6).contains(&parsed.requests.len()) {
        return ExtractPlanOutcome::Error {
            response: ToolWireResponse::error(
                "Error: requests must contain between 1 and 6 items.",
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

    let bounded = parsed.requests;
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
                    indexed_source: None,
                }),
            });
            continue;
        }

        let source = req.extraction_source.unwrap_or(ExtractionSource::Blend);
        // Only standard parses belong in the public page cache.
        let can_use_lru = !ctx.zdr_bypass
            && source != ExtractionSource::Fetch
            && !matches!(req.parse_effort, Some(crate::schemas::ParseEffort::Lite));
        if can_use_lru && let Some(cached) = page_cache.get(&url, &fmt_refs) {
            cache_hits += 1;
            let windowed_md = if !cached.full_md.is_empty() {
                select_bm25_window_with_override(
                    &cached.full_md,
                    Some(&req.document_intent),
                    per_doc_max_chars,
                    PerceivedDifficulty::Medium,
                    secondary_peak_override,
                )
                .content
            } else {
                String::new()
            };
            let cached_url = citation_url(&cached.canonical_url, &url);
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
                    url: cached_url,
                    title: cached.title,
                    extracted: true,
                    markdown: windowed_md,
                    indexed_source: cached.index.map(|idx| (cached.full_md, idx)),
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
        base_body.insert("url".to_string(), json!(document_url(&url)));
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

        base_body.insert("extraction_source".to_string(), json!(source));
        let timeout_cache_fallback_body = if source != ExtractionSource::Cache {
            let mut b = base_body.clone();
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
            prefer_upstream_cache: false,
            primary_source: Some(source.as_str().to_string()),
            primary_body: Some(Value::Object(base_body)),
            blend_fallback_body: None,
            timeout_cache_fallback_body,
            pre_resolved: None,
        });
    }

    ExtractPlanOutcome::Ready {
        state: Box::new(ExtractPlanState {
            per_doc_max_chars,
            cache_hits,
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
    extract_reduce_impl(
        engine,
        state,
        responses,
        |url, formats, title, md, html, index| {
            page_cache.put_indexed(url, formats, title, md, html, index);
        },
    )
}

/// Like [`extract_reduce`] but takes a shared `&Mutex<PublicPageLru>`: S1 scoring runs **without**
/// the cache lock held; the lock is taken only around each individual cache write.
pub fn extract_reduce_shared(
    engine: Option<&S1Engine>,
    page_cache: &Mutex<PublicPageLru>,
    state: ExtractPlanState,
    responses: &[UpstreamExtractSlotResponse],
) -> ToolWireResponse {
    extract_reduce_impl(
        engine,
        state,
        responses,
        |url, formats, title, md, html, index| {
            page_cache
                .lock()
                .expect("page_cache lock")
                .put_indexed(url, formats, title, md, html, index);
        },
    )
}

fn select_window(
    engine: Option<&S1Engine>,
    index: Option<&Arc<crate::evidence::Index>>,
    text: &str,
    goal: &str,
    baseline: String,
    max: usize,
) -> String {
    if let (Some(e), Some(idx)) = (engine, index) {
        let cost = |s: &str| e.encode_piece(s).len();
        return idx
            .select(text, goal, &baseline, max, cost(&baseline), cost)
            .text;
    }

    baseline
}

fn extract_reduce_impl(
    engine: Option<&S1Engine>,
    state: ExtractPlanState,
    responses: &[UpstreamExtractSlotResponse],
    mut write_cache: impl FnMut(
        &str,
        &[&str],
        String,
        String,
        Option<String>,
        Option<Arc<crate::evidence::Index>>,
    ),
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
    let mut indexes = HashMap::new();
    let mut shared_fetches = 0usize;

    for slot in &state.slots {
        if let Some(pre) = &slot.pre_resolved {
            billed_list.push(None);
            raw_items.push(ResolvedItem {
                url: pre.url.clone(),
                document_intent: slot.document_intent.clone(),
                title: pre.title.clone(),
                extracted: pre.extracted,
                markdown: if let Some((body, idx)) = &pre.indexed_source {
                    select_window(
                        engine,
                        Some(idx),
                        body,
                        &slot.document_intent,
                        pre.markdown.clone(),
                        state.per_doc_max_chars,
                    )
                } else {
                    pre.markdown.clone()
                },
                html: pre.html.clone(),
                error: pre.error.clone(),
                ssrf_blocked: pre.ssrf_blocked,
            });
            continue;
        }

        // Older Sans-I/O hosts may send every slot. Respect and bill each actual reply.
        let Some(resp) = resp_by_slot
            .get(&slot.slot_idx)
            .or_else(|| resp_by_slot.get(&state.fetch_for(slot)))
        else {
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

        let shared = resp.slot_idx != slot.slot_idx;
        if shared {
            shared_fetches += 1;
        } else {
            billed_list.push(resp.billed.clone());
        }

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
        let resolved_url = raw_json["url"]
            .as_str()
            .unwrap_or_else(|| document_url(&slot.url));
        let resolved_title = raw_json["title"].as_str().unwrap_or("").to_string();

        let index = indexes
            .entry(resp.slot_idx)
            .or_insert_with(|| engine.and_then(|_| crate::evidence::Index::build(full_md)));
        if !shared && extracted && slot.can_use_lru && !resp.upstream_zdr {
            let fmt_refs: Vec<&str> = slot.formats.iter().map(String::as_str).collect();
            // Cache write only; S1 scoring below runs without any cache lock held.
            write_cache(
                resolved_url,
                &fmt_refs,
                resolved_title.clone(),
                full_md.to_string(),
                full_html.map(ToString::to_string),
                index.clone(),
            );
        }

        let windowed_md = if !full_md.is_empty() {
            select_bm25_window_with_override(
                full_md,
                Some(&slot.document_intent),
                state.per_doc_max_chars,
                PerceivedDifficulty::Medium,
                secondary_peak_override,
            )
            .content
        } else {
            String::new()
        };

        raw_items.push(ResolvedItem {
            url: citation_url(resolved_url, &slot.url),
            document_intent: slot.document_intent.clone(),
            title: resolved_title,
            extracted,
            markdown: select_window(
                engine,
                index.as_ref(),
                full_md,
                &slot.document_intent,
                windowed_md,
                state.per_doc_max_chars,
            ),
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
                source_id: it.extracted.then(|| crate::search::source_id(&it.url)),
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
    let adapter_applied = if resolved_adapter.explicit {
        active_adapter.as_ref().map(|a| a.preset_slug.clone())
    } else {
        None
    };

    let structured = FanoutExtractOutput {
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
    reflex_meta.insert("schema_version".to_string(), json!("0.5.0"));
    reflex_meta.insert(
        "documents_requested".to_string(),
        json!(structured.documents_requested),
    );
    reflex_meta.insert("pages_extracted".to_string(), json!(pages_extracted));
    reflex_meta.insert("cache_hits".to_string(), json!(state.cache_hits));
    if shared_fetches > 0 {
        reflex_meta.insert("coalesced_requests".to_string(), json!(shared_fetches));
    }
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

/// Stateless `you-calibrate` execution over `S1Engine`.
pub fn calibrate(engine: Option<&S1Engine>, raw_args: Value) -> ToolWireResponse {
    let payload_len = serde_json::to_vec(&raw_args).map_or(0, |b| b.len());
    if payload_len > 16 * 1024 * 1024 {
        return ToolWireResponse::error(format!(
            "Error: Calibration payload exceeds 16777216 byte limit ({payload_len} bytes)."
        ));
    }
    if let Some(e) = engine {
        return serde_json::from_value(raw_args)
            .map_err(anyhow::Error::from)
            .and_then(|input| crate::adapter::calibration::calibrate(e, input))
            .unwrap_or_else(|err| {
                ToolWireResponse::error(format!("Error: consolidated calibration: {err}"))
            });
    }
    ToolWireResponse::error("Error: Reflex Search model required for calibration".to_owned())
}
