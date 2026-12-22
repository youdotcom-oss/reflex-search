//! Intent terms, document scoring and extraction recovery.

use crate::adapter::{VerifiedReflexAdapter, apply_adapter_prob_shift};
use crate::bm25::select_bm25_judge_snippets;
use crate::s1_engine::S1Engine;
use crate::schemas::{ExtractHintAction, ExtractRecoveryHint};
use crate::search::domain_of_url;
use regex::Regex;
use serde_json::{Map, Value, json};
use std::collections::HashSet;
use std::sync::OnceLock;
use std::time::Instant;
use url::Url;

const INTENT_TOKEN_STOPWORDS: &[&str] = &[
    "in",
    "on",
    "at",
    "to",
    "of",
    "or",
    "by",
    "as",
    "is",
    "it",
    "be",
    "an",
    "do",
    "if",
    "so",
    "my",
    "we",
    "up",
    "no",
    "vs",
    "de",
    "la",
    "el",
    "en",
    "et",
    "le",
    "du",
    "the",
    "and",
    "for",
    "are",
    "was",
    "has",
    "not",
    "all",
    "its",
    "per",
    "inc",
    "what",
    "which",
    "when",
    "where",
    "whose",
    "from",
    "that",
    "this",
    "with",
    "have",
    "were",
    "been",
    "their",
    "there",
    "about",
    "between",
    "according",
    "find",
    "show",
    "list",
    "give",
    "state",
    "site",
    "http",
    "https",
];

#[derive(Debug, Clone, serde::Deserialize)]
pub struct DocToScore {
    pub url: String,
    pub title: String,
    pub markdown: String,
    pub extracted: bool,
    pub document_intent: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DocScore {
    pub intent_match_score: f64,
    pub meets_intent: bool,
}

#[derive(Debug, Clone)]
pub struct ExtractScoreOutcome {
    pub scores: Vec<DocScore>,
    pub used_s1: bool,
    pub backend: &'static str,
    pub s1_latency_ms: u64,
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    s.chars().take(max_chars).collect()
}

fn collapse_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

pub fn short_url_with_path(raw_url: &str, max_len: usize) -> String {
    static JSESS_RE: OnceLock<Regex> = OnceLock::new();
    static NOISY_Q_RE: OnceLock<Regex> = OnceLock::new();
    let jsess_re = JSESS_RE
        .get_or_init(|| Regex::new(r"(?i);[a-z0-9_=-]+![^/?#]*|;jsessionid[^/?#]*").unwrap());
    let noisy_q_re =
        NOISY_Q_RE.get_or_init(|| Regex::new(r"(?i)^(?:utm_|browse=|printable=)").unwrap());

    if let Ok(u) = Url::parse(raw_url.trim()) {
        let host = u.host_str().unwrap_or("").to_ascii_lowercase();
        let host = host.strip_prefix("www.").unwrap_or(&host);
        let cleaned = jsess_re.replace_all(u.path(), "");
        let path = cleaned.trim_end_matches('/');
        if let Some(q) = u.query()
            && !q.is_empty()
            && !noisy_q_re.is_match(q)
        {
            return truncate_chars(&format!("{host}{path}?{q}"), max_len);
        }
        let base = format!("{host}{path}");
        if base.is_empty() {
            host.to_string()
        } else {
            truncate_chars(&base, max_len)
        }
    } else {
        "web".to_string()
    }
}

fn is_cjk_char(ch: char) -> bool {
    matches!(
        ch as u32,
        0x3040..=0x309F
            | 0x30A0..=0x30FF
            | 0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xAC00..=0xD7AF
            | 0xF900..=0xFAFF
    )
}

fn is_cjk_particle(ch: char) -> bool {
    matches!(
        ch,
        'の' | 'に'
            | 'は'
            | 'を'
            | 'た'
            | 'が'
            | 'で'
            | 'て'
            | 'と'
            | 'し'
            | 'れ'
            | 'さ'
            | 'い'
            | 'も'
            | 'な'
            | 'か'
            | 'ら'
            | 'へ'
            | 'や'
            | '的'
            | '了'
            | '在'
            | '是'
            | '和'
            | '与'
            | '及'
            | '或'
            | '은'
            | '는'
            | '이'
            | '가'
            | '을'
            | '를'
            | '의'
            | '에'
    )
}

fn flush_word_token(cur: &mut String, out: &mut HashSet<String>) {
    if cur.is_empty() {
        return;
    }
    let w = std::mem::take(cur);
    let n_chars = w.chars().count();
    if n_chars >= 2 && !INTENT_TOKEN_STOPWORDS.contains(&w.as_str()) {
        out.insert(w);
    }
}

pub(crate) fn extract_substantive_tokens(s: &str) -> HashSet<String> {
    let mut out = HashSet::new();
    let mut cur = String::new();
    let mut prev_cjk: Option<char> = None;
    for ch in s.to_lowercase().chars() {
        if is_cjk_char(ch) {
            flush_word_token(&mut cur, &mut out);
            if is_cjk_particle(ch) {
                prev_cjk = None;
                continue;
            }
            out.insert(ch.to_string());
            if let Some(p) = prev_cjk {
                let mut bg = String::with_capacity(p.len_utf8() + ch.len_utf8());
                bg.push(p);
                bg.push(ch);
                out.insert(bg);
            }
            prev_cjk = Some(ch);
        } else if ch.is_alphanumeric()
            || ((ch == '#' || ch == '+') && matches!(cur.as_str(), "c" | "c+" | "f"))
        {
            prev_cjk = None;
            cur.push(ch);
        } else {
            prev_cjk = None;
            flush_word_token(&mut cur, &mut out);
        }
    }
    flush_word_token(&mut cur, &mut out);
    out
}

pub(crate) fn has_no_data_disclaimer(
    text: &str,
    data: Option<&crate::schemas::KnowledgeList>,
) -> bool {
    if data.is_some_and(|list| list.total_rows > 0 || !list.rows.is_empty()) {
        return false;
    }
    static NODATA_RE: OnceLock<Regex> = OnceLock::new();
    let re = NODATA_RE.get_or_init(|| {
        Regex::new(r"(?i)^no\s+(?:[0-9]{4}\s+)?data(?:\s+available)?\.?$").unwrap()
    });
    re.is_match(text.trim())
}

#[test]
fn missing_data_notices_must_be_standalone() {
    assert!(has_no_data_disclaimer(" No 2024 data. ", None));
    assert!(has_no_data_disclaimer("No data", None));
    for text in [
        "The archive has no data for May but reports 40 cases in June.",
        "No 2024 data. Earlier records are still available.",
        "This plan has no data cap.",
        "The survey has no data for this district.",
    ] {
        assert!(!has_no_data_disclaimer(text, None), "{text}");
    }
}

#[test]
fn structured_matches_override_a_missing_description() {
    let mut data = crate::schemas::KnowledgeList {
        rows: vec![],
        total_rows: 0,
        truncated: false,
    };
    assert!(has_no_data_disclaimer("No data available.", Some(&data)));
    data.total_rows = 1;
    assert!(!has_no_data_disclaimer("No data available.", Some(&data)));
    data.total_rows = 0;
    data.rows
        .push(serde_json::from_value(json!({"name": "Example"})).unwrap());
    assert!(!has_no_data_disclaimer("No data available.", Some(&data)));
}

fn run_s1_cpu_batch(engine: &S1Engine, items: &[Value]) -> Option<Vec<Value>> {
    if items.is_empty() {
        return None;
    }
    let mut all = Vec::with_capacity(items.len());
    for chunk in items.chunks(64) {
        let mut part = engine.decide_batch_items(chunk).ok()?;
        all.append(&mut part);
    }
    Some(all)
}

const TRACKING_QUERY_KEYS: &[&str] = &[
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "fbclid",
    "gclid",
    "mc_cid",
    "mc_eid",
    "ref",
    "source",
    "lang",
    "hl",
];

const EXTRA_HINT_STOPWORDS: &[&str] = &[
    "read", "extract", "page", "pages", "document", "url", "website", "locate", "check",
];

/// Checks whether a URL points to a bare domain root without substantive identifier query parameters.
pub fn is_bare_root_url(raw_url: &str) -> bool {
    let Ok(u) = Url::parse(raw_url.trim()) else {
        return false;
    };
    let path = u.path().trim_end_matches('/').to_ascii_lowercase();
    let is_root = matches!(path.as_str(), "" | "/index.html" | "/index.htm" | "/home");
    if !is_root {
        return false;
    }
    for (k, v) in u.query_pairs() {
        let key_low = k.to_ascii_lowercase();
        if !v.trim().is_empty() && !TRACKING_QUERY_KEYS.contains(&key_low.as_str()) {
            return false;
        }
    }
    true
}

fn intent_targets_homepage(document_intent: &str) -> bool {
    static HOME_RE: OnceLock<Regex> = OnceLock::new();
    let re = HOME_RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(?:homepage|home page|landing page|front page|main page|hero banner|tagline)\b",
        )
        .unwrap()
    });
    re.is_match(document_intent)
}

fn is_nav_heavy_shell(markdown: &str) -> bool {
    static LINK_RE: OnceLock<Regex> = OnceLock::new();
    let re = LINK_RE.get_or_init(|| Regex::new(r"\[([^\]]*)\]\([^)]+\)").unwrap());
    let link_count = re.find_iter(markdown).count();
    let stripped = collapse_ws(&re.replace_all(markdown, "$1"));
    let prose_len = stripped.chars().count();
    (link_count >= 5 && (prose_len as f64) / (link_count.max(1) as f64) < 55.0) || prose_len < 180
}

/// Detects soft-404 or access-denied placeholder bodies returned with HTTP 200.
pub fn is_soft_404_content(title: &str, markdown: &str) -> bool {
    if markdown.chars().count() > 2400 {
        return false;
    }
    static S404_RE: OnceLock<Regex> = OnceLock::new();
    let re = S404_RE.get_or_init(|| {
        Regex::new(r"(?i)\b(?:404\s*(?:not\s*found|error|page)|page\s*not\s*found|cannot\s*find\s*the\s*page|page\s*you\s*requested\s*(?:could\s*not|cannot)\s*be\s*found|403\s*forbidden|access\s*denied|enable\s*javascript\s*and\s*cookies\s*to\s*continue)\b")
            .unwrap()
    });
    let probe = format!("{title}\n{}", truncate_chars(markdown, 900));
    re.is_match(&probe)
}

/// Builds a caller-visible `search_site_scoped` recovery hint when an extract fails due to a
/// bare-root nav shell, soft-404, or upstream fetch error on a valid public domain.
#[allow(clippy::too_many_arguments)]
pub fn build_extract_recovery_hint_with_floor(
    url: &str,
    document_intent: &str,
    extracted: bool,
    meets_intent: bool,
    intent_match_score: f64,
    title: &str,
    markdown: &str,
    bare_root_min_score: f64,
    ssrf_blocked: bool,
) -> Option<ExtractRecoveryHint> {
    if meets_intent || ssrf_blocked {
        return None;
    }
    let domain = domain_of_url(url);
    if domain.is_empty() || domain == "web" {
        return None;
    }

    let bare_root = is_bare_root_url(url) && !intent_targets_homepage(document_intent);
    let soft_404 = extracted && is_soft_404_content(title, markdown) && intent_match_score < 0.50;
    let should_suggest =
        !extracted || soft_404 || (bare_root && intent_match_score < bare_root_min_score);
    if !should_suggest {
        return None;
    }

    let mut terms: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut cur = String::new();
    let mut cjk_run = String::new();
    let push_term = |w: String, terms: &mut Vec<String>, seen: &mut HashSet<String>| {
        if terms.len() < 10
            && !w.is_empty()
            && w != domain
            && !INTENT_TOKEN_STOPWORDS.contains(&w.as_str())
            && !EXTRA_HINT_STOPWORDS.contains(&w.as_str())
            && seen.insert(w.clone())
        {
            terms.push(w);
        }
    };
    for ch in document_intent.to_lowercase().chars() {
        if is_cjk_char(ch) {
            if cur.chars().count() >= 2 {
                push_term(std::mem::take(&mut cur), &mut terms, &mut seen);
            } else {
                cur.clear();
            }
            if is_cjk_particle(ch) {
                if !cjk_run.is_empty() {
                    push_term(std::mem::take(&mut cjk_run), &mut terms, &mut seen);
                }
            } else {
                cjk_run.push(ch);
                if cjk_run.chars().count() >= 8 {
                    push_term(std::mem::take(&mut cjk_run), &mut terms, &mut seen);
                }
            }
        } else if ch.is_alphanumeric()
            || ((ch == '#' || ch == '+') && matches!(cur.as_str(), "c" | "c+" | "f"))
        {
            if !cjk_run.is_empty() {
                push_term(std::mem::take(&mut cjk_run), &mut terms, &mut seen);
            }
            cur.push(ch);
        } else {
            if !cjk_run.is_empty() {
                push_term(std::mem::take(&mut cjk_run), &mut terms, &mut seen);
            }
            if cur.chars().count() >= 2 {
                push_term(std::mem::take(&mut cur), &mut terms, &mut seen);
            } else {
                cur.clear();
            }
        }
        if terms.len() >= 10 {
            break;
        }
    }
    if !cjk_run.is_empty() {
        push_term(cjk_run, &mut terms, &mut seen);
    }
    if cur.chars().count() >= 2 {
        push_term(cur, &mut terms, &mut seen);
    }

    let suffix = terms.join(" ");
    let suggested_query = if suffix.is_empty() {
        format!("site:{domain}")
    } else {
        format!("site:{domain} {suffix}")
    };
    Some(ExtractRecoveryHint {
        action: ExtractHintAction::SearchSiteScoped,
        domain,
        suggested_query,
    })
}

// Calibration and live reads must compare the same rounded, penalized scores.
#[derive(Clone, Copy)]
pub(crate) enum ExtractionRule {
    Page,
    BareRoot,
    Navigation,
    Soft404,
}

impl ExtractionRule {
    pub(crate) fn for_doc(d: &DocToScore) -> Self {
        if is_soft_404_content(&d.title, &d.markdown) {
            Self::Soft404
        } else if !is_bare_root_url(&d.url) || intent_targets_homepage(&d.document_intent) {
            Self::Page
        } else if is_nav_heavy_shell(&d.markdown) {
            Self::Navigation
        } else {
            Self::BareRoot
        }
    }

    fn threshold(self, bare_floor: f64, floor: f64) -> f64 {
        match self {
            Self::Soft404 => floor.max(0.50),
            Self::BareRoot | Self::Navigation => bare_floor,
            Self::Page => floor,
        }
    }

    pub(crate) fn score(self, raw: f64, bare_floor: f64, floor: f64) -> DocScore {
        let threshold = self.threshold(bare_floor, floor);
        let penalty = match self {
            Self::Page => 1.0,
            Self::BareRoot => 0.74,
            Self::Navigation => 0.65,
            Self::Soft404 => 0.35,
        };
        let intent_match_score = round3(raw * penalty);
        DocScore {
            intent_match_score,
            meets_intent: intent_match_score >= threshold,
        }
    }
}

fn lexical_score_with_floor(d: &DocToScore, bare_root_floor: f64) -> DocScore {
    let rule = ExtractionRule::for_doc(d);
    let nav_penalty = match rule {
        ExtractionRule::Page => 1.0,
        ExtractionRule::BareRoot => 0.65,
        ExtractionRule::Navigation => 0.50,
        ExtractionRule::Soft404 => 0.35,
    };
    let threshold = rule.threshold(bare_root_floor, 0.42);
    let toks = extract_substantive_tokens(&d.document_intent);
    if toks.is_empty() {
        let sc = if d.markdown.trim().is_empty() {
            0.0
        } else {
            round3(0.55 * nav_penalty)
        };
        return DocScore {
            intent_match_score: sc,
            meets_intent: sc >= threshold,
        };
    }
    let hay = format!("{} {}", d.title, d.markdown).to_ascii_lowercase();
    let hits = toks.iter().filter(|t| hay.contains(t.as_str())).count();
    let raw_sc = (0.2 + 0.75 * (hits as f64 / toks.len() as f64)).min(0.95);
    let sc = round3(raw_sc * nav_penalty);
    DocScore {
        intent_match_score: sc,
        meets_intent: sc >= threshold,
    }
}

fn required_extraction_features(
    answers: &Value,
    need_z: bool,
) -> Result<(f64, Option<Vec<f32>>), &'static str> {
    let score = answers["score_extract_relevance"]["score"]
        .as_f64()
        .filter(|v| v.is_finite())
        .ok_or("missing neural extraction score")?;
    let z = if need_z {
        let state: Vec<f32> = serde_json::from_value(answers["state_z"]["z"].clone())
            .map_err(|_| "missing neural adapter features")?;
        if state.len() != 768 || !state.iter().all(|v| v.is_finite()) {
            return Err("invalid neural adapter features");
        }
        Some(state)
    } else {
        None
    };
    Ok(((score / 4.).clamp(0., 1.), z))
}
#[test]
fn missing_scores_or_required_states_fail_closed() {
    assert!(required_extraction_features(&json!({}), false).is_err());
    let mut answers = json!({"score_extract_relevance":{"score":3.0}});
    assert!(required_extraction_features(&answers, true).is_err());
    assert_eq!(
        required_extraction_features(&answers, false).unwrap().0,
        0.75
    );
    answers["state_z"] = json!({"z":[0.5]});
    assert!(required_extraction_features(&answers, true).is_err());
}
pub fn score_extracted_docs_with_s1(
    engine: Option<&S1Engine>,
    docs: &[DocToScore],
) -> Result<ExtractScoreOutcome, &'static str> {
    score_extracted_docs_with_s1_adapted(engine, docs, None)
}

pub(crate) fn extraction_text(d: &DocToScore) -> String {
    let snip = select_bm25_judge_snippets(&d.markdown, Some(&d.document_intent), 220, 680);
    let u_short = short_url_with_path(&d.url, 80);
    let raw_title = if d.title.trim().is_empty() {
        &u_short
    } else {
        &d.title
    };
    let t_clean = truncate_chars(&collapse_ws(raw_title), 140);
    let intent_clean = truncate_chars(&collapse_ws(&d.document_intent), 380);
    format!(
        "Intent: {intent_clean}\nSource: {u_short} | {t_clean}\nLead: {}\nMatched Window: {}",
        truncate_chars(&snip.lead, 220),
        truncate_chars(&snip.matched_window, 680)
    )
}

pub fn score_extracted_docs_with_s1_adapted(
    engine: Option<&S1Engine>,
    docs: &[DocToScore],
    adapter: Option<&VerifiedReflexAdapter>,
) -> Result<ExtractScoreOutcome, &'static str> {
    let bare_root_floor = adapter
        .and_then(|a| a.policy.bare_root_min_score)
        .unwrap_or(0.65);
    let need_z = adapter.is_some_and(|ad| {
        ad.extract_relevance.is_some()
            && (ad
                .extract_relevance
                .as_ref()
                .and_then(|s| s.w.as_ref())
                .is_some()
                || !ad.centroids.is_empty())
    });

    let mut active_indices: Vec<usize> = Vec::new();
    let mut batch_items: Vec<Value> = Vec::new();

    for (idx, d) in docs.iter().enumerate() {
        if !d.extracted || d.markdown.trim().is_empty() {
            continue;
        }
        active_indices.push(idx);
        let mut qs = Map::new();
        qs.insert(
            "score_extract_relevance".to_string(),
            json!({
                "type": "score",
                "instructions": "Rate how directly and completely this extracted webpage or PDF passage satisfies the document intent from 1 to 5.",
                "criteria": ["Irrelevant", "Weak", "Context", "Strong", "Direct"],
            }),
        );
        if need_z {
            qs.insert("state_z".to_string(), json!({ "type": "state_z" }));
        }
        batch_items.push(json!({
            "model": crate::weights::REFLEX_MODEL_ID,
            "state": {
                "__s1_doc_kind": "extracted_doc",
                "text": extraction_text(d),
            },
            "questions": qs,
        }));
    }

    let fallback = || ExtractScoreOutcome {
        scores: docs
            .iter()
            .map(|d| {
                if d.extracted && !d.markdown.trim().is_empty() {
                    lexical_score_with_floor(d, bare_root_floor)
                } else {
                    DocScore {
                        intent_match_score: 0.0,
                        meets_intent: false,
                    }
                }
            })
            .collect(),
        used_s1: false,
        backend: "none",
        s1_latency_ms: 0,
    };

    let Some(engine) = engine else {
        return Ok(fallback());
    };
    if batch_items.is_empty() {
        return Ok(fallback());
    }
    let t0 = Instant::now();
    let res_items =
        run_s1_cpu_batch(engine, &batch_items).ok_or("neural extraction batch failed")?;
    if res_items.len() != active_indices.len() {
        return Err("incomplete neural extraction batch");
    }
    let mut out: Vec<DocScore> = vec![
        DocScore {
            intent_match_score: 0.0,
            meets_intent: false,
        };
        docs.len()
    ];
    for (b_idx, &doc_idx) in active_indices.iter().enumerate() {
        let (raw_norm_base, z_vec) =
            required_extraction_features(&res_items[b_idx]["answers"], need_z)?;
        let raw_norm = apply_adapter_prob_shift(
            raw_norm_base,
            z_vec.as_deref(),
            adapter.and_then(|a| a.extract_relevance.as_ref()),
            adapter,
        );
        let default_doc_floor = adapter
            .and_then(|a| a.policy.doc_meets_intent_floor)
            .or_else(|| engine.extract_meets_intent_floor())
            .unwrap_or(0.42);
        out[doc_idx] = ExtractionRule::for_doc(&docs[doc_idx]).score(
            raw_norm,
            bare_root_floor,
            default_doc_floor,
        );
    }

    Ok(ExtractScoreOutcome {
        scores: out,
        used_s1: true,
        backend: "rust-cpu",
        s1_latency_ms: t0.elapsed().as_millis() as u64,
    })
}

pub(crate) fn extraction_features(engine: &S1Engine, text: &str) -> Option<(Vec<f32>, f64)> {
    let item = json!({"state":{"__s1_doc_kind":"extracted_doc","text":truncate_chars(text,4000)},"questions":{"state_z":{"type":"state_z"},"score_extract_relevance":{
        "type": "score",
        "instructions": "Rate how directly and completely this extracted webpage or PDF passage satisfies the document intent from 1 to 5.",
        "criteria": ["Irrelevant", "Weak", "Context", "Strong", "Direct"],
    }}});
    let batch = run_s1_cpu_batch(engine, &[item])?;
    let answers = batch.first()?.get("answers")?;
    let z = serde_json::from_value(answers["state_z"]["z"].clone()).ok()?;
    let score = answers["score_extract_relevance"]["score"].as_f64()?;
    Some((z, (score / 4.).clamp(0., 1.)))
}

pub fn derive_choice_from_relevance(
    item0: &Value,
    score_by_id: &std::collections::HashMap<String, f64>,
) -> Value {
    let mut answers = serde_json::Map::new();
    let empty = serde_json::Map::new();
    for (q_key, q) in item0["questions"].as_object().unwrap_or(&empty) {
        let ids: Vec<String> = q["criteria"]
            .as_object()
            .map(|c| {
                c.keys()
                    .filter(|k| k.as_str() != "none_of_the_above")
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();
        let scores: Vec<f64> = ids
            .iter()
            .map(|id| score_by_id.get(id).copied().unwrap_or(2.0))
            .collect();
        let max_s = scores.iter().cloned().fold(0.0f64, f64::max);
        let p_abs = (1.0 - max_s / 4.0).clamp(0.0, 1.0);
        let w: Vec<f64> = scores.iter().map(|s| (s - max_s).exp()).collect();
        let sum_w: f64 = w.iter().sum::<f64>().max(1e-12);
        let mut probs = serde_json::Map::new();
        let mut best = ("none_of_the_above".to_string(), p_abs);
        for (id, wi) in ids.iter().zip(&w) {
            let p = (1.0 - p_abs) * wi / sum_w;
            if p > best.1 {
                best = (id.clone(), p);
            }
            probs.insert(id.clone(), serde_json::json!(p));
        }
        probs.insert("none_of_the_above".to_string(), serde_json::json!(p_abs));
        answers.insert(
                q_key.clone(),
                serde_json::json!({"type": "choice", "choice": best.0, "probabilities": probs, "confidence": best.1}),
            );
    }
    serde_json::json!({"model": crate::weights::REFLEX_MODEL_ID, "answers": answers, "usage": {"input_tokens": 0, "output_tokens": 0}})
}
