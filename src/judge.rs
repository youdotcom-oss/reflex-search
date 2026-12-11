//! Gate 1 preflight, Gate 2 unified ranking & turn-adaptive routing, and extract intent scoring.

use crate::adapter::{EncodedCalibrationCase, VerifiedReflexAdapter, apply_adapter_prob_shift};
use crate::bm25::select_bm25_judge_snippets;
use crate::s1_engine::S1Engine;
use crate::schemas::{
    CalibrateCaseInput, CalibrateDocKind, CalibrateTarget, ExtractHintAction, ExtractRecoveryHint,
    FanoutSubQueryInput, NextStepHint, PerceivedDifficulty, UnifiedEvidenceItem,
};
use crate::search::domain_of_url;
use regex::Regex;
use serde_json::{Map, Value, json};
use std::collections::{HashMap, HashSet};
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

#[derive(Debug, Clone)]
pub struct CandidateWebHit {
    pub query: String,
    pub url: String,
    pub title: String,
    pub snippet: String,
    pub page_age: Option<String>,
    pub native_rank: usize,
    pub rrf_score: f64,
    pub branch_count: usize,
    pub matched_branches: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct CandidateKnowledgeHit {
    pub query: String,
    pub knowledge_type: Option<String>,
    pub title: String,
    pub description: String,
    pub attribution: Vec<String>,
    pub as_of: Option<String>,
    pub rrf_score: f64,
    pub branch_count: usize,
}

#[derive(Debug, Clone)]
pub struct BoundedGate2Candidates {
    pub bounded_web: Vec<CandidateWebHit>,
    pub bounded_know: Vec<CandidateKnowledgeHit>,
    pub choice_pool_limit: usize,
}

#[derive(Debug, Clone)]
pub struct Gate1Outcome {
    pub accepted_sub_queries: Vec<FanoutSubQueryInput>,
    pub pruned_count: usize,
    pub backend: &'static str,
    pub s1_latency_ms: u64,
}

#[derive(Debug, Clone)]
pub struct Gate2Outcome {
    pub evidence: Vec<UnifiedEvidenceItem>,
    pub filtered_count: usize,
    pub evidence_coverage_score: f64,
    /// `P(set-shaped intent)` from the fitted `set_shape` head over the summary state, when installed.
    pub set_shape_prob: Option<f64>,
    /// `P(highlights_sufficient | summary_z)` from the calibrated Round-1 linear probe, when evaluated.
    pub highlights_sufficient_prob: Option<f64>,
    pub next_step: NextStepHint,
    pub next_step_reason: String,
    pub recommended_extract_urls: Vec<String>,
    pub backend: &'static str,
    pub s1_latency_ms: u64,
}

#[derive(Debug, Clone)]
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

fn extract_substantive_tokens(s: &str) -> HashSet<String> {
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

fn shares_any_intent_token(intent: &str, sub_query: &str) -> bool {
    let i_set = extract_substantive_tokens(intent);
    extract_substantive_tokens(sub_query)
        .iter()
        .any(|qt| i_set.contains(qt))
}

fn has_explicit_search_operator(query: &str) -> bool {
    static OP_RE: OnceLock<Regex> = OnceLock::new();
    let re = OP_RE
        .get_or_init(|| Regex::new(r#"(?i)\bsite:[a-z0-9.-]+\.[a-z]{2,}\b|"[^"\n]{4,}""#).unwrap());
    re.is_match(query)
}

fn has_no_data_disclaimer(text: &str) -> bool {
    static NODATA_RE: OnceLock<Regex> = OnceLock::new();
    let re = NODATA_RE.get_or_init(|| Regex::new(r"(?i)\bno (?:19|20)\d\d data\b").unwrap());
    let low = text.to_ascii_lowercase();
    low.contains("has no data") || re.is_match(&low)
}

fn has_unverified_quoted_phrase(queries: &[String], evidence: &[UnifiedEvidenceItem]) -> bool {
    static Q_RE: OnceLock<Regex> = OnceLock::new();
    let re = Q_RE.get_or_init(|| Regex::new(r#""([^"\n]{4,})""#).unwrap());
    let mut quotes: HashSet<String> = HashSet::new();
    for q in queries {
        for cap in re.captures_iter(q) {
            if let Some(m) = cap.get(1) {
                let phrase = collapse_ws(m.as_str()).to_ascii_lowercase();
                if phrase.chars().count() >= 4 {
                    quotes.insert(phrase);
                }
            }
        }
    }
    if quotes.is_empty() {
        return false;
    }
    let corpus = evidence
        .iter()
        .map(|e| match e {
            UnifiedEvidenceItem::WebHighlight {
                title, highlights, ..
            } => format!("{title} {highlights}").to_ascii_lowercase(),
            UnifiedEvidenceItem::Knowledge {
                title, description, ..
            } => format!("{title} {description}").to_ascii_lowercase(),
        })
        .collect::<Vec<_>>()
        .join("\n");
    quotes.iter().any(|p| !corpus.contains(p))
}

/// Language-agnostic structural check for multi-clause / multi-part research intents
/// (no domain- or benchmark-specific keyword lists; semantic list/read decisions come from `S1Engine`).
pub fn intent_is_multifacet_research(intent: &str) -> bool {
    let char_len = intent.chars().count();
    if char_len >= 155 || intent.contains(';') || intent.contains('；') {
        return true;
    }
    if intent.chars().filter(|&c| c == '?' || c == '？').count() >= 2 {
        return true;
    }
    if intent.contains("\n- ")
        || intent.contains("\n* ")
        || intent.contains("\n1.")
        || intent.contains(" (1) ")
        || intent.contains(" 1) ")
    {
        return true;
    }
    let comma_count = intent
        .chars()
        .filter(|&c| matches!(c, ',' | '،' | '、'))
        .count();
    (comma_count >= 3 && char_len >= 75) || (comma_count >= 2 && char_len >= 110)
}

fn intent_needs_full_page_read(intent: &str, difficulty: PerceivedDifficulty) -> bool {
    if difficulty == PerceivedDifficulty::Hard {
        return true;
    }
    let low = intent.to_ascii_lowercase();
    low.contains("https://") || low.contains("http://")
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

/// Selects the bounded Gate 2 candidate pool (`<= 14` web on hard / `<= 10` otherwise, `<= 4` knowledge, `12`-way `ChoiceHead`),
/// guaranteeing every accepted branch's top-1 non-mirror hit is preserved.
pub fn select_bounded_gate2_candidates(
    web_hits: &[CandidateWebHit],
    knowledge_hits: &[CandidateKnowledgeHit],
    accepted_branches: usize,
    is_hard_shape: bool,
    is_mirror: impl Fn(&CandidateWebHit) -> bool,
) -> BoundedGate2Candidates {
    let web_cap = if is_hard_shape { 14 } else { 10 };
    let know_cap = 4usize;
    let mut selected_web: Vec<CandidateWebHit> = Vec::new();
    let mut seen_urls: HashSet<String> = HashSet::new();

    if accepted_branches >= 2 {
        for b_idx in 0..accepted_branches {
            if selected_web.len() >= web_cap {
                break;
            }
            if let Some(leader) = web_hits.iter().find(|h| {
                !seen_urls.contains(&h.url) && !is_mirror(h) && h.matched_branches.contains(&b_idx)
            }) {
                seen_urls.insert(leader.url.clone());
                selected_web.push(leader.clone());
            }
        }
    }

    for h in web_hits {
        if selected_web.len() >= web_cap {
            break;
        }
        if seen_urls.insert(h.url.clone()) {
            selected_web.push(h.clone());
        }
    }

    let bounded_know: Vec<CandidateKnowledgeHit> =
        knowledge_hits.iter().take(know_cap).cloned().collect();
    let choice_pool_limit = (selected_web.len() + bounded_know.len()).min(12);
    BoundedGate2Candidates {
        bounded_web: selected_web,
        bounded_know,
        choice_pool_limit,
    }
}

/// Gate 1 preflight: fast-paths on-intent sub-queries within ceiling (`0 ms`), or filters/ranks via `NoulHead` + `ChoiceHead`.
/// Normalizes a leading `site:.` operator to `site:` and trims, matching Gate-1 preflight cleaning.
fn site_dot_clean(q: &str) -> String {
    static SITE_DOT_RE: OnceLock<Regex> = OnceLock::new();
    let re = SITE_DOT_RE.get_or_init(|| Regex::new(r"(?i)\bsite:\.([a-z0-9.-]+)").unwrap());
    re.replace_all(q, "site:$1").trim().to_string()
}

/// True when Gate-1 preflight fast-paths with **no S1 encoder work**: every normalized sub-query
/// shares an intent token and the count is within `max_searches`. This is the exact condition used
/// by [`preflight_sub_queries_with_s1`]; the runtime uses it to decide whether the plan stage needs
/// an S1 admission permit at all (well-formed within-budget searches need none).
pub fn gate1_fast_path(
    intent: &str,
    sub_queries: &[FanoutSubQueryInput],
    max_searches: usize,
) -> bool {
    if sub_queries.is_empty() {
        return true;
    }
    sub_queries.len() <= max_searches
        && sub_queries
            .iter()
            .all(|s| shares_any_intent_token(intent, &site_dot_clean(&s.query)))
}

pub fn preflight_sub_queries_with_s1(
    engine: Option<&S1Engine>,
    intent: &str,
    sub_queries: &[FanoutSubQueryInput],
    max_searches: usize,
) -> Option<Gate1Outcome> {
    let engine = engine?;
    if sub_queries.is_empty() {
        return None;
    }
    let t0 = Instant::now();

    let prepared: Vec<(FanoutSubQueryInput, String)> = sub_queries
        .iter()
        .map(|sub| {
            let clean = site_dot_clean(&sub.query);
            let mut cloned = sub.clone();
            cloned.query = clean.clone();
            (cloned, clean)
        })
        .collect();

    if gate1_fast_path(intent, sub_queries, max_searches) {
        return Some(Gate1Outcome {
            accepted_sub_queries: prepared.into_iter().map(|(s, _)| s).collect(),
            pruned_count: 0,
            backend: "rust-cpu",
            s1_latency_ms: 0,
        });
    }

    let intent_clean = truncate_chars(&collapse_ws(intent), 420);
    let mut batch_items: Vec<Value> = prepared
        .iter()
        .map(|(_, clean_q)| {
            json!({
                "model": "reflex-search-0.4.6",
                "state": {
                    "__s1_doc_kind": "query_intent",
                    "text": format!("Intent: {intent_clean}\nSub-query: {}", truncate_chars(clean_q, 400)),
                },
                "questions": {
                    "noul_query_matches_intent": {
                        "type": "boolean",
                        "instructions": "This candidate search sub-query is well-formed, specific to the research intent, and likely to surface useful evidence."
                    }
                }
            })
        })
        .collect();

    if prepared.len() >= 2 {
        let mut q_criteria = Map::new();
        for (idx, (_, clean_q)) in prepared.iter().enumerate() {
            q_criteria.insert(format!("q_{idx}"), json!(clean_q));
        }
        q_criteria.insert(
            "none_of_the_above".to_string(),
            json!("None of the candidate queries match the research intent."),
        );
        batch_items.push(json!({
            "model": "reflex-search-0.4.6",
            "state": {
                "__s1_doc_kind": "choice_state",
                "text": format!("Research intent: {intent_clean}"),
            },
            "questions": {
                "choice_best_query_for_intent": {
                    "type": "choice",
                    "instructions": "Which candidate search query is most specific, well-formed, and likely to surface authoritative evidence for the research intent?",
                    "criteria": q_criteria,
                }
            }
        }));
    }

    let res_items = run_s1_cpu_batch(engine, &batch_items)?;
    let choice_probs: Map<String, Value> = if prepared.len() >= 2 {
        res_items
            .get(prepared.len())
            .and_then(|v| v.get("answers"))
            .and_then(|a| a.get("choice_best_query_for_intent"))
            .and_then(|c| c.get("probabilities"))
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default()
    } else {
        Map::new()
    };

    let p_abstain = choice_probs
        .get("none_of_the_above")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let off_topic_floor = 0.2 * ((1.0 - p_abstain) / (prepared.len().max(1) as f64)).max(0.02);

    struct ScoredSub {
        idx: usize,
        effective: FanoutSubQueryInput,
        p_matches: f64,
        rank_score: f64,
    }
    let within_ceiling = prepared.len() <= max_searches;
    let mut scored: Vec<ScoredSub> = prepared
        .into_iter()
        .enumerate()
        .map(|(idx, (eff, clean_q))| {
            let n_ans = res_items
                .get(idx)
                .and_then(|v| v.get("answers"))
                .and_then(|a| a.get("noul_query_matches_intent"));
            let mut p_matches = n_ans
                .and_then(|a| a.get("probability").or_else(|| a.get("noul")))
                .and_then(Value::as_f64)
                .unwrap_or(0.5);
            let c_prob = choice_probs
                .get(&format!("q_{idx}"))
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            let penalize_off_topic = if within_ceiling {
                p_matches < 0.18 && c_prob < 0.03
            } else {
                p_matches < 0.35 && c_prob < off_topic_floor
            };
            if penalize_off_topic
                && !shares_any_intent_token(intent, &clean_q)
                && !has_explicit_search_operator(&clean_q)
            {
                p_matches = ((0.42 * p_matches) * 10000.0).round() / 10000.0;
            }
            let rank_score = if !within_ceiling {
                0.55 * p_matches + 0.45 * c_prob
            } else {
                p_matches * (1.0 - idx as f64 * 0.015)
            };
            ScoredSub {
                idx,
                effective: eff,
                p_matches,
                rank_score,
            }
        })
        .collect();

    let mut ranked_indices: Vec<usize> = (0..scored.len()).collect();
    ranked_indices.sort_by(|&a, &b| {
        scored[b]
            .rank_score
            .partial_cmp(&scored[a].rank_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut accepted_idx: HashSet<usize> = HashSet::new();
    for &i in &ranked_indices {
        if accepted_idx.len() >= max_searches {
            break;
        }
        let item = &scored[i];
        if !accepted_idx.is_empty() {
            let has_signal = shares_any_intent_token(intent, &item.effective.query)
                || has_explicit_search_operator(&item.effective.query);
            let floor = if within_ceiling && has_signal {
                0.06
            } else if within_ceiling {
                0.12
            } else {
                0.15
            };
            if item.p_matches < floor {
                continue;
            }
        }
        accepted_idx.insert(item.idx);
    }

    scored.sort_by_key(|s| s.idx);
    let accepted_sub_queries: Vec<FanoutSubQueryInput> = scored
        .into_iter()
        .filter(|s| accepted_idx.contains(&s.idx))
        .map(|s| s.effective)
        .collect();
    let pruned_count = sub_queries
        .len()
        .min(max_searches)
        .saturating_sub(accepted_sub_queries.len());

    Some(Gate1Outcome {
        accepted_sub_queries,
        pruned_count,
        backend: "rust-cpu",
        s1_latency_ms: t0.elapsed().as_millis() as u64,
    })
}

/// Formats the `fanout_summary` state text with cumulative stateless progress carriers.
#[allow(clippy::too_many_arguments)]
pub fn format_fanout_summary_state(
    intent: &str,
    perceived_difficulty: PerceivedDifficulty,
    branch_query_count: usize,
    sub_joined: &str,
    total_returns: usize,
    fused_lines: &[String],
    eff_round: u8,
    prior_query_count: usize,
    prior_extract_count: usize,
) -> String {
    let intent_380 = truncate_chars(&collapse_ws(intent), 380);
    let sub_hdr = if sub_joined.is_empty() {
        "(none)"
    } else {
        sub_joined
    };
    let body = if fused_lines.is_empty() {
        "(none)".to_string()
    } else {
        fused_lines.join("\n")
    };
    format!(
        "Intent: {intent_380}\nDifficulty: {}\nProgress: round={eff_round} | prior_queries={prior_query_count} | prior_extracts={prior_extract_count}\nSub-queries ({branch_query_count}): {sub_hdr}\nTop fused returns ({total_returns} total):\n{body}",
        perceived_difficulty.as_str()
    )
}

/// Gate 2 unified ranker & turn-adaptive router (`v0.4.6`).
#[allow(clippy::too_many_arguments)]
pub fn rank_and_route_with_s1(
    engine: Option<&S1Engine>,
    intent: &str,
    perceived_difficulty: PerceivedDifficulty,
    web_hits: &[CandidateWebHit],
    knowledge_hits: &[CandidateKnowledgeHit],
    accepted_branches: usize,
    was_retried: bool,
    round: u8,
) -> Option<Gate2Outcome> {
    rank_and_route_with_s1_with_progress(
        engine,
        intent,
        perceived_difficulty,
        web_hits,
        knowledge_hits,
        accepted_branches,
        was_retried,
        round,
        0,
        0,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rank_and_route_with_s1_adapted(
    engine: Option<&S1Engine>,
    intent: &str,
    perceived_difficulty: PerceivedDifficulty,
    web_hits: &[CandidateWebHit],
    knowledge_hits: &[CandidateKnowledgeHit],
    accepted_branches: usize,
    was_retried: bool,
    round: u8,
    adapter: Option<&VerifiedReflexAdapter>,
) -> Option<Gate2Outcome> {
    rank_and_route_with_s1_with_progress(
        engine,
        intent,
        perceived_difficulty,
        web_hits,
        knowledge_hits,
        accepted_branches,
        was_retried,
        round,
        0,
        0,
        adapter,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rank_and_route_with_s1_with_progress(
    engine: Option<&S1Engine>,
    intent: &str,
    perceived_difficulty: PerceivedDifficulty,
    web_hits: &[CandidateWebHit],
    knowledge_hits: &[CandidateKnowledgeHit],
    accepted_branches: usize,
    was_retried: bool,
    round: u8,
    prior_query_count: usize,
    prior_extract_count: usize,
    adapter: Option<&VerifiedReflexAdapter>,
) -> Option<Gate2Outcome> {
    let engine = engine?;
    let has_native_set_shape = engine.has_query("noul_intent_is_set_shaped");
    let eff_round_init = round.max(1);
    let t0 = Instant::now();
    let is_hard_shape = perceived_difficulty == PerceivedDifficulty::Hard || accepted_branches >= 5;
    let max_items = if is_hard_shape {
        18
    } else if perceived_difficulty == PerceivedDifficulty::Medium {
        12
    } else {
        10
    };
    let web_min_score = if is_hard_shape {
        0.0
    } else if perceived_difficulty == PerceivedDifficulty::Medium {
        0.12
    } else {
        0.18
    };
    let knowledge_min_score = 0.28f64;

    let BoundedGate2Candidates {
        bounded_web,
        bounded_know,
        choice_pool_limit,
    } = select_bounded_gate2_candidates(
        web_hits,
        knowledge_hits,
        accepted_branches,
        is_hard_shape,
        |_| false,
    );
    if bounded_web.is_empty() && bounded_know.is_empty() {
        return None;
    }

    enum TaggedKind {
        Web(CandidateWebHit),
        Know(CandidateKnowledgeHit),
    }
    struct TaggedCand {
        id: String,
        kind: TaggedKind,
        choice_text: String,
        state_text: String,
    }

    let intent_380 = truncate_chars(&collapse_ws(intent), 380);
    let mut candidates: Vec<TaggedCand> =
        Vec::with_capacity(bounded_web.len() + bounded_know.len());
    for (idx, h) in bounded_web.iter().enumerate() {
        let u_short = short_url_with_path(&h.url, 75);
        let t_clean = truncate_chars(&collapse_ws(&h.title), 95);
        let s_clean = truncate_chars(&collapse_ws(&h.snippet), 360);
        let q_clean = truncate_chars(&h.query, 240);
        candidates.push(TaggedCand {
            id: format!("w_{idx}"),
            kind: TaggedKind::Web(h.clone()),
            choice_text: format!("[#{}] {u_short} | {t_clean} — {s_clean}", h.native_rank)
                .trim()
                .to_string(),
            state_text: format!(
                "Intent: {intent_380}\nSub-query: {q_clean}\nReturn kind: web_highlight\nSource: [#{}] {u_short} | {t_clean}\nExcerpt: {s_clean}",
                h.native_rank
            ),
        });
    }
    for (idx, k) in bounded_know.iter().enumerate() {
        let attr = if k.attribution.is_empty() {
            "licensed_provider".to_string()
        } else {
            k.attribution.join(", ")
        };
        let as_of_suffix = k
            .as_of
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(|s| format!(" (as_of: {s})"))
            .unwrap_or_default();
        let t_clean = truncate_chars(&collapse_ws(&k.title), 95);
        let d_clean = truncate_chars(&collapse_ws(&k.description), 340);
        let q_clean = truncate_chars(&k.query, 240);
        candidates.push(TaggedCand {
            id: format!("k_{idx}"),
            kind: TaggedKind::Know(k.clone()),
            choice_text: format!("[knowledge] {attr}{as_of_suffix} | {t_clean} — {d_clean}")
                .trim()
                .to_string(),
            state_text: format!(
                "Intent: {intent_380}\nSub-query: {q_clean}\nReturn kind: knowledge\nSource: {t_clean} (attribution: {attr}; as_of: {})\nExcerpt: {d_clean}",
                k.as_of.as_deref().unwrap_or("unspecified")
            ),
        });
    }

    let choice_slice = &candidates[..candidates.len().min(choice_pool_limit)];
    let mut choice_questions = Map::new();
    for (chunk_idx, chunk) in choice_slice.chunks(6).enumerate() {
        let mut criteria = Map::new();
        for c in chunk {
            criteria.insert(c.id.clone(), json!(c.choice_text));
        }
        criteria.insert(
            "none_of_the_above".to_string(),
            json!("None of the candidate returns ground the answer."),
        );
        let q_key = if chunk_idx == 0 {
            "choice_best_search_hit".to_string()
        } else {
            format!("choice_best_search_hit__{chunk_idx}")
        };
        choice_questions.insert(
            q_key,
            json!({
                "type": "choice",
                "instructions": "Which candidate search hit provides the strongest authoritative evidence to answer the task?",
                "criteria": criteria,
            }),
        );
    }

    let mut branch_queries: Vec<String> = Vec::new();
    for q in bounded_web
        .iter()
        .map(|h| &h.query)
        .chain(bounded_know.iter().map(|k| &k.query))
    {
        if !branch_queries.contains(q) {
            branch_queries.push(q.clone());
        }
    }

    let mut fused_lines: Vec<String> = Vec::new();
    for h in bounded_web.iter().take(5) {
        fused_lines.push(format!(
            "{}. [{}] {}: {}",
            fused_lines.len() + 1,
            short_url_with_path(&h.url, 75),
            truncate_chars(&h.title, 95),
            truncate_chars(&h.snippet, 210)
        ));
    }
    for k in bounded_know.iter().take(2) {
        if fused_lines.len() >= 6 {
            break;
        }
        let attr = if k.attribution.is_empty() {
            "licensed_provider".to_string()
        } else {
            k.attribution.join(", ")
        };
        let as_of_part = k
            .as_of
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(|s| format!(" (as_of: {s})"))
            .unwrap_or_default();
        fused_lines.push(format!(
            "{}. [knowledge: {attr}{as_of_part}] {}: {}",
            fused_lines.len() + 1,
            truncate_chars(&k.title, 95),
            truncate_chars(&k.description, 200)
        ));
    }

    let sub_joined = truncate_chars(
        &branch_queries
            .iter()
            .take(4)
            .cloned()
            .collect::<Vec<_>>()
            .join(" ; "),
        260,
    );
    let fused_summary_text = format_fanout_summary_state(
        &intent_380,
        perceived_difficulty,
        branch_queries.len(),
        &sub_joined,
        bounded_web.len() + bounded_know.len(),
        &fused_lines,
        eff_round_init,
        prior_query_count,
        prior_extract_count,
    );

    let top_finalist_ids: HashSet<String> = candidates
        .iter()
        .filter(|c| matches!(&c.kind, TaggedKind::Web(_)))
        .take(6)
        .map(|c| c.id.clone())
        .collect();

    let mut pass_items: Vec<Value> = Vec::with_capacity(candidates.len() + 2);
    pass_items.push(json!({
        "model": "reflex-search-0.4.6",
        "state": {
            "__s1_doc_kind": "choice_state",
            "text": format!("Question: {}\nSearch query: {}", truncate_chars(intent, 420), sub_joined),
        },
        "questions": choice_questions,
    }));

    for c in &candidates {
        let mut qs = Map::new();
        qs.insert(
            "score_return_relevance".to_string(),
            json!({
                "type": "score",
                "instructions": "Rate how directly and authoritatively this search return (web highlight or knowledge fact) helps answer the research intent from 1 to 5.",
                "criteria": ["Irrelevant", "Weak", "Context", "Strong", "Direct"],
            }),
        );
        if top_finalist_ids.contains(&c.id) {
            qs.insert(
                "noul_hit_worth_reading".to_string(),
                json!({
                    "type": "boolean",
                    "instructions": "This candidate search hit is worth fetching in full to answer the user task.",
                }),
            );
            if let Some(ad) = adapter
                && ad.worth_reading.is_some()
                && (ad
                    .worth_reading
                    .as_ref()
                    .and_then(|s| s.w.as_ref())
                    .is_some()
                    || !ad.centroids.is_empty())
            {
                qs.insert("state_z".to_string(), json!({ "type": "state_z" }));
            }
        }
        pass_items.push(json!({
            "model": "reflex-search-0.4.6",
            "state": { "__s1_doc_kind": "search_return", "text": c.state_text },
            "questions": qs,
        }));
    }

    let mut summary_qs = Map::new();
    summary_qs.insert(
        "score_evidence_coverage".to_string(),
        json!({
            "type": "score",
            "instructions": "Rate how completely this fused set of parallel search highlights and knowledge facts covers all required parts of the research intent from 1 to 5.",
            "criteria": ["Empty", "OffTarget", "Partial", "MostlyCovered", "Complete"],
        }),
    );
    summary_qs.insert(
        "choice_next_step".to_string(),
        json!({
            "type": "choice",
            "instructions": "Given the research intent and current parallel search returns, which next action should the search runtime take?",
            "criteria": {
                "answer": "Answer directly from the returned highlights and knowledge facts because they already state the requested facts clearly.",
                "read": "Call reflex-extract on the top-ranked authoritative URL(s) because full page tables, quotes, or detailed verification are needed.",
                "revise": "Revise and run a follow-up search with relaxed constraints or new angles because current returns are empty or off-target.",
                "stop": "Stop searching and state the remaining evidence gap because repeated searches failed to surface authoritative sources.",
                "none_of_the_above": "None of the candidate actions apply."
            }
        }),
    );
    // Always extract `state_z` on the Gate-2 summary item (`0.0 ms` extra forward pass) so
    // adapter shifts and the Round-1 `highlights_sufficient` probe operate on `summary_z`.
    summary_qs.insert("state_z".to_string(), json!({ "type": "state_z" }));
    pass_items.push(json!({
        "model": "reflex-search-0.4.6",
        "state": { "__s1_doc_kind": "fanout_summary", "text": fused_summary_text },
        "questions": Value::Object(summary_qs),
    }));
    if has_native_set_shape {
        let intent_stub = format!(
            "Intent: {}\nDifficulty: medium\nProgress: round=1 | prior_queries=0 | prior_extracts=0\nSub-queries (1): {}\nTop fused returns (5 total):\n1. [example.org/doc] Reference summary: Returned search highlights for query.",
            truncate_chars(&collapse_ws(intent), 380),
            truncate_chars(&collapse_ws(intent), 100)
        );
        pass_items.push(json!({
            "model": "reflex-search-0.4.6",
            "state": { "__s1_doc_kind": "fanout_summary", "text": intent_stub },
            "questions": {
                "noul_intent_is_set_shaped": {
                    "type": "boolean",
                    "instructions": "The user task asks for an exhaustive list, set of items, or exact count of a set."
                }
            }
        }));
    }

    let res_items = run_s1_cpu_batch(engine, &pass_items)?;

    let mut cond_choice_prob_map: HashMap<String, f64> = HashMap::new();
    let mut cand_chunk_size_map: HashMap<String, usize> = HashMap::new();
    let mut min_abstain_prob = 1.0f64;

    if let Some(ans_obj) = res_items
        .first()
        .and_then(|v| v.get("answers"))
        .and_then(Value::as_object)
    {
        for ans in ans_obj.values() {
            if let Some(probs) = ans.get("probabilities").and_then(Value::as_object) {
                let p_abs = probs
                    .get("none_of_the_above")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0);
                min_abstain_prob = min_abstain_prob.min(p_abs);
                let non_abs: Vec<(&String, f64)> = probs
                    .iter()
                    .filter(|(k, _)| k.as_str() != "none_of_the_above")
                    .map(|(k, v)| (k, v.as_f64().unwrap_or(0.0)))
                    .collect();
                let present_mass = (1.0 - p_abs).max(0.15);
                let chunk_sz = non_abs.len().max(1);
                for (k, pv) in non_abs {
                    cond_choice_prob_map.insert(k.clone(), (pv / present_mass).min(1.0));
                    cand_chunk_size_map.insert(k.clone(), chunk_sz);
                }
            }
        }
    }

    let mut score_norm_map: HashMap<String, f64> = HashMap::new();
    let mut max_score_norm = 0.0f64;
    let mut worth_map: HashMap<String, f64> = HashMap::new();

    for (idx, c) in candidates.iter().enumerate() {
        let raw_score = res_items
            .get(1 + idx)
            .and_then(|v| v.get("answers"))
            .and_then(|a| a.get("score_return_relevance"))
            .and_then(|s| s.get("score"))
            .and_then(Value::as_f64)
            .unwrap_or(2.0);
        let s_norm = (raw_score / 4.0).clamp(0.0, 1.0);
        score_norm_map.insert(c.id.clone(), s_norm);
        if s_norm > max_score_norm {
            max_score_norm = s_norm;
        }
        if top_finalist_ids.contains(&c.id)
            && let Some(w_ans) = res_items
                .get(1 + idx)
                .and_then(|v| v.get("answers"))
                .and_then(|a| a.get("noul_hit_worth_reading"))
        {
            let raw_prob = w_ans
                .get("probability")
                .or_else(|| w_ans.get("noul"))
                .and_then(Value::as_f64)
                .unwrap_or(0.5);
            let z_vec: Option<Vec<f32>> = res_items
                .get(1 + idx)
                .and_then(|v| v.get("answers"))
                .and_then(|a| a.get("state_z"))
                .and_then(|sz| sz.get("z"))
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_f64().map(|f| f as f32))
                        .collect()
                });
            let prob = apply_adapter_prob_shift(
                raw_prob,
                z_vec.as_deref(),
                adapter.and_then(|a| a.worth_reading.as_ref()),
                adapter,
            );
            worth_map.insert(c.id.clone(), prob);
        }
    }

    let summary_idx = 1 + candidates.len();
    let coverage_raw = res_items
        .get(summary_idx)
        .and_then(|v| v.get("answers"))
        .and_then(|a| a.get("score_evidence_coverage"))
        .and_then(|s| s.get("score"))
        .and_then(Value::as_f64)
        .unwrap_or(2.0);
    let coverage_norm = (coverage_raw / 4.0).clamp(0.0, 1.0);
    let summary_ans = res_items.get(summary_idx).and_then(|v| v.get("answers"));
    let summary_z: Option<Vec<f32>> = summary_ans
        .and_then(|a| a.get("state_z"))
        .and_then(|sz| sz.get("z"))
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_f64().map(|f| f as f32))
                .collect()
        });
    let pool_truly_abstained = min_abstain_prob >= 0.8 && max_score_norm < 0.4;

    struct ScoredEntry {
        idx: usize,
        item: UnifiedEvidenceItem,
        is_noise: bool,
        matched_branches: Vec<usize>,
    }

    let mut scored_entries: Vec<ScoredEntry> = candidates
        .into_iter()
        .enumerate()
        .map(|(idx, c)| {
            let cond_c_prob = cond_choice_prob_map.get(&c.id).copied().unwrap_or(0.0);
            let chunk_len = cand_chunk_size_map.get(&c.id).copied().unwrap_or(5);
            let choice_share_gate = 0.85 / (chunk_len.max(2) as f64);
            let s_norm = score_norm_map.get(&c.id).copied().unwrap_or(0.0);
            let rrf_val = match &c.kind {
                TaggedKind::Web(h) => h.rrf_score,
                TaggedKind::Know(k) => k.rrf_score,
            };
            let rrf_norm = rrf_val.min(0.45) / 0.45;
            let rrf_gate = if cond_c_prob >= choice_share_gate || s_norm >= 0.42 {
                1.0
            } else {
                (cond_c_prob / choice_share_gate).max(s_norm / 0.42)
            };
            let worth_val = worth_map.get(&c.id).copied();
            let worth_bonus = match (&c.kind, worth_val) {
                (TaggedKind::Web(_), Some(w)) => 0.06 * (w - 0.5),
                _ => 0.0,
            };
            let mut rel =
                0.38 * s_norm + 0.40 * cond_c_prob + 0.22 * (rrf_norm * rrf_gate) + worth_bonus;
            let mut is_noise = false;

            match c.kind {
                TaggedKind::Web(h) => {
                    let rel_rounded = round3(rel.clamp(0.0, 1.0));
                    let item = UnifiedEvidenceItem::WebHighlight {
                        domain: domain_of_url(&h.url),
                        url: h.url,
                        title: h.title,
                        highlights: truncate_chars(&h.snippet, 460),
                        page_age: h.page_age,
                        matched_query: h.query,
                        branch_hits: if h.branch_count > 1 {
                            Some(h.branch_count)
                        } else {
                            None
                        },
                        relevance_score: rel_rounded,
                        worth_reading_prob: worth_val.map(round3),
                    };
                    ScoredEntry {
                        idx,
                        item,
                        is_noise,
                        matched_branches: h.matched_branches,
                    }
                }
                TaggedKind::Know(k) => {
                    if has_no_data_disclaimer(&k.description) {
                        rel *= 0.12;
                        is_noise = true;
                    } else if rel < knowledge_min_score {
                        is_noise = true;
                    }
                    let rel_rounded = round3(rel.clamp(0.0, 1.0));
                    let as_of_clean = k.as_of.filter(|s| !s.trim().is_empty());
                    let item = UnifiedEvidenceItem::Knowledge {
                        knowledge_type: k.knowledge_type,
                        title: k.title,
                        description: truncate_chars(&k.description, 460),
                        attribution: k.attribution,
                        as_of: as_of_clean,
                        matched_query: k.query,
                        branch_hits: if k.branch_count > 1 {
                            Some(k.branch_count)
                        } else {
                            None
                        },
                        relevance_score: rel_rounded,
                    };
                    ScoredEntry {
                        idx,
                        item,
                        is_noise,
                        matched_branches: Vec::new(),
                    }
                }
            }
        })
        .collect();

    scored_entries.sort_by(|a, b| {
        b.item
            .relevance_score()
            .partial_cmp(&a.item.relevance_score())
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut protected_ids: HashSet<usize> = HashSet::new();
    if accepted_branches >= 2 {
        for b_idx in 0..accepted_branches {
            if let Some(top_b) = scored_entries.iter().find(|e| {
                matches!(e.item, UnifiedEvidenceItem::WebHighlight { .. })
                    && !e.is_noise
                    && e.matched_branches.contains(&b_idx)
            }) {
                protected_ids.insert(top_b.idx);
            }
        }
    }

    let mut eligible: Vec<(usize, UnifiedEvidenceItem)> = Vec::new();
    for entry in &scored_entries {
        if entry.is_noise {
            continue;
        }
        if protected_ids.contains(&entry.idx) {
            eligible.push((entry.idx, entry.item.clone()));
        } else {
            match &entry.item {
                UnifiedEvidenceItem::WebHighlight {
                    relevance_score, ..
                } if *relevance_score >= web_min_score => {
                    eligible.push((entry.idx, entry.item.clone()));
                }
                UnifiedEvidenceItem::Knowledge {
                    relevance_score, ..
                } if *relevance_score >= knowledge_min_score.max(web_min_score) => {
                    eligible.push((entry.idx, entry.item.clone()));
                }
                _ => {}
            }
        }
    }

    if eligible.len() < 2 && !pool_truly_abstained {
        for entry in &scored_entries {
            if eligible.len() >= 2 {
                break;
            }
            if matches!(entry.item, UnifiedEvidenceItem::WebHighlight { .. })
                && !entry.is_noise
                && !eligible.iter().any(|(id, _)| *id == entry.idx)
            {
                eligible.push((entry.idx, entry.item.clone()));
            }
        }
    }

    let kept: Vec<UnifiedEvidenceItem> = if eligible.len() <= max_items {
        eligible.into_iter().map(|(_, it)| it).collect()
    } else {
        let mut mandatory: Vec<(usize, UnifiedEvidenceItem)> = eligible
            .iter()
            .filter(|(id, _)| protected_ids.contains(id))
            .take(max_items)
            .cloned()
            .collect();
        let mand_ids: HashSet<usize> = mandatory.iter().map(|(id, _)| *id).collect();
        let fillers = eligible
            .into_iter()
            .filter(|(id, _)| !mand_ids.contains(id))
            .take(max_items.saturating_sub(mandatory.len()));
        mandatory.extend(fillers);
        mandatory.sort_by(|a, b| {
            b.1.relevance_score()
                .partial_cmp(&a.1.relevance_score())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        mandatory.into_iter().map(|(_, it)| it).collect()
    };

    let mut non_mirror_web: Vec<&UnifiedEvidenceItem> = kept
        .iter()
        .filter(|e| matches!(e, UnifiedEvidenceItem::WebHighlight { .. }))
        .collect();

    let eff_round = round.max(1);
    let max_rec_urls = if eff_round == 1 {
        if is_hard_shape { 4 } else { 3 }
    } else if eff_round == 2 {
        2
    } else {
        adapter
            .and_then(|a| a.policy.round3_max_extract_urls)
            .unwrap_or(1)
    };

    non_mirror_web.sort_by(|a, b| {
        let score_of = |ev: &UnifiedEvidenceItem| -> f64 {
            match ev {
                UnifiedEvidenceItem::WebHighlight {
                    relevance_score,
                    branch_hits,
                    worth_reading_prob,
                    ..
                } => {
                    if is_hard_shape {
                        let bh = branch_hits.unwrap_or(1).saturating_sub(1) as f64;
                        relevance_score * (1.0 + 0.12 * bh)
                    } else {
                        relevance_score * (0.55 + 0.45 * worth_reading_prob.unwrap_or(0.5))
                    }
                }
                _ => 0.0,
            }
        };
        score_of(b)
            .partial_cmp(&score_of(a))
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let top_web_urls: Vec<String> = non_mirror_web
        .into_iter()
        .take(max_rec_urls)
        .filter_map(|e| match e {
            UnifiedEvidenceItem::WebHighlight { url, .. } => Some(url.clone()),
            _ => None,
        })
        .collect();

    let top_worth = worth_map.values().copied().fold(0.0f64, f64::max);
    let mut quote_inputs = vec![intent.to_string()];
    quote_inputs.extend(branch_queries);
    let unverified_quote = has_unverified_quoted_phrase(&quote_inputs, &kept);
    let top_score = kept
        .first()
        .map(UnifiedEvidenceItem::relevance_score)
        .unwrap_or(0.0);

    let set_shape_ans = if has_native_set_shape {
        res_items
            .get(summary_idx + 1)
            .and_then(|v| v.get("answers"))
    } else {
        None
    };
    let set_shape_prob = if has_native_set_shape
        && let Some(p_nat) = set_shape_ans
            .and_then(|a| a.get("noul_intent_is_set_shaped"))
            .and_then(|n| n.get("probability").or_else(|| n.get("noul")))
            .and_then(Value::as_f64)
    {
        if adapter.and_then(|a| a.set_shape.as_ref()).is_some() {
            crate::adapter::set_shape_probability(p_nat, summary_z.as_deref(), adapter).map(round3)
        } else {
            Some(round3(p_nat))
        }
    } else {
        crate::adapter::set_shape_probability(0.5, summary_z.as_deref(), adapter)
    };
    let is_broad_research = is_hard_shape
        || set_shape_prob.is_some_and(|p| p >= 0.50)
        || intent_is_multifacet_research(intent);

    let next_probs = summary_ans
        .and_then(|a| a.get("choice_next_step"))
        .and_then(|c| c.get("probabilities"))
        .and_then(Value::as_object);
    let p_ns_ans = next_probs
        .and_then(|p| p.get("answer"))
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let p_ns_read = next_probs
        .and_then(|p| p.get("read"))
        .and_then(Value::as_f64)
        .unwrap_or(0.5);
    let p_ns_rev = next_probs
        .and_then(|p| p.get("revise"))
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let p_ns_stop = next_probs
        .and_then(|p| p.get("stop"))
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let p_ns_abs = next_probs
        .and_then(|p| p.get("none_of_the_above"))
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let ns_mass = (1.0 - p_ns_abs).max(0.15);
    let c_ans = (p_ns_ans / ns_mass).min(1.0);
    let c_read = (p_ns_read / ns_mass).min(1.0);
    let c_rev = (p_ns_rev / ns_mass).min(1.0);
    let c_stop = (p_ns_stop / ns_mass).min(1.0);

    let highlights_sufficient_prob = if eff_round == 1 {
        crate::adapter::r1_highlights_sufficient_prob(
            summary_z.as_deref(),
            Some(engine.artifact_calibration()),
        )
        .map(round3)
    } else {
        None
    };

    let (next_step, next_step_reason, recommended_extract_urls) = if kept.is_empty()
        || (pool_truly_abstained && top_score < 0.16)
    {
        let ns = if was_retried {
            NextStepHint::Stop
        } else {
            NextStepHint::Revise
        };
        let reason = if ns == NextStepHint::Revise {
            "Returned hits appear off-target for the intent; revise with different terms or facets while preserving required site: filters."
        } else {
            "Available searches did not surface authoritative evidence; answer only what is supported and state the gap."
        };
        (ns, reason.to_string(), Vec::new())
    } else {
        let stop_base = (c_ans + c_stop).clamp(0.02, 0.98);
        let stop_prob_eff = apply_adapter_prob_shift(
            stop_base,
            summary_z.as_deref(),
            adapter.and_then(|a| a.next_step_stop.as_ref()),
            adapter,
        );

        let min_ans_round = adapter.and_then(|a| a.policy.min_answer_round).unwrap_or(1);
        let broad_taper_opt = adapter.and_then(|a| a.policy.broad_taper_round);

        let top_know_rel = kept
            .iter()
            .filter_map(|e| match e {
                UnifiedEvidenceItem::Knowledge {
                    relevance_score, ..
                } => Some(*relevance_score),
                _ => None,
            })
            .fold(0.0f64, f64::max);
        let is_simple_lookup = !is_broad_research
            && !intent_needs_full_page_read(intent, perceived_difficulty)
            && !unverified_quote;
        let ladder_thresh = if min_ans_round >= 3 {
            0.66
        } else if broad_taper_opt.is_some() {
            0.56
        } else {
            0.60
        };
        let explicit_floor = adapter.and_then(|a| a.policy.r1_highlight_floor);
        let r1_suf_thresh = explicit_floor.unwrap_or(ladder_thresh);
        let r1_probe_disabled = r1_suf_thresh >= 1.0;
        let r1_side_door_floor = if explicit_floor.is_some() {
            (r1_suf_thresh - 0.18_f64).max(0.42)
        } else {
            0.42
        };
        let direct_answer_ready = is_simple_lookup
            && ((perceived_difficulty == PerceivedDifficulty::Easy && coverage_norm >= 0.55)
                || (top_know_rel >= 0.68 && coverage_norm >= 0.45)
                || (coverage_norm >= 0.76 && top_worth < 0.72)
                || (highlights_sufficient_prob.is_none()
                    && c_ans >= 0.34
                    && coverage_norm >= 0.65)
                || (eff_round == 1
                    && !r1_probe_disabled
                    && coverage_norm >= 0.48
                    && c_ans >= 0.14
                    && highlights_sufficient_prob.is_some_and(|p| {
                        p >= r1_suf_thresh || (c_ans >= 0.52 && p >= r1_side_door_floor)
                    })));

        let should_revise_weak = eff_round <= 2
            && !was_retried
            && !is_broad_research
            && !direct_answer_ready
            && top_know_rel < 0.65
            && coverage_norm < 0.52
            && c_rev >= 0.225
            && c_read < 0.54;

        let default_min_stop = if is_broad_research {
            broad_taper_opt.unwrap_or(7)
        } else {
            5
        };
        let min_stop_round = default_min_stop.max(min_ans_round);
        let has_cumulative_depth =
            prior_query_count >= 10 || prior_extract_count >= 6 || eff_round > min_stop_round;
        let should_stop_spinout = eff_round >= min_stop_round
            && has_cumulative_depth
            && !unverified_quote
            && ((c_stop >= 0.042 || c_rev >= 0.175) && c_read < 0.61);

        if should_revise_weak {
            (
                NextStepHint::Revise,
                "Current returns weakly match the research intent; revise sub_queries with more specific entity/domain terms or alternative facets before extracting marginal pages.".to_string(),
                Vec::new(),
            )
        } else if should_stop_spinout {
            (
                NextStepHint::Stop,
                format!(
                    "Round {eff_round}: Repeated search rounds reached diminishing marginal evidence gain — stop searching and synthesize your best grounded answer citing verified sources."
                ),
                Vec::new(),
            )
        } else {
            let raw_should_read = if direct_answer_ready {
                false
            } else if eff_round == 1 {
                let r1_read_signal = if highlights_sufficient_prob.is_some() {
                    c_read >= 0.54
                } else {
                    top_worth >= 0.58
                };
                is_broad_research
                    || intent_needs_full_page_read(intent, perceived_difficulty)
                    || unverified_quote
                    || (perceived_difficulty == PerceivedDifficulty::Medium
                        && (c_ans < 0.275 || coverage_norm < 0.58 || r1_read_signal))
                    || (perceived_difficulty == PerceivedDifficulty::Easy
                        && coverage_norm < 0.34
                        && r1_read_signal)
            } else if eff_round == 2 {
                if is_broad_research {
                    unverified_quote || top_worth >= 0.56 || coverage_norm < 0.54 || c_read >= 0.54
                } else {
                    let stop_gate_r2 = !unverified_quote
                        && (stop_prob_eff >= 0.295 || c_ans >= 0.275)
                        && coverage_norm >= 0.56
                        && c_read < 0.56;
                    !stop_gate_r2
                        && (unverified_quote
                            || top_worth >= 0.62
                            || c_read >= 0.57
                            || (perceived_difficulty == PerceivedDifficulty::Medium
                                && coverage_norm < 0.44))
                }
            } else if is_broad_research {
                if let Some(bt_round) = broad_taper_opt
                    && eff_round >= bt_round
                    && !unverified_quote
                    && (coverage_norm >= 0.50 || (stop_prob_eff >= 0.275 && coverage_norm >= 0.44))
                {
                    false
                } else if eff_round >= 7
                    && !unverified_quote
                    && (stop_prob_eff >= 0.28 || coverage_norm >= 0.54)
                    && top_worth < 0.78
                {
                    false
                } else {
                    let broad_cov_floor = if eff_round <= 4
                        && intent_needs_full_page_read(intent, perceived_difficulty)
                    {
                        0.42
                    } else {
                        0.30
                    };
                    max_rec_urls > 0
                        && (unverified_quote
                            || top_worth >= 0.72
                            || coverage_norm < broad_cov_floor
                            || c_read >= 0.56)
                }
            } else if eff_round >= 4
                && !unverified_quote
                && ((stop_prob_eff >= 0.275 && coverage_norm >= 0.48)
                    || (coverage_norm >= 0.56 && c_read < 0.56))
            {
                false
            } else {
                max_rec_urls > 0
                    && (unverified_quote
                        || top_worth >= 0.72
                        || (stop_prob_eff < 0.29 && coverage_norm < 0.40))
            };
            let enforce_min_ans =
                !direct_answer_ready && eff_round < min_ans_round && max_rec_urls > 0;
            let should_read_v046 = enforce_min_ans || raw_should_read;

            if !top_web_urls.is_empty() && should_read_v046 {
                let reason = if eff_round == 1 {
                    "Call you-extract on recommended_extract_urls (1–3 pages) to verify full-page details, tables, or missing facets before answering."
                } else if eff_round == 2 {
                    "Round 2: Extract at most 1–2 high-value URLs from recommended_extract_urls to resolve remaining gaps, then transition to synthesis."
                } else {
                    "Round 3+: Extract only recommended_extract_urls[0] to verify the final missing quote or table, then synthesize immediately."
                };
                (NextStepHint::Read, reason.to_string(), top_web_urls)
            } else {
                let reason = if eff_round >= 3 {
                    "Round 3+: Sufficient evidence gathered across rounds — avoid further marginal page reads and synthesize your final answer now."
                } else {
                    "Top-ranked highlights/knowledge directly address this focused intent — answer concisely citing source URLs/attribution, or extract recommended_extract_urls[0] only if a detail is truncated."
                };
                (
                    NextStepHint::Answer,
                    reason.to_string(),
                    top_web_urls.into_iter().take(1).collect(),
                )
            }
        }
    };

    let filtered_count = scored_entries.len().saturating_sub(kept.len());
    Some(Gate2Outcome {
        evidence: kept,
        filtered_count,
        evidence_coverage_score: round3(coverage_norm),
        set_shape_prob,
        highlights_sufficient_prob,
        next_step,
        next_step_reason,
        recommended_extract_urls,
        backend: "rust-cpu",
        s1_latency_ms: t0.elapsed().as_millis() as u64,
    })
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
pub fn build_extract_recovery_hint(
    url: &str,
    document_intent: &str,
    extracted: bool,
    meets_intent: bool,
    intent_match_score: f64,
    title: &str,
    markdown: &str,
    ssrf_blocked: bool,
) -> Option<ExtractRecoveryHint> {
    build_extract_recovery_hint_with_floor(
        url,
        document_intent,
        extracted,
        meets_intent,
        intent_match_score,
        title,
        markdown,
        0.65,
        ssrf_blocked,
    )
}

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

fn threshold_for_doc_with_floor(
    d: &DocToScore,
    bare_root_floor: f64,
    default_doc_floor: f64,
) -> f64 {
    if is_soft_404_content(&d.title, &d.markdown) {
        0.50_f64.max(default_doc_floor)
    } else if is_bare_root_url(&d.url) && !intent_targets_homepage(&d.document_intent) {
        bare_root_floor
    } else {
        default_doc_floor
    }
}

fn lexical_score_with_floor(d: &DocToScore, bare_root_floor: f64) -> DocScore {
    let bare_root = is_bare_root_url(&d.url) && !intent_targets_homepage(&d.document_intent);
    let soft_404 = is_soft_404_content(&d.title, &d.markdown);
    let nav_penalty = if soft_404 {
        0.35
    } else if bare_root && is_nav_heavy_shell(&d.markdown) {
        0.50
    } else if bare_root {
        0.65
    } else {
        1.0
    };
    let threshold = threshold_for_doc_with_floor(d, bare_root_floor, 0.42);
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

pub fn score_extracted_docs_with_s1(
    engine: Option<&S1Engine>,
    docs: &[DocToScore],
) -> ExtractScoreOutcome {
    score_extracted_docs_with_s1_adapted(engine, docs, None)
}

pub fn score_extracted_docs_with_s1_adapted(
    engine: Option<&S1Engine>,
    docs: &[DocToScore],
    adapter: Option<&VerifiedReflexAdapter>,
) -> ExtractScoreOutcome {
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
        let snip = select_bm25_judge_snippets(&d.markdown, Some(&d.document_intent), 220, 680);
        let u_short = short_url_with_path(&d.url, 80);
        let raw_title = if d.title.trim().is_empty() {
            &u_short
        } else {
            &d.title
        };
        let t_clean = truncate_chars(&collapse_ws(raw_title), 140);
        let intent_clean = truncate_chars(&collapse_ws(&d.document_intent), 380);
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
            "model": "reflex-search-0.4.6",
            "state": {
                "__s1_doc_kind": "extracted_doc",
                "text": format!(
                    "Intent: {intent_clean}\nSource: {u_short} | {t_clean}\nLead: {}\nMatched Window: {}",
                    truncate_chars(&snip.lead, 220),
                    truncate_chars(&snip.matched_window, 680)
                ),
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
        return fallback();
    };
    if batch_items.is_empty() {
        return fallback();
    }

    let t0 = Instant::now();
    let Some(res_items) = run_s1_cpu_batch(engine, &batch_items) else {
        return fallback();
    };

    let mut out: Vec<DocScore> = vec![
        DocScore {
            intent_match_score: 0.0,
            meets_intent: false,
        };
        docs.len()
    ];
    for (b_idx, &doc_idx) in active_indices.iter().enumerate() {
        let raw_score = res_items
            .get(b_idx)
            .and_then(|v| v.get("answers"))
            .and_then(|a| a.get("score_extract_relevance"))
            .and_then(|s| s.get("score"))
            .and_then(Value::as_f64)
            .unwrap_or(2.0);
        let raw_norm_base = (raw_score / 4.0).clamp(0.0, 1.0);
        let z_vec: Option<Vec<f32>> = res_items
            .get(b_idx)
            .and_then(|v| v.get("answers"))
            .and_then(|a| a.get("state_z"))
            .and_then(|sz| sz.get("z"))
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_f64().map(|f| f as f32))
                    .collect()
            });
        let raw_norm = apply_adapter_prob_shift(
            raw_norm_base,
            z_vec.as_deref(),
            adapter.and_then(|a| a.extract_relevance.as_ref()),
            adapter,
        );
        let s1_penalty = if let Some(doc) = docs.get(doc_idx) {
            let bare_non_home =
                is_bare_root_url(&doc.url) && !intent_targets_homepage(&doc.document_intent);
            if is_soft_404_content(&doc.title, &doc.markdown) {
                0.35
            } else if bare_non_home && is_nav_heavy_shell(&doc.markdown) {
                0.65
            } else if bare_non_home {
                0.74
            } else {
                1.0
            }
        } else {
            1.0
        };
        let default_doc_floor = adapter
            .and_then(|a| a.policy.doc_meets_intent_floor)
            .or_else(|| engine.extract_meets_intent_floor())
            .unwrap_or(0.42);
        let norm = round3(raw_norm * s1_penalty);
        let threshold = docs.get(doc_idx).map_or(default_doc_floor, |d| {
            threshold_for_doc_with_floor(d, bare_root_floor, default_doc_floor)
        });
        out[doc_idx] = DocScore {
            intent_match_score: norm,
            meets_intent: norm >= threshold,
        };
    }

    ExtractScoreOutcome {
        scores: out,
        used_s1: true,
        backend: "rust-cpu",
        s1_latency_ms: t0.elapsed().as_millis() as u64,
    }
}

pub fn encode_calibration_cases_with_s1(
    engine: Option<&S1Engine>,
    target: CalibrateTarget,
    cases: &[CalibrateCaseInput],
) -> Option<(Vec<EncodedCalibrationCase>, u64)> {
    let engine = engine?;
    if cases.is_empty() {
        return None;
    }
    let t0 = Instant::now();
    let mut encoded = Vec::with_capacity(cases.len());

    for chunk in cases.chunks(64) {
        let items: Vec<Value> = chunk
            .iter()
            .map(|c| {
                let doc_kind = match c.doc_kind {
                    CalibrateDocKind::SearchHit => "search_return",
                    CalibrateDocKind::ExtractedDoc => "extracted_doc",
                    CalibrateDocKind::EvidencePack => "fanout_summary",
                };
                let mut qs = Map::new();
                qs.insert("state_z".to_string(), json!({ "type": "state_z" }));
                match target {
                    CalibrateTarget::WorthReading => {
                        qs.insert(
                            "noul_hit_worth_reading".to_string(),
                            json!({
                                "type": "boolean",
                                "instructions": "This candidate search hit is worth fetching in full to answer the user task."
                            }),
                        );
                    }
                    CalibrateTarget::ExtractRelevance => {
                        qs.insert(
                            "score_extract_relevance".to_string(),
                            json!({
                                "type": "score",
                                "instructions": "Rate how directly and completely this extracted webpage or PDF passage satisfies the document intent from 1 to 5.",
                                "criteria": ["Irrelevant", "Weak", "Context", "Strong", "Direct"],
                            }),
                        );
                    }
                    CalibrateTarget::SetShape => {
                        if engine.has_query("noul_intent_is_set_shaped") {
                            qs.insert(
                                "noul_intent_is_set_shaped".to_string(),
                                json!({
                                    "type": "boolean",
                                    "instructions": "The user task asks for an exhaustive list, set of items, or exact count of a set."
                                }),
                            );
                        }
                    }
                    CalibrateTarget::NextStepStop => {
                        qs.insert(
                            "choice_next_step".to_string(),
                            json!({
                                "type": "choice",
                                "instructions": "Given the research intent and current parallel search returns, which next action should the search runtime take?",
                                "criteria": {
                                    "answer": "Answer directly from the returned highlights and knowledge facts because they already state the requested facts clearly.",
                                    "read": "Call reflex-extract on the top-ranked authoritative URL(s) because full page tables, quotes, or detailed verification are needed.",
                                    "revise": "Revise and run a follow-up search with relaxed constraints or new angles because current returns are empty or off-target.",
                                    "stop": "Stop searching and state the remaining evidence gap because repeated searches failed to surface authoritative sources.",
                                    "none_of_the_above": "None of the candidate actions apply."
                                }
                            }),
                        );
                    }
                }
                json!({
                    "model": "reflex-search-0.4.6",
                    "state": {
                        "__s1_doc_kind": doc_kind,
                        "text": truncate_chars(&c.text, 4000),
                    },
                    "questions": qs,
                })
            })
            .collect();

        let res_items = run_s1_cpu_batch(engine, &items)?;
        if res_items.len() != chunk.len() {
            return None;
        }
        for (i, c) in chunk.iter().enumerate() {
            let ans = res_items.get(i)?.get("answers")?;
            let z_arr = ans.get("state_z")?.get("z")?.as_array()?;
            if z_arr.len() < 768 {
                return None;
            }
            let z: Vec<f32> = z_arr
                .iter()
                .take(768)
                .filter_map(|x| x.as_f64().map(|f| f as f32))
                .collect();
            if z.len() < 768 {
                return None;
            }
            let p_base = match target {
                CalibrateTarget::WorthReading => ans
                    .get("noul_hit_worth_reading")
                    .and_then(|w| w.get("probability").or_else(|| w.get("noul")))
                    .and_then(Value::as_f64)
                    .unwrap_or(0.5),
                CalibrateTarget::ExtractRelevance => {
                    let sc = ans
                        .get("score_extract_relevance")
                        .and_then(|s| s.get("score"))
                        .and_then(Value::as_f64)
                        .unwrap_or(2.0);
                    (sc / 4.0).clamp(0.02, 0.98)
                }
                CalibrateTarget::SetShape => ans
                    .get("noul_intent_is_set_shaped")
                    .and_then(|n| n.get("probability").or_else(|| n.get("noul")))
                    .and_then(Value::as_f64)
                    .map(|p| p.clamp(0.02, 0.98))
                    .unwrap_or(0.5),
                CalibrateTarget::NextStepStop => {
                    let probs = ans
                        .get("choice_next_step")
                        .and_then(|ch| ch.get("probabilities"))
                        .and_then(Value::as_object);
                    let p_ans = probs
                        .and_then(|p| p.get("answer"))
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0);
                    let p_stp = probs
                        .and_then(|p| p.get("stop"))
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0);
                    (p_ans + p_stp).clamp(0.02, 0.98)
                }
            };
            let default_group = c.text.lines().next().unwrap_or("").trim().to_lowercase();
            encoded.push(EncodedCalibrationCase {
                z,
                p_base,
                outcome: c.outcome,
                weight: c.weight.unwrap_or(1.0),
                group_id: c
                    .group_id
                    .clone()
                    .or_else(|| (!default_group.is_empty()).then_some(default_group)),
            });
        }
    }

    Some((encoded, t0.elapsed().as_millis() as u64))
}
