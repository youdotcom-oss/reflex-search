//! Search operator normalization, Round 1 vs. Round 2+ parameter gating, and domain exclusion helpers.

use crate::schemas::{
    FanoutSubQueryInput, KnowledgeMode, PerceivedDifficulty, SearchExtractionMode,
    UnifiedEvidenceItem,
};
use regex::Regex;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;
use url::Url;

pub const ZERO_RESULT_RETRY_GUIDANCE: &str = r#"Issue a new query — don't repeat this one. Ranked by what measurably rescues empty searches: first drop exact-phrase ("quoted") constraints, then widen with more common terms or a different facet — but keep domain filters (site:) unless the domain itself was wrong. If a prior search returned related sources, read one with reflex-extract before re-searching. After one retry, answer from what you have and mark the gap."#;

const SUPPORTED_LANGUAGES: &[&str] = &[
    "AR", "EU", "BN", "BG", "CA", "ZH-HANS", "ZH-HANT", "HR", "CS", "DA", "NL", "EN", "EN-GB",
    "ET", "FI", "FR", "GL", "DE", "EL", "GU", "HE", "HI", "HU", "IS", "IT", "JA", "KN", "KO", "LV",
    "LT", "MS", "ML", "MR", "NB", "PL", "PT-BR", "PT-PT", "PA", "RO", "RU", "SR", "SK", "SL", "ES",
    "SV", "TA", "TE", "TH", "TR", "UK", "VI",
];

const SUPPORTED_COUNTRIES: &[&str] = &[
    "AR", "AU", "AT", "BE", "BR", "CA", "CL", "DK", "FI", "FR", "DE", "HK", "IN", "ID", "IT", "JP",
    "KR", "MY", "MX", "NL", "NZ", "NO", "CN", "PL", "PT", "PH", "RU", "SA", "ZA", "ES", "SE", "CH",
    "TW", "TR", "GB", "US",
];

const MULTI_ENTITY_REFERENCE_HUBS: &[&str] = &[
    "wikipedia.org",
    "en.wikipedia.org",
    "wikidata.org",
    "wikimedia.org",
    "britannica.com",
    "ncbi.nlm.nih.gov",
    "pmc.ncbi.nlm.nih.gov",
    "arxiv.org",
    "sec.gov",
];

const LOW_AUTHORITY_MIRRORS: &[&str] = &[
    "grokipedia.com",
    "en-academic.com",
    "academic-accelerator.com",
    "wikiwand.com",
    "alchetron.com",
    "kids.kiddle.co",
    "kiddle.co",
    "handwiki.org",
];

#[derive(Debug, Clone)]
pub struct PreparedSubQuery {
    pub query: String,
    pub include_domains: Option<Vec<String>>,
    pub body: Value,
}

pub fn hash_normalized_query_key(key: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(key.as_bytes());
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(16);
    for b in &digest[..8] {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

pub fn domain_of_url(raw: &str) -> String {
    if let Ok(u) = Url::parse(raw.trim())
        && let Some(h) = u.host_str()
    {
        let low = h.to_ascii_lowercase();
        return low.strip_prefix("www.").unwrap_or(&low).to_string();
    }
    "web".to_string()
}

pub fn is_low_authority_domain(raw_url: &str) -> bool {
    let dom = domain_of_url(raw_url);
    LOW_AUTHORITY_MIRRORS.contains(&dom.as_str()) || dom.ends_with(".translate.goog")
}

pub fn dedupe_url_key(raw_url: &str) -> String {
    static JSESS_RE: OnceLock<Regex> = OnceLock::new();
    let re = JSESS_RE.get_or_init(|| {
        Regex::new(r"(?i);[a-z0-9_=-]+![^/?#]*|;jsessionid[^/?#]*").expect("valid regex")
    });
    if let Ok(u) = Url::parse(raw_url.trim()) {
        let host = u.host_str().unwrap_or("").to_ascii_lowercase();
        let host = host.strip_prefix("www.").unwrap_or(&host);
        let cleaned_path = re.replace_all(u.path(), "");
        let trimmed_path = cleaned_path.trim_end_matches('/').to_ascii_lowercase();
        let path = if trimmed_path.is_empty() {
            "/".to_string()
        } else {
            trimmed_path
        };
        let search = u
            .query()
            .map(|q| format!("?{}", q.to_ascii_lowercase()))
            .unwrap_or_default();
        format!("{host}{path}{search}")
    } else {
        raw_url
            .trim()
            .to_ascii_lowercase()
            .trim_start_matches("https://")
            .trim_start_matches("http://")
            .trim_start_matches("www.")
            .trim_end_matches('/')
            .to_string()
    }
}

pub fn relax_quoted_constraints(query: &str) -> String {
    static SITE_DOT_RE: OnceLock<Regex> = OnceLock::new();
    static QUOTE_RE: OnceLock<Regex> = OnceLock::new();
    let site_re = SITE_DOT_RE.get_or_init(|| Regex::new(r"(?i)\bsite:\.([a-z0-9.-]+)").unwrap());
    let quote_re = QUOTE_RE.get_or_init(|| Regex::new(r#""([^"]*)""#).unwrap());
    let s1 = site_re.replace_all(query, "site:$1");
    let s2 = quote_re.replace_all(&s1, "$1");
    s2.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn parse_query_tokens(query: &str) -> Vec<String> {
    static TOK_RE: OnceLock<Regex> = OnceLock::new();
    let re = TOK_RE.get_or_init(|| Regex::new(r#"[^\s"]*(?:"[^"]*"[^\s"]*)*"#).unwrap());
    re.find_iter(query)
        .map(|m| m.as_str())
        .filter(|t| !t.is_empty())
        .map(ToString::to_string)
        .collect()
}

fn parse_domain_filter_host(val: &str) -> Option<String> {
    let candidate = if val.contains("://") {
        val.to_string()
    } else {
        format!("https://{val}")
    };
    let parsed = Url::parse(&candidate).ok()?;
    let h = parsed.host_str()?.to_ascii_lowercase();
    if h.is_empty() { None } else { Some(h) }
}

struct NormalizedQuery {
    query: String,
    language: Option<String>,
    country: Option<String>,
    include_domains: Option<Vec<String>>,
}

fn normalize_query_operators(query: &str, has_explicit_exclude: bool) -> NormalizedQuery {
    let mut domains: Vec<String> = Vec::new();
    let mut output_tokens: Vec<String> = Vec::new();
    let mut language: Option<String> = None;
    let mut country: Option<String> = None;

    for token in parse_query_tokens(query) {
        if token.starts_with('"') {
            output_tokens.push(token);
            continue;
        }
        if token.len() > 5 && token.as_bytes()[..5].eq_ignore_ascii_case(b"site:") {
            if has_explicit_exclude {
                output_tokens.push(token);
                continue;
            }
            let raw_site = &token[5..];
            if raw_site.starts_with("*.") {
                continue;
            }
            if let Some(host) = parse_domain_filter_host(raw_site)
                && !domains.iter().any(|d| d.eq_ignore_ascii_case(&host))
            {
                domains.push(host);
            }
            continue;
        }

        if (token.contains("://") || token.contains('/'))
            && let Some(host) = parse_domain_filter_host(&token)
            && (token.contains("://") || host.contains('.'))
        {
            if has_explicit_exclude {
                output_tokens.push(token);
            } else if !domains.iter().any(|d| d.eq_ignore_ascii_case(&host)) {
                domains.push(host);
            }
            continue;
        }

        if token.len() > 5 && token.as_bytes()[..5].eq_ignore_ascii_case(b"lang:") {
            let val = token[5..].to_ascii_uppercase();
            if SUPPORTED_LANGUAGES.contains(&val.as_str()) && language.is_none() {
                language = Some(val);
            }
            continue;
        }

        if token.len() > 4 && token.as_bytes()[..4].eq_ignore_ascii_case(b"loc:") {
            let val = token[4..].to_ascii_uppercase();
            if SUPPORTED_COUNTRIES.contains(&val.as_str()) && country.is_none() {
                country = Some(val);
            }
            continue;
        }

        if token.len() > 9 && token.as_bytes()[..9].eq_ignore_ascii_case(b"filetype:") {
            let val = &token[9..];
            let stripped = val.strip_prefix('.').unwrap_or(val);
            output_tokens.push(format!("filetype:{stripped}"));
            continue;
        }

        output_tokens.push(token);
    }

    NormalizedQuery {
        query: output_tokens.join(" "),
        language,
        country,
        include_domains: if domains.is_empty() {
            None
        } else {
            Some(domains)
        },
    }
}

/// Validates and builds the outgoing Search API body for a single sub-query.
pub fn prepare_fanout_sub_query(
    sub: &FanoutSubQueryInput,
    round: u8,
) -> Result<PreparedSubQuery, String> {
    let round = round.max(1);
    if sub.query.trim().is_empty() {
        return Err("Query is required".to_string());
    }
    if let Some(off) = sub.offset
        && off > 9
    {
        return Err("offset must be between 0 and 9".to_string());
    }
    if let Some(cnt) = sub.count
        && !(1..=50).contains(&cnt)
    {
        return Err("count must be between 1 and 50".to_string());
    }
    if let Some(ct) = sub.crawl_timeout
        && !(1..=60).contains(&ct)
    {
        return Err("crawl_timeout must be between 1 and 60".to_string());
    }

    let effective_extraction = if round >= 2 {
        sub.extraction.unwrap_or(SearchExtractionMode::Highlights)
    } else {
        SearchExtractionMode::Highlights
    };
    let effective_extraction_source = if round >= 2 {
        sub.extraction_source
    } else {
        None
    };
    let effective_knowledge = if round >= 2 {
        sub.knowledge.unwrap_or(KnowledgeMode::Core)
    } else {
        KnowledgeMode::Core
    };
    let raw_count = sub.count.unwrap_or(10);
    let effective_count = if round >= 2 {
        raw_count
    } else {
        raw_count.min(20)
    };
    let effective_exclude = sub
        .exclude_domains
        .as_ref()
        .filter(|d| !d.is_empty())
        .cloned();

    if effective_extraction_source.is_some()
        && effective_extraction != SearchExtractionMode::FullPage
    {
        return Err(
            "extraction_source is only supported when extraction is 'full_page'. Set extraction to 'full_page' (round >= 2) or omit extraction_source.".to_string(),
        );
    }

    static SITE_REPAIR_RE: OnceLock<Regex> = OnceLock::new();
    let repair_re =
        SITE_REPAIR_RE.get_or_init(|| Regex::new(r"(?i)\bsite:\.([a-z]{2,12})\b").unwrap());
    let repaired = repair_re.replace_all(&sub.query, "site:$1");
    let normalized = normalize_query_operators(&repaired, effective_exclude.is_some());

    if normalized.query.trim().is_empty() {
        return Err("Query is empty after normalizing search operators.".to_string());
    }
    if normalized.query.chars().count() > 400 {
        return Err(format!(
            "Query exceeds the 400-character limit ({} characters).",
            normalized.query.chars().count()
        ));
    }
    let word_count = normalized.query.split_whitespace().count();
    if word_count > 50 {
        return Err(format!(
            "Query exceeds the 50-word limit ({word_count} words)."
        ));
    }

    if let Some(ref inc) = normalized.include_domains {
        if inc.len() > 500 {
            return Err("include_domains supports up to 500 domains.".to_string());
        }
        if effective_exclude.is_some() {
            return Err(
                "exclude_domains cannot be combined with include_domains (including site: filters)."
                    .to_string(),
            );
        }
    }

    let mut body = Map::new();
    body.insert("query".to_string(), json!(normalized.query));
    body.insert("count".to_string(), json!(effective_count));
    body.insert(
        "language".to_string(),
        json!(normalized.language.unwrap_or_else(|| "EN".to_string())),
    );
    if effective_knowledge == KnowledgeMode::Core {
        body.insert("knowledge".to_string(), json!("core"));
    }
    if let Some(ref c) = normalized.country {
        body.insert("country".to_string(), json!(c));
    }
    if let Some(ref f) = sub.freshness
        && !f.is_empty()
    {
        body.insert("freshness".to_string(), json!(f));
    }
    if let Some(off) = sub.offset {
        body.insert("offset".to_string(), json!(off));
    }
    if let Some(ss) = sub.safesearch {
        body.insert("safesearch".to_string(), json!(ss.as_str()));
    }
    if let Some(ref inc) = normalized.include_domains {
        body.insert("include_domains".to_string(), json!(inc));
    }
    if let Some(ref exc) = effective_exclude {
        body.insert("exclude_domains".to_string(), json!(exc));
    }

    match effective_extraction {
        SearchExtractionMode::Highlights => {
            body.insert(
                "extraction".to_string(),
                json!({ "extraction_mode": "highlights" }),
            );
        }
        SearchExtractionMode::FullPage => {
            let mut ext_obj = Map::new();
            ext_obj.insert("extraction_mode".to_string(), json!("full_page"));
            ext_obj.insert(
                "full_page".to_string(),
                json!({ "extraction_formats": ["markdown"] }),
            );
            if let Some(src) = effective_extraction_source {
                ext_obj.insert("extraction_source".to_string(), json!(src.as_str()));
            }
            body.insert("extraction".to_string(), Value::Object(ext_obj));
            body.insert(
                "crawl_timeout".to_string(),
                json!(sub.crawl_timeout.unwrap_or(10)),
            );
        }
        SearchExtractionMode::None => {}
    }

    Ok(PreparedSubQuery {
        query: normalized.query,
        include_domains: normalized.include_domains,
        body: Value::Object(body),
    })
}

/// Computes Round 2+ `suggested_exclude_domains` while protecting mandatory `site:` subdomains and encyclopedias.
pub fn compute_suggested_exclude_domains(
    intent: &str,
    sub_queries: &[FanoutSubQueryInput],
    evidence: &[UnifiedEvidenceItem],
    recommended_extract_urls: &[String],
    deduped_urls: &[String],
) -> Vec<String> {
    static SITE_RE: OnceLock<Regex> = OnceLock::new();
    let site_re = SITE_RE.get_or_init(|| {
        Regex::new(r"(?i)\bsite:(?:https?://)?(?:www\.)?([a-z0-9.-]+\.[a-z]{2,})").unwrap()
    });

    let mut mandatory: HashSet<String> = HashSet::new();
    for cap in site_re.captures_iter(intent) {
        if let Some(m) = cap.get(1) {
            mandatory.insert(m.as_str().to_ascii_lowercase());
        }
    }
    for sub in sub_queries {
        for cap in site_re.captures_iter(&sub.query) {
            if let Some(m) = cap.get(1) {
                mandatory.insert(m.as_str().to_ascii_lowercase());
            }
        }
    }

    let is_mandatory = |dom: &str| -> bool {
        mandatory
            .iter()
            .any(|m| dom == m || dom.ends_with(&format!(".{m}")) || m.ends_with(&format!(".{dom}")))
    };
    let is_ref_hub = |dom: &str| -> bool {
        MULTI_ENTITY_REFERENCE_HUBS.contains(&dom)
            || dom.ends_with(".wikipedia.org")
            || dom.ends_with(".wikimedia.org")
    };

    let mut counts: HashMap<String, usize> = HashMap::new();
    let mut count_order: Vec<String> = Vec::new();
    for ev in evidence {
        if let UnifiedEvidenceItem::WebHighlight { domain, .. } = ev
            && domain != "web"
        {
            if !counts.contains_key(domain) {
                count_order.push(domain.clone());
            }
            *counts.entry(domain.clone()).or_insert(0) += 1;
        }
    }

    let mut out: Vec<String> = Vec::new();
    let mut add_dom = |raw_dom: &str, allow_hub: bool| {
        let low = raw_dom.to_ascii_lowercase();
        let clean = low.strip_prefix("www.").unwrap_or(&low);
        if clean.is_empty() || clean == "web" || is_mandatory(clean) {
            return;
        }
        if !allow_hub && is_ref_hub(clean) {
            return;
        }
        if !out.iter().any(|d| d == clean) {
            out.push(clean.to_string());
        }
    };

    for u in recommended_extract_urls {
        add_dom(&domain_of_url(u), false);
    }
    for dom in count_order {
        if counts.get(&dom).copied().unwrap_or(0) >= 2 {
            add_dom(&dom, false);
        }
    }
    for u in deduped_urls {
        if is_low_authority_domain(u) {
            add_dom(&domain_of_url(u), true);
        }
    }

    out.truncate(12);
    out
}

pub fn compute_recommended_next_difficulty(
    current: PerceivedDifficulty,
    round: u8,
    intent: &str,
    coverage: Option<f64>,
    evidence_count: usize,
) -> PerceivedDifficulty {
    static MULTIHOP_RE: OnceLock<Regex> = OnceLock::new();
    let re = MULTIHOP_RE.get_or_init(|| {
        Regex::new(r"(?i)\b(?:every|all\b.*\bthat|how many|compare|each of|for both|list all)\b")
            .unwrap()
    });
    let cov = coverage.unwrap_or(if evidence_count >= 4 { 0.5 } else { 0.25 });
    let is_multihop = re.is_match(intent);
    if round >= 3 {
        return if cov < 0.35 && is_multihop {
            PerceivedDifficulty::Medium
        } else {
            PerceivedDifficulty::Easy
        };
    }
    if current == PerceivedDifficulty::Easy && cov < 0.42 {
        return if is_multihop {
            PerceivedDifficulty::Hard
        } else {
            PerceivedDifficulty::Medium
        };
    }
    if current == PerceivedDifficulty::Medium && cov < 0.3 && is_multihop {
        return PerceivedDifficulty::Hard;
    }
    if current == PerceivedDifficulty::Hard && cov >= 0.55 {
        return PerceivedDifficulty::Medium;
    }
    current
}
