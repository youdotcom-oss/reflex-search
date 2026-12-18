//! Caller evidence is selected from original passages, never from a model's bounded preview.

use crate::judge::extract_substantive_tokens as terms;
use crate::schemas::UnifiedEvidenceItem;
use crate::search::dedupe_url_key;
use serde_json::Value;
use std::collections::{HashMap, HashSet};

// MCP structuredContent stays schema-compatible for hosts and the stateless harness.
// Only the separate model text projection carries passage boundaries as an array.
pub(crate) fn caller_text(structured: &Value, passages: Vec<Vec<&str>>) -> String {
    let mut view = structured.clone();
    let obj = view.as_object_mut().expect("serialized search output");
    for key in [
        "intent",
        "perceived_difficulty",
        "adapter_applied",
        "evidence_coverage_score",
    ] {
        obj.remove(key);
    }
    for key in [
        "seen_extract_urls",
        "seen_query_hashes",
        "suggested_exclude_domains",
        "recommended_extract_urls",
    ] {
        if obj
            .get(key)
            .and_then(Value::as_array)
            .is_some_and(Vec::is_empty)
        {
            obj.remove(key);
        }
    }
    let items = obj["evidence"].as_array_mut().expect("serialized evidence");
    for (item, parts) in items.iter_mut().zip(passages) {
        let fields = item.as_object_mut().expect("serialized evidence item");
        for k in ["matched_query", "relevance_score", "branch_hits"] {
            fields.remove(k);
        }
        if fields["kind"] == "web_highlight" {
            fields.retain(|k, _| matches!(k.as_str(), "url" | "title" | "page_age" | "highlights"));
            fields.insert("highlights".into(), serde_json::json!(parts));
        }
    }
    view.to_string()
}

#[derive(Default)]
pub(crate) struct Passages<'a>(HashMap<String, Source<'a>>);

#[derive(Default)]
struct Source<'a> {
    primary: Vec<&'a str>,
    supplementary: Vec<&'a str>,
}

struct Candidate<'a> {
    source: usize,
    text: &'a str,
    chars: usize,
    matches: Vec<usize>,
    fields: Vec<usize>,
    prior: f64,
}

// Only the intent supplies field names. Look for a label/value boundary or a
// nearby new number, without crossing sentences or rewarding numeric lists.
fn field_terms(text: &str, query: &[String]) -> Vec<usize> {
    let text = text.to_lowercase();
    let mut fields = Vec::new();
    for clause in text.split(['\n', '.', '!', '?', ';', '。', '！', '？', '；']) {
        let mut rest = clause;
        while let Some(start) = rest.find(char::is_alphanumeric) {
            rest = &rest[start..];
            let end = rest
                .find(|c: char| !c.is_alphanumeric())
                .unwrap_or(rest.len());
            let word = &rest[..end];
            rest = &rest[end..];
            let Ok(i) = query.binary_search_by(|q| q.as_str().cmp(word)) else {
                continue;
            };
            if !word.chars().any(char::is_alphabetic) {
                continue;
            }
            let mut next = rest
                .split(|c: char| !c.is_alphanumeric())
                .filter(|s| !s.is_empty());
            let Some(value) = next.next() else { continue };
            let labeled = rest.trim_start().starts_with([':', '：', '=', '|']);
            let novel_number = |s: &str| {
                s.chars().all(char::is_numeric)
                    && query.binary_search_by(|q| q.as_str().cmp(s)).is_err()
            };
            if labeled || novel_number(value) || next.next().is_some_and(novel_number) {
                fields.push(i);
            }
        }
    }
    fields
}

impl<'a> Passages<'a> {
    pub fn add(&mut self, key: &str, hit: &'a Value) {
        let source = self.0.entry(key.to_owned()).or_default();
        let passages = &mut source.primary;
        let start = passages.len();
        let strings = |v: &'a Value| {
            v.as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .filter(|s| !s.trim().is_empty())
        };
        passages.extend(strings(&hit["contents"]["highlights"]));
        if passages.len() == start
            && let Some(md) = hit["contents"]["markdown"].as_str()
        {
            passages.extend(md.split("\n\n").filter(|s| !s.trim().is_empty()));
        }
        source.supplementary.extend(strings(&hit["snippets"]));
        if let Some(desc) = hit["description"].as_str().filter(|s| !s.trim().is_empty()) {
            source.supplementary.push(desc);
        }
    }

    pub fn select(&self, intent: &str, evidence: &mut [UnifiedEvidenceItem]) -> Vec<Vec<&'a str>> {
        // Pool the old 460 characters plus ~240 saved by the compact projection. A source may
        // borrow from others, but neither fallback nor neural search can emit partial passages.
        let web = evidence
            .iter()
            .filter(|e| matches!(e, UnifiedEvidenceItem::WebHighlight { .. }))
            .count();
        let mut remaining = (web * 700).max(1024);
        let mut query: Vec<_> = terms(intent).into_iter().collect();
        query.sort_unstable();
        let mut frequency = vec![0; query.len()];
        let mut pool = Vec::new();
        for (source, item) in evidence.iter().enumerate() {
            let UnifiedEvidenceItem::WebHighlight { url, .. } = item else {
                continue;
            };
            let Some(passages) = self.0.get(&dedupe_url_key(url)) else {
                continue;
            };
            let mut seen = HashSet::new();
            let mut primary_terms = HashSet::new();
            let mut has_primary = false;
            for (pos, &text) in passages
                .primary
                .iter()
                .chain(&passages.supplementary)
                .enumerate()
            {
                let chars = text.chars().count();
                if chars > remaining
                    || !seen.insert(text.split_whitespace().collect::<Vec<_>>().join(" "))
                {
                    continue;
                }
                let words = terms(text);
                let matches: Vec<_> = query
                    .iter()
                    .enumerate()
                    .filter_map(|(i, t)| words.contains(t).then_some(i))
                    .collect();
                if pos < passages.primary.len() {
                    has_primary = true;
                    primary_terms.extend(matches.iter().copied());
                } else if has_primary && matches.iter().all(|i| primary_terms.contains(i)) {
                    continue;
                }
                for &i in &matches {
                    frequency[i] += 1;
                }
                pool.push(Candidate {
                    source,
                    text,
                    chars,
                    fields: if matches.is_empty() {
                        Vec::new()
                    } else {
                        field_terms(text, &query)
                    },
                    matches,
                    prior: 1.0 + 0.5 / (pos + 1) as f64 + 0.5 / (source + 1) as f64,
                });
            }
        }
        let initial: Vec<_> = frequency
            .iter()
            .map(|n| 1.0 + (((pool.len() + 1) as f64) / ((n + 1) as f64)).ln())
            .collect();
        // A field covered in one document can still be the point of reading another.
        let mut weights = vec![initial; evidence.len()];
        let mut selected = vec![Vec::new(); evidence.len()];
        while !pool.is_empty() && remaining > 0 {
            let mut best = None;
            let mut high = 0.0;
            for (idx, p) in pool.iter().enumerate() {
                let count = selected[p.source].len();
                if count >= 6 || p.chars + 2 * usize::from(count > 0) > remaining {
                    continue;
                }
                let overlap: f64 = p.matches.iter().map(|&i| weights[p.source][i]).sum();
                // At most one extra matched term, discounted just like ordinary overlap.
                let field = p
                    .fields
                    .iter()
                    .map(|&i| weights[p.source][i])
                    .fold(0.0, f64::max);
                let score = (p.prior + overlap + field)
                    / ((1.0 + 0.35 * count as f64) * (1.0 + p.chars as f64 / 800.0).sqrt());
                if score > high {
                    high = score;
                    best = Some(idx);
                }
            }
            let Some(best) = best else { break };
            let p = pool.remove(best);
            // Keep every source URL, but spend the shared budget on each exact passage once.
            pool.retain(|candidate| candidate.text != p.text);
            for i in p.matches {
                weights[p.source][i] *= 0.45;
            }
            let dest = &mut selected[p.source];
            remaining -= p.chars + 2 * usize::from(!dest.is_empty());
            dest.push(p.text);
        }
        for (item, parts) in evidence.iter_mut().zip(&selected) {
            if let UnifiedEvidenceItem::WebHighlight { highlights, .. } = item {
                *highlights = parts.join("\n\n");
            }
        }
        selected
    }
}
