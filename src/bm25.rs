//! Unigram and bigram BM25 sliding-window selector and batch character-budget calculator.

use crate::schemas::PerceivedDifficulty;
use std::collections::{HashMap, HashSet};

const STOPWORDS: &[&str] = &[
    "the",
    "and",
    "for",
    "with",
    "from",
    "that",
    "this",
    "what",
    "which",
    "when",
    "where",
    "whose",
    "have",
    "were",
    "been",
    "into",
    "about",
    "according",
    "page",
    "read",
    "extract",
    "find",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bm25JudgeSnippets {
    pub lead: String,
    pub matched_window: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bm25WindowSelection {
    pub content: String,
    pub windowed: bool,
    pub range: Option<(usize, usize)>,
}

fn is_stopword(w: &str) -> bool {
    STOPWORDS.contains(&w)
}

fn extract_unigrams_and_bigrams(text: &str) -> Vec<String> {
    let lower = text.to_ascii_lowercase();
    let mut words = Vec::new();
    let mut cur = String::new();
    for ch in lower.chars() {
        if ch.is_ascii_alphanumeric() {
            cur.push(ch);
        } else {
            if cur.len() >= 2 && !is_stopword(&cur) {
                words.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
    }
    if cur.len() >= 2 && !is_stopword(&cur) {
        words.push(cur);
    }

    let mut terms = words.clone();
    for i in 0..words.len().saturating_sub(1) {
        terms.push(format!("{}_{}", words[i], words[i + 1]));
    }
    terms
}

fn unique_ordered_terms(text: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for t in extract_unigrams_and_bigrams(text) {
        if seen.insert(t.clone()) {
            out.push(t);
        }
    }
    out
}

fn collapse_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn char_offsets(s: &str) -> Vec<usize> {
    let mut offs: Vec<usize> = s.char_indices().map(|(b, _)| b).collect();
    offs.push(s.len());
    offs
}

fn slice_chars<'a>(s: &'a str, offs: &[usize], start: usize, end: usize) -> &'a str {
    let total = offs.len().saturating_sub(1);
    let s_idx = start.min(total);
    let e_idx = end.min(total).max(s_idx);
    &s[offs[s_idx]..offs[e_idx]]
}

/// Computes the per-document character ceiling for a parallel extract batch (`<= 16,000` total, `8,000` max, `2,500` floor).
pub fn compute_batch_extract_window_budget(request_count: usize) -> usize {
    let n = request_count.max(1);
    (16000 / n).clamp(2500, 8000)
}

/// Extracts compact document lead and peak BM25 passage snippets for `score_extract_relevance`.
pub fn select_bm25_judge_snippets(
    markdown: &str,
    focus_query: Option<&str>,
    lead_max: usize,
    window_max: usize,
) -> Bm25JudgeSnippets {
    let norm = collapse_whitespace(markdown);
    if norm.is_empty() {
        return Bm25JudgeSnippets {
            lead: String::new(),
            matched_window: String::new(),
        };
    }
    let offs = char_offsets(&norm);
    let total_chars = offs.len().saturating_sub(1);
    let lead = slice_chars(&norm, &offs, 0, lead_max).trim().to_string();
    if total_chars <= lead_max + window_max {
        return Bm25JudgeSnippets {
            lead,
            matched_window: slice_chars(&norm, &offs, 0, window_max).trim().to_string(),
        };
    }

    let q_terms = focus_query
        .map(str::trim)
        .filter(|q| !q.is_empty())
        .map(unique_ordered_terms)
        .unwrap_or_default();
    if q_terms.is_empty() {
        return Bm25JudgeSnippets {
            lead,
            matched_window: slice_chars(&norm, &offs, lead_max, lead_max + window_max)
                .trim()
                .to_string(),
        };
    }
    let q_set: HashSet<&str> = q_terms.iter().map(String::as_str).collect();

    let stride = ((window_max as f64 * 0.4).floor() as usize).max(160);
    struct Chunk {
        start: usize,
        end: usize,
        tf: HashMap<String, usize>,
        len: usize,
    }
    let mut chunks = Vec::new();
    let mut s = 0usize;
    while s < total_chars {
        let e = (s + window_max).min(total_chars);
        let slice_terms = extract_unigrams_and_bigrams(slice_chars(&norm, &offs, s, e));
        let len = slice_terms.len().max(1);
        let mut tf = HashMap::new();
        for t in slice_terms {
            if q_set.contains(t.as_str()) {
                *tf.entry(t).or_insert(0) += 1;
            }
        }
        chunks.push(Chunk {
            start: s,
            end: e,
            tf,
            len,
        });
        if e >= total_chars {
            break;
        }
        s += stride;
    }

    let n_docs = chunks.len() as f64;
    let avg_dl = chunks.iter().map(|c| c.len as f64).sum::<f64>() / n_docs.max(1.0);
    let mut df: HashMap<&str, f64> = HashMap::new();
    for qt in &q_terms {
        let count = chunks
            .iter()
            .filter(|c| c.tf.get(qt).copied().unwrap_or(0) > 0)
            .count();
        df.insert(qt.as_str(), count as f64);
    }

    let k1 = 1.5f64;
    let b = 0.75f64;
    let mut best_idx = 0usize;
    let mut best_score = -1.0f64;
    for (idx, c) in chunks.iter().enumerate() {
        let mut score = 0.0f64;
        for qt in &q_terms {
            let f = c.tf.get(qt).copied().unwrap_or(0) as f64;
            if f == 0.0 {
                continue;
            }
            let nq = df.get(qt.as_str()).copied().unwrap_or(0.0);
            let idf = (1.0 + (n_docs - nq + 0.5) / (nq + 0.5)).ln();
            let boost = if qt.contains('_') { 1.35 } else { 1.0 };
            score += boost
                * idf
                * ((f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * (c.len as f64 / avg_dl))));
        }
        if score > best_score {
            best_score = score;
            best_idx = idx;
        }
    }

    let matched_window = if let Some(winner) = chunks.get(best_idx).filter(|_| best_score > 0.0) {
        slice_chars(&norm, &offs, winner.start, winner.end)
            .trim()
            .to_string()
    } else {
        slice_chars(&norm, &offs, lead_max, lead_max + window_max)
            .trim()
            .to_string()
    };

    Bm25JudgeSnippets {
        lead,
        matched_window,
    }
}

/// Retains document lead context and slides a unigram+bigram BM25 window over oversized markdown,
/// unlocking two disjoint windows only when `max_chars >= 4500`, the document is `>= 1.8x` budget,
/// and a distant window outside single-window reach either covers missing query terms
/// (`>= 0.30 * best_score`) or clears the secondary-peak bar (`0.58` default, `0.45` on `Hard`).
pub fn select_bm25_window(
    markdown: &str,
    focus_query: Option<&str>,
    max_chars: usize,
    difficulty: PerceivedDifficulty,
) -> Bm25WindowSelection {
    select_bm25_window_with_override(markdown, focus_query, max_chars, difficulty, None)
}

pub fn select_bm25_window_with_override(
    markdown: &str,
    focus_query: Option<&str>,
    max_chars: usize,
    difficulty: PerceivedDifficulty,
    secondary_peak_ratio_override: Option<f64>,
) -> Bm25WindowSelection {
    let offs = char_offsets(markdown);
    let total_chars = offs.len().saturating_sub(1);
    if total_chars <= max_chars {
        return Bm25WindowSelection {
            content: markdown.to_string(),
            windowed: false,
            range: None,
        };
    }

    let q_clean = focus_query.map(str::trim).unwrap_or("");
    if q_clean.is_empty() {
        return Bm25WindowSelection {
            content: slice_chars(markdown, &offs, 0, max_chars).to_string(),
            windowed: true,
            range: Some((0, max_chars)),
        };
    }

    let q_terms = unique_ordered_terms(q_clean);
    if q_terms.is_empty() {
        return Bm25WindowSelection {
            content: slice_chars(markdown, &offs, 0, max_chars).to_string(),
            windowed: true,
            range: Some((0, max_chars)),
        };
    }
    let q_set: HashSet<&str> = q_terms.iter().map(String::as_str).collect();

    let lead_chars = ((max_chars as f64 * 0.16).floor() as usize).min(1200);
    let single_body_budget = max_chars.saturating_sub(lead_chars + 60).max(800);
    let dual_body_budget = max_chars.saturating_sub(lead_chars + 120).max(800);
    let eligible_for_dual = max_chars >= 4500 && (total_chars as f64) >= (max_chars as f64) * 1.8;
    let win_size = if eligible_for_dual {
        (dual_body_budget as f64 * 0.56).floor() as usize
    } else {
        single_body_budget
    };
    let secondary_win_size = if eligible_for_dual {
        dual_body_budget.saturating_sub(win_size).max(600)
    } else {
        0
    };
    let stride = ((win_size as f64 * 0.25).floor() as usize).max(400);

    struct Win {
        start: usize,
        end: usize,
        tf: HashMap<String, usize>,
        len: usize,
    }
    let mut windows = Vec::new();
    let mut s = (lead_chars as f64 * 0.6).floor() as usize;
    while s < total_chars {
        let e = (s + win_size).min(total_chars);
        let slice_terms = extract_unigrams_and_bigrams(slice_chars(markdown, &offs, s, e));
        let len = slice_terms.len().max(1);
        let mut tf = HashMap::new();
        for t in slice_terms {
            if q_set.contains(t.as_str()) {
                *tf.entry(t).or_insert(0) += 1;
            }
        }
        windows.push(Win {
            start: s,
            end: e,
            tf,
            len,
        });
        if e >= total_chars {
            break;
        }
        s += stride;
    }

    if windows.is_empty() {
        return Bm25WindowSelection {
            content: slice_chars(markdown, &offs, 0, max_chars).to_string(),
            windowed: true,
            range: Some((0, max_chars)),
        };
    }

    let n_docs = windows.len() as f64;
    let avg_dl = windows.iter().map(|w| w.len as f64).sum::<f64>() / n_docs;
    let mut df: HashMap<&str, f64> = HashMap::new();
    for qt in &q_terms {
        let count = windows
            .iter()
            .filter(|w| w.tf.get(qt).copied().unwrap_or(0) > 0)
            .count();
        df.insert(qt.as_str(), count as f64);
    }

    let k1 = 1.5f64;
    let b = 0.75f64;
    let mut win_scores = Vec::with_capacity(windows.len());
    let mut best_idx = 0usize;
    let mut best_score = -1.0f64;
    for (idx, w) in windows.iter().enumerate() {
        let mut score = 0.0f64;
        for qt in &q_terms {
            let f = w.tf.get(qt).copied().unwrap_or(0) as f64;
            if f == 0.0 {
                continue;
            }
            let nq = df.get(qt.as_str()).copied().unwrap_or(0.0);
            let idf = (1.0 + (n_docs - nq + 0.5) / (nq + 0.5)).ln();
            let boost = if qt.contains('_') { 1.35 } else { 1.0 };
            score += boost
                * idf
                * ((f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * (w.len as f64 / avg_dl))));
        }
        win_scores.push(score);
        if score > best_score {
            best_score = score;
            best_idx = idx;
        }
    }

    let winner = &windows[best_idx];
    if best_score <= 0.0 || winner.start <= lead_chars {
        return Bm25WindowSelection {
            content: slice_chars(markdown, &offs, 0, max_chars).to_string(),
            windowed: true,
            range: Some((0, max_chars)),
        };
    }

    let lead = slice_chars(markdown, &offs, 0, lead_chars).trim_end();
    let mut single_start = winner.start;

    if eligible_for_dual && secondary_win_size >= 600 {
        let mut covered_terms: HashSet<String> = extract_unigrams_and_bigrams(lead)
            .into_iter()
            .filter(|t| q_set.contains(t.as_str()))
            .collect();
        for qt in &q_terms {
            if winner.tf.get(qt).copied().unwrap_or(0) > 0 {
                covered_terms.insert(qt.clone());
            }
        }

        let peak_ratio = if difficulty == PerceivedDifficulty::Hard {
            0.45
        } else {
            secondary_peak_ratio_override.unwrap_or(0.58)
        };
        let mut best_comp_idx: Option<usize> = None;
        let mut best_comp_score = 0.0f64;
        let mut best_peak_idx: Option<usize> = None;
        let mut best_peak_score = 0.0f64;
        let mut best_reachable_comp_start = winner.start;
        let mut best_reachable_comp_score = 0.0f64;

        for (i, cand) in windows.iter().enumerate() {
            if i == best_idx || cand.start <= lead_chars {
                continue;
            }
            let sc = win_scores.get(i).copied().unwrap_or(0.0);
            if sc <= 0.0 {
                continue;
            }

            let has_uncovered = q_terms
                .iter()
                .any(|qt| !covered_terms.contains(qt) && cand.tf.get(qt).copied().unwrap_or(0) > 0);
            let combined_start = winner.start.min(cand.start);
            let combined_end = winner.end.max(cand.end);

            if combined_end.saturating_sub(combined_start) <= single_body_budget {
                if has_uncovered && sc >= best_score * 0.30 && sc > best_reachable_comp_score {
                    best_reachable_comp_score = sc;
                    best_reachable_comp_start = combined_start;
                }
                continue;
            }

            let disjoint =
                cand.start >= winner.end + 400 || cand.end <= winner.start.saturating_sub(400);
            if !disjoint {
                continue;
            }

            if has_uncovered && sc >= best_score * 0.30 && sc > best_comp_score {
                best_comp_score = sc;
                best_comp_idx = Some(i);
            }
            if sc >= best_score * peak_ratio && sc > best_peak_score {
                best_peak_score = sc;
                best_peak_idx = Some(i);
            }
        }

        if let Some(s_idx) = best_comp_idx.or(best_peak_idx) {
            let runner_up = &windows[s_idx];
            let q_unigrams: HashSet<&str> = q_terms
                .iter()
                .map(String::as_str)
                .filter(|t| !t.contains('_'))
                .collect();
            let trimmed_runner =
                if runner_up.end.saturating_sub(runner_up.start) <= secondary_win_size {
                    (runner_up.start, runner_up.end)
                } else {
                    let sub = slice_chars(markdown, &offs, runner_up.start, runner_up.end);
                    let mut cur_w = String::new();
                    let mut cur_start = 0usize;
                    let mut first_rel = 0usize;
                    for (c_idx, ch) in sub.chars().enumerate() {
                        if ch.is_ascii_alphanumeric() {
                            if cur_w.is_empty() {
                                cur_start = c_idx;
                            }
                            cur_w.push(ch.to_ascii_lowercase());
                        } else {
                            if cur_w.len() >= 2 && q_unigrams.contains(cur_w.as_str()) {
                                first_rel = cur_start;
                                cur_w.clear();
                                break;
                            }
                            cur_w.clear();
                        }
                    }
                    if first_rel == 0 && cur_w.len() >= 2 && q_unigrams.contains(cur_w.as_str()) {
                        first_rel = cur_start;
                    }
                    let pad = (secondary_win_size as f64 * 0.25).floor() as usize;
                    let ideal = runner_up.start + first_rel.saturating_sub(pad);
                    let max_s = runner_up.end.saturating_sub(secondary_win_size);
                    let cs = ideal.clamp(runner_up.start, max_s);
                    (cs, (cs + secondary_win_size).min(total_chars))
                };
            let (first_win, second_win) = if winner.start < trimmed_runner.0 {
                ((winner.start, winner.end), trimmed_runner)
            } else {
                (trimmed_runner, (winner.start, winner.end))
            };
            let dual = format!(
                "{lead}\n\n...[window #{}:{}]...\n\n{}\n\n...[window #{}:{}]...\n\n{}",
                first_win.0,
                first_win.1,
                slice_chars(markdown, &offs, first_win.0, first_win.1).trim(),
                second_win.0,
                second_win.1,
                slice_chars(markdown, &offs, second_win.0, second_win.1).trim()
            );
            let dual_offs = char_offsets(&dual);
            return Bm25WindowSelection {
                content: slice_chars(&dual, &dual_offs, 0, max_chars).to_string(),
                windowed: true,
                range: Some((first_win.0, second_win.1)),
            };
        }

        single_start = best_reachable_comp_start;
    }

    let single_end = (single_start + single_body_budget).min(total_chars);
    let body = slice_chars(markdown, &offs, single_start, single_end).trim();
    let combined = format!("{lead}\n\n...[window #{single_start}:{single_end}]...\n\n{body}");
    let comb_offs = char_offsets(&combined);
    Bm25WindowSelection {
        content: slice_chars(&combined, &comb_offs, 0, max_chars).to_string(),
        windowed: true,
        range: Some((single_start, single_end)),
    }
}
