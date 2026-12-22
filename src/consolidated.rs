//! The canonical Reflex Search search state and candidate spans.
//!
//! ```text
//! title: fanout_summary | text: Intent: ...
//! Difficulty: ...
//! Progress: ...
//! Sub-queries (n): ...
//! Fused returns (N total):
//! [#rank] short-url | title — snippet
//! [knowledge] title (attribution: ...; as_of: ...) — description
//! ```
//!
//! The state is assembled from independently tokenised pieces (header, then one piece per
//! candidate that starts with its newline), so a candidate's token ids never depend on its
//! neighbours and its span is exact. The limit is 4,096 tokens and nothing is cut: a state that
//! does not fit is an error for the caller to handle.

use crate::s1_engine::{BlockLayout, S1Engine};

/// Token limit for the consolidated search state.
pub const CONSOLIDATED_MAX_TOKENS: usize = 4096;

pub const CONSOLIDATED_DOC_KIND: &str = "fanout_summary";

pub fn canonical_space(text: &str) -> String {
    let mut result = String::with_capacity(text.len());
    let mut quote = None;
    let mut leading = true;
    let mut pending = false;
    let mut escaped = false;
    for c in text.chars() {
        if c == ' ' && quote.is_none() && !leading {
            pending = true;
            continue;
        }
        if pending && c != '\n' && c != '\r' {
            result.push(' ');
        }
        pending = false;
        if !escaped && matches!(c, '"' | '`') {
            if quote == Some(c) {
                quote = None;
            } else if quote.is_none() {
                quote = Some(c);
            }
        }
        escaped = !escaped && c == '\\';
        leading = c == '\n' || (leading && matches!(c, ' ' | '\t'));
        result.push(c);
    }
    result
}

/// One Gate-2 candidate as the consolidated state sees it.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ConsCandidate {
    /// `w_{i}` / `k_{i}`, the id Gate-2 uses.
    pub id: String,
    pub is_web: bool,
    /// Full URL (web) or `k:{title}|{as_of}` (knowledge); matches the output evidence key.
    pub key: String,
    /// The candidate's line in the consolidated state.
    pub line: String,
    /// Whether today's Gate-2 asks the worth-reading question for it (first six web candidates).
    pub finalist: bool,
    pub rrf_score: f64,
    pub native_rank: usize,
    pub branch_count: usize,
    pub matched: Vec<usize>,
    pub primary: String,
}

/// Exact fused state used by Reflex Search inference and calibration.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct Gate2Context {
    pub candidates: Vec<ConsCandidate>,
    /// Today's summary state text (`Intent: ... Top fused returns (N total): ...`).
    pub summary_text: String,
}

/// `[knowledge] title (attribution: a, b; as_of: date) — description`: kind marker, attribution
/// and as-of date are always present.
pub fn knowledge_line(
    title: &str,
    attribution: &str,
    as_of: Option<&str>,
    description: &str,
) -> String {
    format!(
        "[knowledge] {title} (attribution: {attribution}; as_of: {}) — {description}",
        as_of
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("unspecified")
    )
    .trim()
    .to_string()
}

/// The consolidated header: today's summary header up to its return list, then the count line.
pub fn header_text(summary_text: &str, n_candidates: usize) -> String {
    let body = summary_text
        .split_once("\nTop fused returns (")
        .map_or(summary_text, |(h, _)| h);
    format!("{body}\nFused returns ({n_candidates} total):")
}

/// Token-level view of one consolidated state.
#[derive(Clone, Debug)]
pub struct ConsTokens {
    pub ids: Vec<u32>,
    /// Content tokens: everything except `<bos>`, `<eos>` and the `title: ... | text: ` prefix.
    pub content_mask: Vec<bool>,
    /// Token range `[start, end)` of the header's content tokens.
    pub header_span: (usize, usize),
    /// Token range per candidate, indexed by candidate (not by position in the text).
    pub spans: Vec<(usize, usize)>,
    /// Block attention: header (with `<bos>` and the prefix) shared; one block per candidate;
    /// `<eos>` alone in a last block.
    pub blocks: BlockLayout,
}

/// Builds the consolidated state for `lines` (one per candidate) in fused order.
/// Errors if the state would exceed `max_tokens`; nothing is ever cut.
pub fn build_tokens(
    engine: &S1Engine,
    header: &str,
    lines: &[&str],
    max_tokens: usize,
) -> Result<ConsTokens, String> {
    let prefix = format!("title: {CONSOLIDATED_DOC_KIND} | text: ");
    let prefix_chars = prefix.chars().count();
    let head_full = format!("{prefix}{header}");
    // Header piece: tokenised with its prefix, as every state is; `<eos>` dropped.
    let (mut ids, mut content_mask, _) = engine.tokenize_with_ends(prefix_chars, &head_full);
    ids.pop();
    content_mask.pop();
    let header_tokens = ids.len();
    let first_content = content_mask
        .iter()
        .position(|m| *m)
        .unwrap_or(header_tokens);
    let mut spans = Vec::with_capacity(lines.len());
    let mut positions: Vec<usize> = (0..header_tokens).collect();
    let mut blocks: Vec<Vec<usize>> = Vec::with_capacity(lines.len() + 1);
    for line in lines {
        let piece = format!("\n{line}");
        let piece_ids = engine.encode_piece(&piece);
        let start = ids.len();
        ids.extend_from_slice(&piece_ids);
        content_mask.extend(std::iter::repeat_n(true, piece_ids.len()));
        positions.extend(header_tokens..header_tokens + piece_ids.len());
        blocks.push((start..ids.len()).collect());
        spans.push((start, ids.len()));
    }
    let (_, eos) = engine.bos_eos();
    blocks.push(vec![ids.len()]);
    positions.push(header_tokens);
    ids.push(eos);
    content_mask.push(false);
    if ids.len() > max_tokens {
        return Err(format!(
            "consolidated state needs {} tokens, limit {max_tokens}",
            ids.len()
        ));
    }
    Ok(ConsTokens {
        ids,
        content_mask,
        header_span: (first_content, header_tokens),
        spans,
        blocks: BlockLayout {
            positions,
            header: (0..header_tokens).collect(),
            blocks,
        },
    })
}
