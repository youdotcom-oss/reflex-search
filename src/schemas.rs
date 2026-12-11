use crate::adapter::{AdapterPolicyWire, CvCalibrationReport};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Search/read breadth tier: "easy" (1–2 sub-queries), "medium" (3–4 sub-queries), or "hard" (5–12 sub-queries).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema, Default)]
#[serde(rename_all = "lowercase")]
pub enum PerceivedDifficulty {
    Easy,
    #[default]
    Medium,
    Hard,
}

impl PerceivedDifficulty {
    pub fn max_subqueries(self) -> usize {
        match self {
            Self::Easy => 2,
            Self::Medium => 4,
            Self::Hard => 12,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Easy => "easy",
            Self::Medium => "medium",
            Self::Hard => "hard",
        }
    }
}

/// Hybrid control (round >= 2): "highlights" (default on round 1), "none" (plain snippets), or "full_page" (round >= 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema, Default)]
#[serde(rename_all = "snake_case")]
pub enum SearchExtractionMode {
    None,
    #[default]
    Highlights,
    FullPage,
}

impl SearchExtractionMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Highlights => "highlights",
            Self::FullPage => "full_page",
        }
    }
}

/// Content source: "blend" (default), "cache", or "fetch".
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum ExtractionSource {
    Cache,
    Fetch,
    Blend,
}

impl ExtractionSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cache => "cache",
            Self::Fetch => "fetch",
            Self::Blend => "blend",
        }
    }
}

/// Licensed-knowledge retrieval mode (caller control on round >= 2; round 1 always uses licensed knowledge):
/// `"standard"` (default, licensed-data answers), `"pro"` (adds structured people/companies lists), or `"off"`.
/// `"core"` is a deprecated alias for `"standard"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema, Default)]
#[serde(rename_all = "lowercase")]
pub enum KnowledgeMode {
    #[default]
    #[serde(alias = "core")]
    Standard,
    Pro,
    Off,
}

/// Hybrid control: content-moderation filter (`off`, `moderate`, or `strict`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum SafesearchMode {
    Off,
    Moderate,
    Strict,
}

impl SafesearchMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Moderate => "moderate",
            Self::Strict => "strict",
        }
    }
}

/// Per-sub-query schema for `you-search`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct FanoutSubQueryInput {
    /// Focused natural-language search phrase (<= 50 words and <= 400 characters after operator mapping). Inline `site:`, `lang:`, and `loc:` map automatically.
    pub query: String,
    /// Optional recency window (`day`, `week`, `month`, `year`, or `YYYY-MM-DDtoYYYY-MM-DD`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub freshness: Option<String>,
    /// Optional pagination offset (0–9, skipping `offset * count` results).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub offset: Option<u8>,
    /// Hybrid control: max results per section (default 10; capped at 20 on round 1, up to 50 on round >= 2).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub count: Option<u8>,
    /// Hybrid control (round >= 2): "highlights" (default on round 1), "none" (plain snippets), or "full_page" (round >= 2).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extraction: Option<SearchExtractionMode>,
    /// Hybrid control (round >= 2, valid only when `extraction` is `"full_page"`): `"blend"`, `"cache"`, or `"fetch"`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extraction_source: Option<ExtractionSource>,
    /// Licensed-knowledge mode (round >= 2; round 1 always uses licensed knowledge): `"standard"` (default, licensed-data answers), `"pro"` (adds structured people/companies lists), or `"off"`. `"core"` is a deprecated alias for `"standard"`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub knowledge: Option<KnowledgeMode>,
    /// Rows per people/companies list card when `knowledge` is `"pro"` (1–25, default 10). Ignored outside `"pro"` mode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub knowledge_count: Option<u8>,
    /// Hybrid control: content-moderation filter (`off`, `moderate`, or `strict`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub safesearch: Option<SafesearchMode>,
    /// Hybrid control (round >= 2, used when `extraction` is `"full_page"`): crawl timeout in seconds (1–60).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub crawl_timeout: Option<u8>,
    /// Hybrid control: domains to exclude (up to 500). Cannot be combined with inline `site:`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exclude_domains: Option<Vec<String>>,
}

/// Input schema for `you-search` (powered by `reflex-search`).
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct FanoutSearchInput {
    /// Exact question, claim, or multi-part research goal scored against returned evidence.
    pub intent: String,
    /// Optional search breadth for round >= 2: "easy" (1–2 sub-queries), "medium" (3–4 sub-queries), or "hard" (5–12 sub-queries). Omit on round 1 (Round 1 defaults to "medium", up to 4 parallel sub-queries).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub perceived_difficulty: Option<PerceivedDifficulty>,
    /// 1-based search round (`1` for initial discovery; `>= 2` unlocks Hybrid parameters and caller difficulty overrides).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub round: Option<u8>,
    /// Optional 1-based agent tool turn echoed with `next_turn` for stateless turn threading.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub turn: Option<u8>,
    /// Optional remaining agent tool turns when known by the caller or harness.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub turns_remaining: Option<u8>,
    /// Optional stateless prior-round query hash tokens echoed from earlier tool calls to skip exact duplicates.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seen_query_hashes: Option<Vec<String>>,
    /// Optional stateless canonical URLs echoed from earlier tool calls.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seen_extract_urls: Option<Vec<String>>,
    /// Optional round-wide domain exclusion list (e.g. prior round `suggested_exclude_domains`) applied to every sub-query without an inline `site:` filter.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exclude_domains: Option<Vec<String>>,
    /// Parallel sub-queries executed in one round (3–4 complementary facets recommended on round 1; on round >= 2: `easy` 1–2, `medium` 3–4, `hard` 5–12).
    pub sub_queries: Vec<FanoutSubQueryInput>,
}

/// Recommended next agent action: "answer" (synthesize from returned evidence), "read" (call `you-extract` on `recommended_extract_urls`), "revise" (issue refined follow-up `you-search`), or "stop" (state remaining evidence gap).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum NextStepHint {
    Answer,
    Read,
    Revise,
    Stop,
}

impl NextStepHint {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Answer => "answer",
            Self::Read => "read",
            Self::Revise => "revise",
            Self::Stop => "stop",
        }
    }
}

/// Unified ranked evidence item (`web_highlight` or `knowledge`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum UnifiedEvidenceItem {
    /// Ranked web highlight evidence item.
    WebHighlight {
        /// Canonical public URL of the web or news result.
        url: String,
        /// Normalized hostname of `url` without leading `www.`.
        domain: String,
        /// Document or article title.
        title: String,
        /// Query-focused passage highlights extracted from the page.
        highlights: String,
        /// Optional publication or crawl timestamp reported by the index.
        #[serde(skip_serializing_if = "Option::is_none")]
        page_age: Option<String>,
        /// Sub-query branch that surfaced this URL at highest rank.
        matched_query: String,
        /// Number of distinct parallel sub-query branches (>= 2) that independently returned this URL.
        #[serde(skip_serializing_if = "Option::is_none")]
        branch_hits: Option<usize>,
        /// Calibrated System 1 relevance score (`0..1`) against `intent`.
        relevance_score: f64,
        /// Calibrated probability (`0..1`) that full-page `you-extract` will yield additional payoff beyond highlights.
        #[serde(skip_serializing_if = "Option::is_none")]
        worth_reading_prob: Option<f64>,
    },
    /// Ranked licensed knowledge evidence item.
    Knowledge {
        /// Optional licensed knowledge record subtype.
        #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
        knowledge_type: Option<String>,
        /// Entity or topic title for the knowledge fact.
        title: String,
        /// Structured factual summary from the licensed knowledge source.
        description: String,
        /// Source attribution names for citation.
        attribution: Vec<String>,
        /// Optional effective date of the knowledge record.
        #[serde(skip_serializing_if = "Option::is_none")]
        as_of: Option<String>,
        /// Sub-query branch that matched this knowledge record.
        matched_query: String,
        /// Number of parallel sub-query branches (>= 2) that matched this record.
        #[serde(skip_serializing_if = "Option::is_none")]
        branch_hits: Option<usize>,
        /// Calibrated System 1 relevance score (`0..1`) against `intent`.
        relevance_score: f64,
    },
}

impl UnifiedEvidenceItem {
    pub fn relevance_score(&self) -> f64 {
        match self {
            Self::WebHighlight {
                relevance_score, ..
            } => *relevance_score,
            Self::Knowledge {
                relevance_score, ..
            } => *relevance_score,
        }
    }
}

/// Output schema for `you-search`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct FanoutSearchOutput {
    /// Echoed research intent scored by System 1.
    pub intent: String,
    /// 1-based search round executed on this call.
    pub round: u8,
    /// 1-based agent tool turn executed on this call.
    pub turn: u8,
    /// Next `round` value to pass into a follow-up `you-search` or `you-extract` call.
    pub next_round: u8,
    /// Next `turn` value to pass into the subsequent tool call.
    pub next_turn: u8,
    /// Updated stateless query-hash tokens; pass back in `seen_query_hashes` on subsequent calls to skip exact duplicates.
    pub seen_query_hashes: Vec<String>,
    /// Echoed canonical URLs already extracted earlier in the session; thread forward across calls.
    pub seen_extract_urls: Vec<String>,
    /// Effective breadth tier applied on this round.
    pub perceived_difficulty: PerceivedDifficulty,
    /// Recommended `perceived_difficulty` to pass if another `you-search` round (`round >= 2`) is needed.
    pub recommended_difficulty_next_round: PerceivedDifficulty,
    /// Calibrated System 1 estimate (`0..1`) of how completely `evidence` covers `intent`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub evidence_coverage_score: Option<f64>,
    /// Recommended next action (`answer`, `read`, `revise`, or `stop`).
    pub next_step: NextStepHint,
    /// Actionable explanation for `next_step`.
    pub next_step_reason: String,
    /// Top authoritative URLs ranked by counterfactual read utility for `you-extract` when `next_step` is `"read"`.
    pub recommended_extract_urls: Vec<String>,
    /// Non-mandatory domains already covered on this round; pass into `exclude_domains` on `round >= 2` to surface fresh sources.
    pub suggested_exclude_domains: Vec<String>,
    /// Deduplicated, relevance-ranked web highlights and licensed knowledge facts.
    pub evidence: Vec<UnifiedEvidenceItem>,
    /// Slug of the verified per-model or `(driver+harness)` adapter applied on this call, when active.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter_applied: Option<String>,
    /// True when the supplied `rxa1.*` adapter token had a rotated `kid` or `encoder_fingerprint` and fell back to universal base heads.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter_stale: Option<bool>,
    /// Non-fatal query normalization, duplicate-skip, or partial-branch survival warnings.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub validation_warnings: Option<Vec<String>>,
    /// Recovery instructions emitted when all parallel sub-queries returned zero evidence.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub zero_result_guidance: Option<String>,
}

/// Output format item: `"markdown"` or `"html"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum ExtractFormat {
    Markdown,
    Html,
}

impl ExtractFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Markdown => "markdown",
            Self::Html => "html",
        }
    }
}

/// PDF parsing effort: `"lite"` or `"standard"` (default).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum ParseEffort {
    Lite,
    Standard,
}

impl ParseEffort {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Lite => "lite",
            Self::Standard => "standard",
        }
    }
}

/// Per-URL request item for `you-extract`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct FanoutExtractRequestItem {
    /// Public http or https webpage or PDF URL to extract.
    pub url: String,
    /// Specific fact, claim, table, or quote sought inside this document.
    pub document_intent: String,
    /// Output formats: ["markdown"] (default), ["html"], or ["markdown", "html"].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub formats: Option<Vec<ExtractFormat>>,
    /// Content source: "blend" (default), "cache", or "fetch".
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extraction_source: Option<ExtractionSource>,
    /// Optional crawl timeout in seconds (2–100; default 25).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timeout: Option<u8>,
    /// PDF parsing effort: "lite" or "standard" (default).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parse_effort: Option<ParseEffort>,
}

/// Input schema for `you-extract` (powered by `reflex-search`).
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct FanoutExtractInput {
    /// Optional 1-based search/read round (`1` for direct Turn-1 canonical URL extraction; `>= 2` when reading URLs returned by `you-search`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub round: Option<u8>,
    /// Optional 1-based agent tool turn echoed with `next_turn` for stateless turn threading.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub turn: Option<u8>,
    /// Optional remaining agent tool turns when known by the caller or harness.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub turns_remaining: Option<u8>,
    /// Optional stateless prior-round query hash tokens threaded forward across calls.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seen_query_hashes: Option<Vec<String>>,
    /// Optional stateless canonical URLs from prior extract calls so multi-intent re-windows reuse cached pages.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seen_extract_urls: Option<Vec<String>>,
    /// Optional task difficulty hint ("easy", "medium" default, or "hard" to lower the distant secondary-table BM25 threshold on long filings).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub perceived_difficulty: Option<PerceivedDifficulty>,
    /// 1–6 public URLs to extract concurrently, each paired with its `document_intent`.
    pub requests: Vec<FanoutExtractRequestItem>,
}

/// Recovery action code (`"search_site_scoped"`): run `you-search` with `suggested_query`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ExtractHintAction {
    SearchSiteScoped,
}

/// Caller-visible site-scoped search recovery hint emitted on root/nav-shell or failed extracts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ExtractRecoveryHint {
    /// Recovery action code (`"search_site_scoped"`): run `you-search` with `suggested_query`.
    pub action: ExtractHintAction,
    /// Target domain to search with `site:<domain>`.
    pub domain: String,
    /// Ready-to-run `site:<domain> ...` sub-query for locating the target subpage via `you-search`.
    pub suggested_query: String,
}

/// Per-document output item for `you-extract`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct FanoutExtractedDocument {
    /// Resolved canonical URL of the extracted page or PDF.
    pub url: String,
    /// Echoed `document_intent` used to center the BM25 window and score relevance.
    pub document_intent: String,
    /// Extracted document title (empty when extraction failed).
    pub title: String,
    /// True when non-empty markdown or HTML content was retrieved.
    pub extracted: bool,
    /// Calibrated System 1 score (`0..1`) measuring how directly `markdown` satisfies `document_intent`.
    pub intent_match_score: f64,
    /// True when `intent_match_score` clears the quality bar (`0.42` subpages, `0.50` soft-404s, `0.65+` bare domain roots).
    pub meets_intent: bool,
    /// Intent-centered BM25 markdown window(s) bounded within the `<= 16,000`-char batch budget.
    pub markdown: String,
    /// Optional truncated HTML when `"html"` was requested in `formats`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub html: Option<String>,
    /// Error reason when `extracted` is `false` (e.g. HTTP error or SSRF block).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// Optional pre-fetch payoff probability (`0..1`) when available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub read_payoff_prob: Option<f64>,
    /// Optional `search_site_scoped` recovery hint emitted when a bare-root homepage, soft-404, or failed fetch did not meet `document_intent`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hint: Option<ExtractRecoveryHint>,
}

/// Output schema for `you-extract`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct FanoutExtractOutput {
    /// 1-based search/read round executed on this call.
    pub round: u8,
    /// 1-based agent tool turn executed on this call.
    pub turn: u8,
    /// Next `round` value to pass if a follow-up search or extract round is needed.
    pub next_round: u8,
    /// Next `turn` value to pass into the subsequent tool call.
    pub next_turn: u8,
    /// Echoed prior query-hash tokens for stateless cross-turn deduplication.
    pub seen_query_hashes: Vec<String>,
    /// Updated canonical extracted URLs; pass back on subsequent calls so multi-intent re-windows hit cached pages.
    pub seen_extract_urls: Vec<String>,
    /// Total URLs requested in this batch (`1..6`).
    pub documents_requested: usize,
    /// Count of extracted documents with `meets_intent === true`.
    pub documents_meeting_intent: usize,
    /// Slug of the verified per-model or `(driver+harness)` adapter applied on this call, when active.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter_applied: Option<String>,
    /// True when the supplied `rxa1.*` adapter token was stale and fell back to universal base heads.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter_stale: Option<bool>,
    /// Per-URL extracted windows, `intent_match_score`, `meets_intent`, and recovery `hint` items.
    pub results: Vec<FanoutExtractedDocument>,
}

/// System 1 state kind: `"search_hit"` (candidate URL + snippet), `"extracted_doc"` (extracted passage), or `"evidence_pack"` (task + context summary for `next_step_stop` / escalation calibration).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema, Default)]
#[serde(rename_all = "snake_case")]
pub enum CalibrateDocKind {
    #[default]
    SearchHit,
    ExtractedDoc,
    EvidencePack,
}

/// System 1 decision head to calibrate: `"worth_reading"` (full-page fetch utility), `"extract_relevance"` (extracted window acceptance), `"next_step_stop"` (synthesis/escalation stopping threshold), or `"set_shape"` (set-shaped intent detection: answer is an exhaustive set of items or their count).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema, Default)]
#[serde(rename_all = "snake_case")]
pub enum CalibrateTarget {
    #[default]
    WorthReading,
    ExtractRelevance,
    NextStepStop,
    SetShape,
}

impl CalibrateTarget {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::WorthReading => "worth_reading",
            Self::ExtractRelevance => "extract_relevance",
            Self::NextStepStop => "next_step_stop",
            Self::SetShape => "set_shape",
        }
    }
}

/// Single local outcome case supplied to `you-calibrate`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct CalibrateCaseInput {
    /// System 1 state kind: `"search_hit"` (candidate URL + snippet), `"extracted_doc"` (extracted passage), or `"evidence_pack"` (task + context summary for `next_step_stop` / escalation calibration).
    #[serde(default)]
    pub doc_kind: CalibrateDocKind,
    /// Compact state text (`4..4,000` chars, e.g. `Intent: ...\nSource: ...\nExcerpt: ...`). Zero raw text is stored server-side.
    pub text: String,
    /// Verified binary outcome (`true` when reading/escalating/stopping succeeded on the downstream check, `false` otherwise).
    pub outcome: bool,
    /// Optional importance weight (`0.1..5.0`, default `1.0`) for stratified or cost-weighted examples.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weight: Option<f64>,
    /// Optional task or rollout group identifier so correlated states from the same task stay in the same CV fold.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group_id: Option<String>,
}

/// Structured item kind for Option (B) canonical S1 state formatting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema, Default)]
#[serde(rename_all = "snake_case")]
pub enum CalibrateStructuredKind {
    #[default]
    SearchHit,
    ExtractedDoc,
    RoundSummary,
}

/// Structured canonical item supplied to `you-calibrate` (Option B — formatted into exact S1 state strings server-side).
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct CalibrateStructuredItemInput {
    /// Item kind: `"search_hit"` (`worth_reading`), `"extracted_doc"` (`extract_relevance`), or `"round_summary"` (`next_step_stop`).
    #[serde(default)]
    pub kind: CalibrateStructuredKind,
    /// Search or document intent string (`3..1,000` chars).
    pub intent: String,
    /// Sub-query string executed for `"search_hit"` items.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sub_query: Option<String>,
    /// Public URL of the search hit or extracted document.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    /// Document or search-result title.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// Search snippet text for `"search_hit"` items or top-hit summary for `"round_summary"` items.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub snippet: Option<String>,
    /// Extracted markdown window for `"extracted_doc"` items.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub markdown: Option<String>,
    /// 1-based native search rank for `"search_hit"` items (default `1`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub native_rank: Option<usize>,
    /// 1-based round index for `"round_summary"` items (default `1`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub round: Option<usize>,
    /// Verified binary outcome (`true` when reading/accepting/stopping paid off on the downstream grader).
    pub outcome: bool,
    /// Optional importance weight (`0.1..5.0`, default `1.0`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weight: Option<f64>,
}

/// Single `you-search` or `you-extract` tool call inside an Option (A) rollout trace.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct CalibrateRolloutToolCall {
    /// Tool name (`"you-search"` or `"you-extract"`).
    pub tool: String,
    /// Tool input arguments object (`intent`, `round`, `sub_queries`, `document_intent`, etc.).
    #[serde(default)]
    pub arguments: serde_json::Value,
    /// Tool structured output object (`evidence` for `you-search`, `results` for `you-extract`).
    #[serde(default)]
    pub result: serde_json::Value,
}

/// Completed evaluation rollout supplied to `you-calibrate` (Option A — automatic provenance credit assignment + joint 3-head & policy tuning).
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct CalibrateRolloutInput {
    /// Optional evaluation task identifier (used only for diagnostics; zero data persisted).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
    /// Whether the final rollout output passed your deterministic or blinded rubric grader.
    pub task_passed: bool,
    /// Total agent turns consumed during this rollout (`1..64`).
    pub turns_used: usize,
    /// Maximum turn cap configured on your harness (default `15`; used to detect turn-cap exhaustion).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_turns: Option<usize>,
    /// Public URLs cited in the agent's final answer (used for provenance-aware `worth_reading` / `extract_relevance` credit assignment).
    #[serde(default)]
    pub cited_urls: Vec<String>,
    /// Ordered `you-search` and `you-extract` tool calls recorded during this rollout.
    pub tool_calls: Vec<CalibrateRolloutToolCall>,
}

/// Input schema for stateless ZDR `you-calibrate`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct CalibrateInput {
    /// Target head when calibrating single-head `cases` (`"worth_reading"` default, `"extract_relevance"`, or `"next_step_stop"`). Ignored when `rollouts` or multi-kind `items` are supplied, which fit all observed heads jointly.
    #[serde(default)]
    pub target: CalibrateTarget,
    /// Optional built-in model slug (e.g. `"qwen4-max"`, `"qwen3.8-flash"`, `"mercury-3"`) or signed `rxa1.*` token (from `reflex://adapters/*` or Hugging Face) used as a residual warm-start prior (`5`-fold CV must beat `base_adapter` to graduate).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_adapter: Option<String>,
    /// Alias for `base_adapter` retained for backwards compatibility.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preset_base: Option<String>,
    /// Optional bounded runtime policy overrides packed alongside the calibrated `int8` head weights.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub policy_overrides: Option<AdapterPolicyWire>,
    /// Option (A): `10–150` graded development-split rollout traces (`{ task_passed, turns_used, max_turns?, cited_urls?, tool_calls }`) for automatic provenance credit assignment and joint 3-head + policy calibration.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rollouts: Vec<CalibrateRolloutInput>,
    /// Option (B): `1–300` pre-labeled structured items (`search_hit`, `extracted_doc`, `round_summary`) formatted into canonical S1 states server-side.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub items: Vec<CalibrateStructuredItemInput>,
    /// Optional pre-formatted local outcome cases (`<= 300` items; prefer `rollouts` or structured `items` to avoid state-template drift).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cases: Vec<CalibrateCaseInput>,
}

/// Output schema for stateless ZDR `you-calibrate`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct CalibrateOutput {
    /// True only when at least one calibrated head cleared 5-fold CV Brier (`<= -0.002`), overconfidence ECE (`<= 0.08`), and 95% Wilson (`>= 0.52`) gates over `base_adapter` (or universal `v0.4.6`).
    pub graduated: bool,
    /// Pinned System 1 checkpoint fingerprint bound into the HMAC signature (`"reflex-search-0.4.6:72c58bb0"`).
    pub encoder_fingerprint: String,
    /// Signing key identifier used for zero-state key rotation checks.
    pub kid: String,
    /// Primary out-of-fold proper-scoring and Wilson graduation metrics.
    pub cv_report: CvCalibrationReport,
    /// Human- and agent-readable summary explaining graduation pass/rejection, trajectory diagnostics, and the active OOD cosine floor.
    pub blind_spots_summary: String,
    /// Signed `< 4 KB` `int8`-packed `rxa1.*` token when `graduated === true` (`null` when rejected). Configure once in MCP client header `X-YDC-Adapter` (or `REFLEX_ADAPTER` env on `stdio`).
    pub adapter_token: Option<String>,
    /// Signed `rxa1.*` token of `base_adapter` returned when `graduated === false` and a valid `base_adapter` prior was supplied, so callers can safely retain the baseline model adapter.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fallback_adapter_token: Option<String>,
    /// UTF-8 byte length of `adapter_token` when graduated (`< 4,096` bytes for HTTP/2 HPACK dynamic table indexing).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub byte_length: Option<usize>,
}
