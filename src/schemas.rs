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

/// Search content mode (default highlights).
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

/// Content source for full-page retrieval.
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

/// Licensed-knowledge retrieval mode:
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

/// Settings for licensed answers and structured list cards.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct KnowledgeQuery {
    /// Standard answers (default), pro people/company lists, or off.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mode: Option<KnowledgeMode>,
    /// Rows per pro list, 1–25 (default 10). Ignored for other modes.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1, max = 25))]
    pub count: Option<u8>,
}

/// Structured people or company list returned by the knowledge provider.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct KnowledgeList {
    /// Matching records, with fields supplied by the provider.
    pub rows: Vec<serde_json::Map<String, serde_json::Value>>,
    /// Matches before truncation.
    pub total_rows: u64,
    /// Whether the provider omitted records.
    pub truncated: bool,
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

/// Per-query search controls.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct FanoutSubQueryInput {
    /// One concise search query targeting a fact, source or entity.
    #[schemars(length(min = 1))]
    pub query: String,
    /// Optional recency window (`day`, `week`, `month`, `year`, or `YYYY-MM-DDtoYYYY-MM-DD`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub freshness: Option<String>,
    /// Optional pagination offset (0–9, skipping `offset * count` results).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 0, max = 9))]
    pub offset: Option<u8>,
    /// Number of requested results. Default 5.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1, max = 100))]
    pub count: Option<u8>,
    /// Highlights (default), none for snippets, or full_page for page content.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extraction: Option<SearchExtractionMode>,
    /// Valid only when `extraction` is `"full_page"`: `"blend"`, `"cache"`, or `"fetch"`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extraction_source: Option<ExtractionSource>,
    /// Licensed answers (standard). For people or companies use pro, quote names and request one list per query.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub knowledge: Option<KnowledgeQuery>,
    /// Hybrid control: content-moderation filter (`off`, `moderate`, or `strict`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub safesearch: Option<SafesearchMode>,
    /// Hybrid control (used when `extraction` is `"full_page"`): crawl timeout in seconds (1–60).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1, max = 60))]
    pub crawl_timeout: Option<u8>,
    /// Hybrid control: domains to exclude (up to 500). Cannot be combined with inline `site:`.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(length(max = 500))]
    pub exclude_domains: Option<Vec<String>>,
}

/// Input schema for `you-search` (powered by `reflex-search`).
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FanoutSearchInput {
    #[serde(flatten)]
    pub search: FanoutSubQueryInput,
    /// Specific evidence this search should find in support of the broader objective. Include relevant constraints.
    #[schemars(length(min = 1))]
    pub intent: String,
}

/// Evidence from the upstream search response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum UnifiedEvidenceItem {
    /// Ranked web highlight evidence item.
    WebHighlight {
        /// Stable URL identity for matching this hit to a later extraction, not a citation number.
        source_id: String,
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
        /// Query that surfaced this URL.
        matched_query: String,
    },
    /// Ranked licensed knowledge evidence item.
    Knowledge {
        /// Optional licensed knowledge record subtype.
        #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
        knowledge_type: Option<String>,
        /// Structured records on pro people and company cards.
        #[serde(skip_serializing_if = "Option::is_none")]
        data: Option<KnowledgeList>,
        /// Entity or topic title for the knowledge fact.
        title: String,
        /// Structured factual summary from the licensed knowledge source.
        description: String,
        /// Source attribution names for citation.
        attribution: Vec<String>,
        /// Optional effective date of the knowledge record.
        #[serde(skip_serializing_if = "Option::is_none")]
        as_of: Option<String>,
        /// Query that returned this record.
        matched_query: String,
    },
}

/// Output schema for `you-search`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct FanoutSearchOutput {
    /// Evidence requested by the caller.
    pub intent: String,
    /// Licensed knowledge and web sources in upstream order.
    pub evidence: Vec<UnifiedEvidenceItem>,
    /// Slug of the verified per-model or `(driver+harness)` adapter applied on this call, when active.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter_applied: Option<String>,
    /// True when the supplied `rxa1.*` adapter token had a rotated `kid` or `encoder_fingerprint` and fell back to universal base heads.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter_stale: Option<bool>,
    /// Non-fatal validation and passage selection warnings.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub warnings: Option<Vec<String>>,
    /// Recovery instructions for empty results.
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
#[serde(deny_unknown_fields)]
pub struct FanoutExtractRequestItem {
    /// Public http or https webpage or PDF URL to extract.
    pub url: String,
    /// Specific fact, claim, table, or quote sought inside this document.
    #[schemars(length(min = 2))]
    pub document_intent: String,
    /// Output formats: ["markdown"] (default), ["html"], or ["markdown", "html"].
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(length(min = 1, max = 2), extend("uniqueItems" = true))]
    pub formats: Option<Vec<ExtractFormat>>,
    /// "blend" (default) uses cached content and crawls on a miss. "cache" reads cached content only.
    /// Use "fetch" when you need to verify the page's current state (e.g., price or availability)
    /// or suspect the cached content is stale. It requests a fresh copy.
    #[schemars(extend("default" = "blend"))]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extraction_source: Option<ExtractionSource>,
    /// Optional crawl timeout in seconds (2–100; default 25).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 2, max = 100))]
    pub timeout: Option<u8>,
    /// PDF parsing effort: "lite" or "standard" (default).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parse_effort: Option<ParseEffort>,
}

/// Input schema for `you-extract` (powered by `reflex-search`).
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FanoutExtractInput {
    /// 1–6 public URLs to extract concurrently, each paired with its `document_intent`.
    #[schemars(length(min = 1, max = 6))]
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
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Stable URL identity of the extracted source; absent on failure.
    pub source_id: Option<String>,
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
    /// True when the score clears the applicable model, caller and page threshold. Verify the passage itself.
    pub meets_intent: bool,
    /// Selected markdown passages centered on the requested fact.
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
    /// Adapter resolution warnings, if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub warnings: Option<Vec<String>>,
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

/// State kind for supervised checkpoint calibration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema, Default)]
#[serde(rename_all = "snake_case")]
pub enum CalibrateDocKind {
    #[default]
    SearchHit,
    ExtractedDoc,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema, Default)]
#[serde(rename_all = "snake_case")]
pub enum CalibrateTarget {
    #[default]
    WorthReading,
    ExtractRelevance,
}

impl CalibrateTarget {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::WorthReading => "worth_reading",
            Self::ExtractRelevance => "extract_relevance",
        }
    }
}

/// Direct supervision for the consolidated checkpoint. No rollout inference.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CalibrateInput {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub caller_model: Option<String>,
    pub target: CalibrateTarget,
    pub cases: Vec<GroupedCalibrationCase>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema, Default)]
#[serde(rename_all = "snake_case")]
pub enum CalibrationSplit {
    #[default]
    Fit,
    Validation,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupedCalibrationCase {
    #[serde(default)]
    pub split: CalibrationSplit,
    pub doc_kind: CalibrateDocKind,
    pub text: String,
    pub outcome: bool,
    pub group_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weight: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct CalibrateOutput {
    pub schema_version: String,
    pub target: String,
    pub graduated: bool,
    pub encoder_fingerprint: String,
    pub kid: String,
    pub cases: usize,
    pub groups: usize,
    pub adapter_token: Option<String>,
    pub byte_length: Option<usize>,
    pub cv_report: Option<serde_json::Value>,
}
