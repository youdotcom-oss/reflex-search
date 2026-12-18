//! Pooled black-box async & blocking runtime for `you-search`, `you-extract`, and `you-calibrate`.
//!
//! Layers warm HTTP connection pooling (`reqwest` + `rustls`), bounded System-1 CPU concurrency,
//! automatic 0-result quote-relaxation retries, cache-first extract fallbacks, `X-YDC-Usage`
//! billing aggregation, and payment-challenge (`HTTP 402`) propagation directly on top of the
//! Sans-I/O `plan`/`reduce` pipeline.

use crate::page_cache::PublicPageLru;
use crate::pipeline::{
    ExtractPlanOutcome, PlanContext, PruneTraceEvent, SearchPlanOutcome, ToolWireResponse,
    UpstreamExtractSlotResponse, UpstreamSearchBranchResponse, calibrate, extract_plan,
    extract_reduce_shared, search_plan, search_plan_needs_s1, search_reduce,
};
use crate::s1_engine::S1Engine;
use crate::s1_engine::{S1StageStats, reset_s1_stage_stats, take_s1_stage_stats};
use crate::tool_specs::{YOU_CALIBRATE_TOOL_NAME, YOU_EXTRACT_TOOL_NAME, YOU_SEARCH_TOOL_NAME};
use crate::usage::{merge_billed_usage, parse_billed_usage_header};
use crate::weights::{
    default_artifact_cache_dir, finalize_downloaded_artifact_part, plan_artifact_downloads,
    verify_artifact_dir,
};
use anyhow::{Context, Result, bail};
use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};
use tokio::io::AsyncWriteExt;
use tokio::sync::{OwnedSemaphorePermit, Semaphore, TryAcquireError};

pub const DEFAULT_SEARCH_API_URL: &str = "https://ydc-index.io/v1/search";
pub const DEFAULT_EXTRACT_API_URL: &str = "https://ydc-index.io/v1/extract";
pub const DEFAULT_CLIENT_INFO: &str =
    concat!("youdotcom-reflex-search/", env!("CARGO_PKG_VERSION"));
pub const DEFAULT_TIMEOUT_MS: u64 = 65_000;
pub const DEFAULT_S1_MAX_CONCURRENCY: usize = 4;
/// Default shared permit wait budget in milliseconds.
pub const DEFAULT_S1_ACQUIRE_TIMEOUT_MS: u64 = 120_000;

fn env_nonempty(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn env_truthy(name: &str) -> bool {
    std::env::var(name)
        .ok()
        .is_some_and(|v| v.trim() == "1" || v.trim().eq_ignore_ascii_case("true"))
}

/// Parses `REFLEX_S1_WORKERS` (must be `>= 1`). `Ok(default)` when unset; `Err` on an unparseable
/// or zero value so callers can reject or loudly report rather than silently defaulting.
pub fn parse_s1_workers(raw: Option<&str>) -> Result<usize, String> {
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        None => Ok(DEFAULT_S1_MAX_CONCURRENCY),
        Some(s) => {
            let n = s
                .parse::<usize>()
                .map_err(|_| format!("REFLEX_S1_WORKERS={s:?} is not a positive integer"))?;
            if n == 0 {
                Err("REFLEX_S1_WORKERS must be >= 1".to_string())
            } else {
                Ok(n)
            }
        }
    }
}

/// Parses `REFLEX_S1_ACQUIRE_TIMEOUT_MS` (milliseconds; `0` means no queueing). `Ok(default)`
/// when unset; `Err` on an unparseable value.
pub fn parse_s1_acquire_timeout_ms(raw: Option<&str>) -> Result<u64, String> {
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        None => Ok(DEFAULT_S1_ACQUIRE_TIMEOUT_MS),
        Some(s) => s.parse::<u64>().map_err(|_| {
            format!("REFLEX_S1_ACQUIRE_TIMEOUT_MS={s:?} is not a non-negative integer")
        }),
    }
}

/// Warnings for invalid S1 admission env settings (empty when valid/unset). `from_env` logs these
/// loudly; callers/tests can inspect them directly.
pub fn s1_env_warnings() -> Vec<String> {
    let mut w = Vec::new();
    if let Err(e) = parse_s1_workers(std::env::var("REFLEX_S1_WORKERS").ok().as_deref()) {
        w.push(e);
    }
    if let Err(e) = parse_s1_acquire_timeout_ms(
        std::env::var("REFLEX_S1_ACQUIRE_TIMEOUT_MS")
            .ok()
            .as_deref(),
    ) {
        w.push(e);
    }
    w
}

/// Handle-level configuration for [`ReflexRuntime`].
///
/// Every field has a sensible public default (`https://ydc-index.io/v1/search`,
/// `https://ydc-index.io/v1/extract`, `YDC_API_KEY` from env), while internal gateways
/// can configure VPC/NLB URLs once at startup or override per call.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct RuntimeConfig {
    /// Local directory containing `youdotcom/reflex-search` (`v0.5.0`) weights.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_dir: Option<PathBuf>,
    /// When `true`, skips loading `S1Engine` and serves deterministic RRF + heuristics.
    pub disable_s1: bool,
    /// Default upstream Search endpoint (`YDC_SEARCH_API_URL` or `https://ydc-index.io/v1/search`).
    pub search_url: String,
    /// Default upstream Extract endpoint (`YDC_EXTRACT_API_URL` or `https://ydc-index.io/v1/extract`).
    pub extract_url: String,
    /// Optional default You.com API key (`YDC_API_KEY`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub default_api_key: Option<String>,
    /// `X-Client-Info` telemetry tag sent on upstream requests.
    pub client_info: String,
    /// Per-request HTTP timeout in milliseconds (default `65_000`).
    pub timeout_ms: u64,
    /// Optional default signed `rxa1.*` adapter token (`REFLEX_ADAPTER`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub default_adapter_token: Option<String>,
    /// Optional default model/preset slug (`REFLEX_ADAPTER_PRESET`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub default_adapter_preset: Option<String>,
    /// Default Zero-Data-Retention flag (`REFLEX_ZDR=1` or `YDC_ZDR=1`).
    pub default_zdr_bypass: bool,
    /// Maximum admitted S1 compute stages (`REFLEX_S1_WORKERS`, default `4`).
    pub s1_max_concurrency: usize,
    /// Total permit wait budget before an explicit error (`REFLEX_S1_ACQUIRE_TIMEOUT_MS`,
    /// default `120_000`). The permit is held only around S1 compute, never
    /// across the upstream HTTP fan-out, so this governs contention for CPU work rather than network wait.
    pub s1_acquire_timeout_ms: u64,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self::from_env()
    }
}

impl RuntimeConfig {
    /// Builds [`RuntimeConfig`] from standard environment variables with public You.com defaults.
    pub fn from_env() -> Self {
        for w in s1_env_warnings() {
            eprintln!("[reflex-search] WARNING: {w}; using default");
        }
        let workers = parse_s1_workers(std::env::var("REFLEX_S1_WORKERS").ok().as_deref())
            .unwrap_or(DEFAULT_S1_MAX_CONCURRENCY);
        let acquire_timeout_ms = parse_s1_acquire_timeout_ms(
            std::env::var("REFLEX_S1_ACQUIRE_TIMEOUT_MS")
                .ok()
                .as_deref(),
        )
        .unwrap_or(DEFAULT_S1_ACQUIRE_TIMEOUT_MS);
        Self {
            model_dir: env_nonempty("S1_ARTIFACT_DIR").map(PathBuf::from),
            disable_s1: env_truthy("REFLEX_DISABLE_S1"),
            search_url: env_nonempty("YDC_SEARCH_API_URL")
                .unwrap_or_else(|| DEFAULT_SEARCH_API_URL.to_string()),
            extract_url: env_nonempty("YDC_EXTRACT_API_URL")
                .unwrap_or_else(|| DEFAULT_EXTRACT_API_URL.to_string()),
            default_api_key: env_nonempty("YDC_API_KEY"),
            client_info: env_nonempty("YDC_CLIENT_INFO")
                .unwrap_or_else(|| DEFAULT_CLIENT_INFO.to_string()),
            timeout_ms: DEFAULT_TIMEOUT_MS,
            default_adapter_token: env_nonempty("REFLEX_ADAPTER"),
            default_adapter_preset: env_nonempty("REFLEX_ADAPTER_PRESET"),
            default_zdr_bypass: env_truthy("REFLEX_ZDR") || env_truthy("YDC_ZDR"),
            s1_max_concurrency: workers,
            s1_acquire_timeout_ms: acquire_timeout_ms,
        }
    }
}

/// Partial mutable runtime defaults updatable via C-ABI `"configure"`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RuntimeDefaultsPatch {
    pub search_url: Option<String>,
    pub extract_url: Option<String>,
    pub default_api_key: Option<String>,
    pub client_info: Option<String>,
    pub timeout_ms: Option<u64>,
    pub default_adapter_token: Option<String>,
    pub default_adapter_preset: Option<String>,
    pub default_zdr_bypass: Option<bool>,
}

/// Progressive-disclosure per-call authentication.
///
/// Callers may omit `auth` entirely (uses `YDC_API_KEY`), pass a plain API-key string,
/// pass `{ "bearer": "..." }` (MCP OAuth), or pass `{ "api_key": "...", "headers": { ... } }`
/// (internal multi-tenant gateways).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ExecuteAuth {
    /// Shorthand API key string (`"ydc-..."`).
    ApiKey(String),
    /// Structured auth with optional `api_key`, OAuth `bearer` token, and/or passthrough `headers`.
    Detailed {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        api_key: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        bearer: Option<String>,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        headers: BTreeMap<String, String>,
    },
}

/// Optional per-call upstream endpoint overrides.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ExecuteEndpoints {
    /// Override upstream Search URL (e.g. `"http://index-nlb/v1/search"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub search_url: Option<String>,
    /// Override upstream Extract URL (e.g. `"http://index-nlb/v1/extract"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extract_url: Option<String>,
    /// Override per-request timeout in milliseconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timeout_ms: Option<u64>,
    /// Allow keyless/headerless upstream calls (e.g. unauthenticated VPC/localhost mesh).
    pub allow_unauthenticated: bool,
}

/// Optional per-call execution context, adapter selection, budget cap, and debug controls.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ExecuteContext {
    /// Trusted settings for every branch, separate from model arguments.
    pub search_overrides: crate::search::SearchOverrides,
    /// Active System-2 model slug (e.g. `"glm-5.4"`, `"qwen3.8-flash"`, or `"youdotcom/qwen3.8-flash"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub caller_model: Option<String>,
    /// Signed `rxa1.*` adapter token (`X-YDC-Adapter`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter_token: Option<String>,
    /// Explicit preset/model slug (`X-YDC-Adapter-Preset`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter_preset: Option<String>,
    /// Request-scoped `_meta["you/adapter"]` override.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub meta_adapter: Option<String>,
    /// Zero-Data-Retention mode (skips shared caches, S1 memos, and upstream `"knowledge"` fan-out).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub zdr_bypass: Option<bool>,
    /// Bypass the handle's in-process `PublicPageLru` while keeping `S1Engine` active (for multi-tenant pods).
    pub bypass_page_cache: bool,
    /// Hard upper bound on upstream `/v1/search` calls for this tool invocation (including 0-result retries).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_branches: Option<usize>,
    /// Host-tracked 1-based search round floor (`effective_round = max(args.round, host_round)`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub host_round: Option<u8>,
    /// When `true`, populates `telemetry.exchanges` with header-stripped upstream HTTP traces.
    pub debug_exchanges: bool,
}

/// Request payload for `you-search` (`ReflexRuntime::search` / C-ABI `"search"`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchRequest {
    /// Raw `you-search` arguments object (`intent`, `sub_queries`, `round`, ...).
    pub args: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auth: Option<ExecuteAuth>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoints: Option<ExecuteEndpoints>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context: Option<ExecuteContext>,
}

impl SearchRequest {
    pub fn new(args: Value) -> Self {
        Self {
            args,
            auth: None,
            endpoints: None,
            context: None,
        }
    }
}

/// Request payload for `you-extract` (`ReflexRuntime::extract` / C-ABI `"extract"`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtractRequest {
    /// Raw `you-extract` arguments object (`requests`, `round`, `turn`, ...).
    pub args: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auth: Option<ExecuteAuth>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoints: Option<ExecuteEndpoints>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context: Option<ExecuteContext>,
}

impl ExtractRequest {
    pub fn new(args: Value) -> Self {
        Self {
            args,
            auth: None,
            endpoints: None,
            context: None,
        }
    }
}

/// Unified router request (`ReflexRuntime::execute` / C-ABI `"execute"`) dispatching
/// `"you-search"`, `"you-extract"`, and `"you-calibrate"`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecuteRequest {
    /// Tool name (`"you-search"`, `"you-extract"`, or `"you-calibrate"`).
    pub tool: String,
    /// Raw tool-call arguments object.
    pub args: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auth: Option<ExecuteAuth>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoints: Option<ExecuteEndpoints>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context: Option<ExecuteContext>,
}

impl ExecuteRequest {
    pub fn new(tool: impl Into<String>, args: Value) -> Self {
        Self {
            tool: tool.into(),
            args,
            auth: None,
            endpoints: None,
            context: None,
        }
    }
}

/// Normalized citation record extracted from `you-search` or `you-extract` results.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CitationItem {
    /// `"web"`, `"knowledge"`, or `"extract"`.
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    pub title: String,
    pub snippet: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attribution: Vec<String>,
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub knowledge_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub page_age: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content_format: Option<String>,
}

/// Header-stripped upstream HTTP exchange recorded when `context.debug_exchanges == true`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DebugHttpExchange {
    /// `"search"` or `"extract"`.
    pub endpoint: String,
    pub request_body: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status_code: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_json: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_body: Option<String>,
    pub duration_ms: f64,
}

/// Structured upstream HTTP error details (including HTTP `402` payment challenges).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpstreamErrorDetail {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status_code: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub www_authenticate: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub upgrade_url: Option<String>,
    pub message: String,
}

/// Execution telemetry for gateway accounting, citations, and debug tracing.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ExecuteTelemetry {
    /// Total upstream `/v1/search` HTTP requests sent (including 0-result relaxed retries).
    pub searches_used: usize,
    /// Upstream `/v1/search` HTTP 2xx responses received.
    pub answered_searches: usize,
    /// `1` when at least one upstream `/v1/extract` call was issued, `0` otherwise.
    pub extract_calls: usize,
    /// Unique requested URL slots that executed an upstream `/v1/extract` HTTP 2xx fetch.
    pub extract_urls_used: usize,
    /// `true` when `context.max_branches == Some(0)` short-circuited execution.
    pub budget_exhausted: bool,
    /// Cumulative admission wait across encoder stages. Excludes network and execution.
    #[serde(default)]
    pub s1_queue_ms: u64,
    /// Reduction admission failed. Set only on errors, never on a successful fallback.
    pub s1_degraded_concurrency: bool,
    /// Plan admission failed before dispatch.
    #[serde(default)]
    pub s1_plan_admission_degraded: bool,
    /// Normalized citations emitted by this call.
    pub citations: Vec<CitationItem>,
    /// Structured Gate-1 / Gate-2 pruning trace events.
    pub prune_events: Vec<PruneTraceEvent>,
    /// Header-stripped HTTP exchanges (present only when `context.debug_exchanges == true`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exchanges: Option<Vec<DebugHttpExchange>>,
    /// Per-stage S1 compute timing + forward-pass accounting for the plan stage (present when S1 ran).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub s1_plan: Option<S1StagePerf>,
    /// Per-stage S1 compute timing + forward-pass accounting for the reduce stage (present when S1 ran).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub s1_reduce: Option<S1StagePerf>,
}

/// Wall-clock compute time and forward-pass/token accounting for one S1 stage (plan or reduce).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct S1StagePerf {
    /// Wall milliseconds spent in the stage's S1 compute (excludes permit wait and network).
    pub ms: u64,
    /// Forward-pass and token counts for the stage.
    #[serde(flatten)]
    pub stats: S1StageStats,
}

/// Unified black-box response returned by `search`, `extract`, `calibrate_tool`, and `execute`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecuteResponse {
    pub is_error: bool,
    pub content: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub structured_content: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub meta: Option<Map<String, Value>>,
    pub telemetry: ExecuteTelemetry,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub upstream_error: Option<UpstreamErrorDetail>,
}

impl ExecuteResponse {
    /// Converts into the compact MCP [`ToolWireResponse`].
    pub fn into_wire(self) -> ToolWireResponse {
        ToolWireResponse {
            is_error: self.is_error,
            content: self.content,
            structured_content: self.structured_content,
            meta: self.meta,
            prune_events: self.telemetry.prune_events,
        }
    }

    fn from_wire(
        wire: ToolWireResponse,
        mut telemetry: ExecuteTelemetry,
        upstream_error: Option<UpstreamErrorDetail>,
    ) -> Self {
        if telemetry.prune_events.is_empty() {
            telemetry.prune_events = wire.prune_events;
        }
        Self {
            is_error: wire.is_error,
            content: wire.content,
            structured_content: wire.structured_content,
            meta: wire.meta,
            telemetry,
            upstream_error,
        }
    }

    fn simple_error(
        message: impl Into<String>,
        upstream_error: Option<UpstreamErrorDetail>,
    ) -> Self {
        let msg = message.into();
        Self {
            is_error: true,
            content: vec![msg],
            structured_content: None,
            meta: None,
            telemetry: ExecuteTelemetry::default(),
            upstream_error,
        }
    }
}

/// Ensures all 10 `youdotcom/reflex-search` (`v0.5.0`) artifact files exist in `target_dir`
/// (or `~/.cache/youdotcom/reflex-search/v0.5.0`), streaming missing files from Hugging Face
/// and verifying exact SHA-256 digests before atomic rename.
pub async fn ensure_weights_in_dir(
    target_dir: Option<&Path>,
    hf_token: Option<&str>,
) -> Result<PathBuf> {
    let target = target_dir.map(PathBuf::from);
    let (dir, plans) = tokio::task::spawn_blocking(move || plan_artifact_downloads(target))
        .await
        .context("join model verification task")??;
    if plans.is_empty() {
        // The planner has just verified every file by digest.
        return Ok(dir);
    }

    tokio::fs::create_dir_all(&dir)
        .await
        .with_context(|| format!("create model cache dir {}", dir.display()))?;

    let token = hf_token
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .or_else(|| env_nonempty("HF_TOKEN"));

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(600))
        .build()
        .context("build Hugging Face download client")?;

    for item in plans {
        let mut req = client
            .get(&item.url)
            .header("User-Agent", DEFAULT_CLIENT_INFO);
        if let Some(ref t) = token {
            req = req.header("Authorization", format!("Bearer {t}"));
        }
        let mut resp = req
            .send()
            .await
            .with_context(|| format!("GET {}", item.url))?;
        if !resp.status().is_success() {
            bail!(
                "Hugging Face download failed for {} (HTTP {})",
                item.url,
                resp.status().as_u16()
            );
        }
        let mut file = tokio::fs::File::create(&item.part_path)
            .await
            .with_context(|| format!("create {}", item.part_path.display()))?;
        while let Some(chunk) = resp
            .chunk()
            .await
            .with_context(|| format!("read stream chunk for {}", item.name))?
        {
            file.write_all(&chunk).await?;
        }
        file.flush().await?;
        drop(file);
        finalize_downloaded_artifact_part(&item)?;
    }

    verify_artifact_dir(&dir)?;
    Ok(dir)
}

#[derive(Clone)]
struct MutableDefaults {
    search_url: String,
    extract_url: String,
    default_api_key: Option<String>,
    client_info: String,
    timeout_ms: u64,
    default_adapter_token: Option<String>,
    default_adapter_preset: Option<String>,
    default_zdr_bypass: bool,
}

/// Thread-safe, connection-pooled black-box runtime for `you-search`, `you-extract`, and `you-calibrate`.
#[derive(Clone)]
pub struct ReflexRuntime {
    defaults: Arc<RwLock<MutableDefaults>>,
    s1_engine: Option<Arc<S1Engine>>,
    /// Loaded artifact calibration, cached once so adapter policy is supplied to every stage
    /// independent of S1 admission (cheap `Arc` clone per call).
    artifact_cal: Option<Arc<Value>>,
    s1_semaphore: Arc<Semaphore>,
    s1_acquire_timeout_ms: u64,
    http_client: reqwest::Client,
    page_cache: Arc<Mutex<PublicPageLru>>,
}

impl ReflexRuntime {
    /// Constructs a [`ReflexRuntime`] from `config` and an optional pre-loaded `S1Engine`.
    pub fn with_engine(config: RuntimeConfig, s1_engine: Option<Arc<S1Engine>>) -> Result<Self> {
        let http_client = reqwest::Client::builder()
            .pool_idle_timeout(Duration::from_secs(90))
            .pool_max_idle_per_host(32)
            .tcp_keepalive(Duration::from_secs(30))
            .timeout(Duration::from_millis(config.timeout_ms.max(1_000)))
            .build()
            .context("build pooled reqwest client")?;
        let sem = Arc::new(Semaphore::new(config.s1_max_concurrency.max(1)));
        let artifact_cal = s1_engine
            .as_ref()
            .map(|e| Arc::new(e.artifact_calibration().clone()));
        let defaults = MutableDefaults {
            search_url: config.search_url,
            extract_url: config.extract_url,
            default_api_key: config.default_api_key,
            client_info: config.client_info,
            timeout_ms: config.timeout_ms.max(1_000),
            default_adapter_token: config.default_adapter_token,
            default_adapter_preset: config.default_adapter_preset,
            default_zdr_bypass: config.default_zdr_bypass,
        };
        Ok(Self {
            defaults: Arc::new(RwLock::new(defaults)),
            s1_engine,
            artifact_cal,
            s1_semaphore: sem,
            s1_acquire_timeout_ms: config.s1_acquire_timeout_ms,
            http_client,
            page_cache: Arc::new(Mutex::new(PublicPageLru::default())),
        })
    }

    /// Builds a [`ReflexRuntime`] from `config`, loading `S1Engine` from `config.model_dir`
    /// (or `~/.cache/youdotcom/reflex-search/v0.5.0`) when present on disk.
    pub fn new(config: RuntimeConfig) -> Result<Self> {
        let engine = if config.disable_s1 {
            None
        } else {
            let dir = config
                .model_dir
                .clone()
                .unwrap_or_else(default_artifact_cache_dir);
            Some(Arc::new(S1Engine::load(&dir)?))
        };
        Self::with_engine(config, engine)
    }

    /// Initialize one verified, prewarmed runtime before marking a server ready.
    ///
    /// This requires local weights and enabled S1. It never downloads or falls back to RRF.
    /// Call once per serving process and clone the result into request handlers. Clones share
    /// the encoder, admission permits, HTTP pool, page cache and defaults. Pass credentials and
    /// caller identity on the request, not through [`Self::configure`]. Drop the last clone
    /// after draining requests to release the model. There is no process-global model singleton.
    ///
    /// ```no_run
    /// use reflex_search::runtime::{ExecuteAuth, ExecuteContext, ExecuteRequest, ReflexRuntime, RuntimeConfig};
    /// # async fn serve(args: serde_json::Value, key: String, caller: String, zdr: bool) -> anyhow::Result<()> {
    /// // Startup: put this in the Rust server's shared application state.
    /// let mut config = RuntimeConfig::from_env();
    /// config.default_api_key = None;
    /// let app = ReflexRuntime::start_resident(config).await?;
    ///
    /// // Handler: take identity, credentials and privacy settings from the authenticated host.
    /// let runtime = app.clone();
    /// let mut request = ExecuteRequest::new("you-search", args);
    /// request.auth = Some(ExecuteAuth::ApiKey(key));
    /// request.context = Some(ExecuteContext {
    ///     caller_model: Some(caller),
    ///     zdr_bypass: zdr.then_some(true),
    ///     bypass_page_cache: true,
    ///     ..Default::default()
    /// });
    /// let response = runtime.execute(request).await;
    /// # Ok(()) }
    /// ```
    pub async fn start_resident(config: RuntimeConfig) -> Result<Self> {
        if config.disable_s1 {
            bail!("resident runtime requires S1");
        }
        tokio::task::spawn_blocking(move || {
            let runtime = Self::new(config)?;
            runtime
                .s1_engine()
                .context("missing resident S1 engine")?
                .warm_search();
            Ok(runtime)
        })
        .await
        .context("join resident runtime initialization")?
    }

    /// Builds a [`ReflexRuntime`] from standard environment variables (`YDC_API_KEY`, `S1_ARTIFACT_DIR`, etc.).
    pub fn from_env() -> Result<Self> {
        Self::new(RuntimeConfig::from_env())
    }

    /// Builds a [`ReflexRuntime`] from `config`, automatically downloading `youdotcom/reflex-search` (`v0.5.0`)
    /// weights from Hugging Face if not yet cached locally.
    pub async fn from_config_or_download(mut config: RuntimeConfig) -> Result<Self> {
        if !config.disable_s1 {
            let dir = ensure_weights_in_dir(config.model_dir.as_deref(), None).await?;
            config.model_dir = Some(dir);
        }
        let cfg_clone = config.clone();
        tokio::task::spawn_blocking(move || Self::new(cfg_clone))
            .await
            .context("join S1Engine::load task")?
    }

    /// Returns `true` when the in-process `S1Engine` (`v0.5.0`) is loaded.
    pub fn has_s1_engine(&self) -> bool {
        self.s1_engine.is_some()
    }

    /// Returns a reference to the loaded `S1Engine`, if active.
    pub fn s1_engine(&self) -> Option<&Arc<S1Engine>> {
        self.s1_engine.as_ref()
    }

    /// Currently free S1 compute permits. Test-only hook for the admission invariant: while
    /// upstream requests are in flight, all permits must be free (permits are held only around
    /// encoder compute, never across the HTTP fan-out). Gated behind the `test-hooks` feature.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn s1_available_permits(&self) -> usize {
        self.s1_semaphore.available_permits()
    }

    /// Synchronously drains up to `n` S1 permits (test hook to simulate saturation). Hold the
    /// returned permits to force subsequent calls to queue. Gated behind `test-hooks`.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn test_drain_s1_permits(&self, n: usize) -> Vec<OwnedSemaphorePermit> {
        let mut out = Vec::new();
        for _ in 0..n {
            match self.s1_semaphore.clone().try_acquire_owned() {
                Ok(p) => out.push(p),
                Err(_) => break,
            }
        }
        out
    }

    /// Updates handle-level runtime defaults (`search_url`, `extract_url`, `default_api_key`, etc.) in place.
    pub fn configure(&self, patch: RuntimeDefaultsPatch) {
        let mut guard = self.defaults.write().expect("defaults write lock");
        if let Some(u) = patch.search_url.filter(|s| !s.trim().is_empty()) {
            guard.search_url = u.trim().to_string();
        }
        if let Some(u) = patch.extract_url.filter(|s| !s.trim().is_empty()) {
            guard.extract_url = u.trim().to_string();
        }
        if let Some(k) = patch.default_api_key {
            let trimmed = k.trim().to_string();
            guard.default_api_key = (!trimmed.is_empty()).then_some(trimmed);
        }
        if let Some(ci) = patch.client_info.filter(|s| !s.trim().is_empty()) {
            guard.client_info = ci.trim().to_string();
        }
        if let Some(ms) = patch.timeout_ms {
            guard.timeout_ms = ms.max(1_000);
        }
        if let Some(tok) = patch.default_adapter_token {
            let trimmed = tok.trim().to_string();
            guard.default_adapter_token = (!trimmed.is_empty()).then_some(trimmed);
        }
        if let Some(preset) = patch.default_adapter_preset {
            let trimmed = preset.trim().to_string();
            guard.default_adapter_preset = (!trimmed.is_empty()).then_some(trimmed);
        }
        if let Some(zdr) = patch.default_zdr_bypass {
            guard.default_zdr_bypass = zdr;
        }
    }

    fn snapshot_defaults(&self) -> MutableDefaults {
        self.defaults.read().expect("defaults read lock").clone()
    }

    /// Acquires an S1 *compute* permit against the call's **shared wait budget** (only time spent
    /// waiting for a permit is charged, summed across stages; network/compute time is never charged).
    /// A free permit is always taken immediately at zero cost — so a zero budget means "never wait",
    /// not "never use S1". Only privacy or explicit no-engine mode can opt out.
    /// The permit is held ONLY around a compute stage that runs the encoder, never across the HTTP
    /// fan-out. `s1_engine::sched` already bounds in-flight forward passes process-wide, so this
    /// semaphore is an admission/overload valve, not the CPU guard.
    async fn acquire_s1_compute_permit(
        &self,
        effective_zdr: bool,
        queued: &mut Duration,
    ) -> Result<Option<OwnedSemaphorePermit>, &'static str> {
        if effective_zdr || self.s1_engine.is_none() {
            return Ok(None);
        }
        // Always take a free permit first, regardless of remaining budget (zero cost).
        match self.s1_semaphore.clone().try_acquire_owned() {
            Ok(permit) => return Ok(Some(permit)),
            Err(TryAcquireError::Closed) => return Err("Reflex Search admission closed"),
            Err(TryAcquireError::NoPermits) => {}
        }
        // No free permit: wait up to the remaining budget, charging only time actually waited.
        let remaining = Duration::from_millis(self.s1_acquire_timeout_ms).saturating_sub(*queued);
        if remaining.is_zero() {
            return Err("Reflex Search admission timeout");
        }
        let t0 = Instant::now();
        let res = tokio::time::timeout(remaining, self.s1_semaphore.clone().acquire_owned()).await;
        *queued += t0.elapsed();
        match res {
            Ok(Ok(permit)) => Ok(Some(permit)),
            Ok(Err(_)) => Err("Reflex Search admission closed"),
            Err(_) => Err("Reflex Search admission timeout"),
        }
    }

    fn resolve_plan_context(
        &self,
        defaults: &MutableDefaults,
        ctx: Option<&ExecuteContext>,
    ) -> (PlanContext, bool, bool, bool) {
        let effective_zdr = ctx
            .and_then(|c| c.zdr_bypass)
            .unwrap_or(defaults.default_zdr_bypass)
            || env_truthy("REFLEX_ZDR")
            || env_truthy("YDC_ZDR");
        let bypass_page_cache = effective_zdr || ctx.is_some_and(|c| c.bypass_page_cache);
        let debug_exchanges = ctx.is_some_and(|c| c.debug_exchanges);
        let plan_ctx = PlanContext {
            search_overrides: ctx.map(|c| c.search_overrides.clone()).unwrap_or_default(),
            caller_model: ctx.and_then(|c| c.caller_model.clone()),
            adapter_token: ctx
                .and_then(|c| c.adapter_token.clone())
                .or_else(|| defaults.default_adapter_token.clone()),
            adapter_preset: ctx
                .and_then(|c| c.adapter_preset.clone())
                .or_else(|| defaults.default_adapter_preset.clone()),
            meta_adapter: ctx.and_then(|c| c.meta_adapter.clone()),
            zdr_bypass: effective_zdr,
            max_branches: ctx.and_then(|c| c.max_branches),
            host_round: ctx.and_then(|c| c.host_round),
            artifact_cal: self.artifact_cal.clone(),
        };
        (plan_ctx, effective_zdr, bypass_page_cache, debug_exchanges)
    }

    fn resolve_headers(
        &self,
        tool_label: &str,
        defaults: &MutableDefaults,
        auth: Option<&ExecuteAuth>,
        allow_unauthenticated: bool,
    ) -> std::result::Result<HeaderMap, String> {
        let mut map = HeaderMap::new();
        if let Ok(v) = HeaderValue::from_str(&defaults.client_info) {
            map.insert(HeaderName::from_static("x-client-info"), v);
        }
        map.insert(
            HeaderName::from_static("accept-encoding"),
            HeaderValue::from_static("identity"),
        );
        map.insert(
            HeaderName::from_static("content-type"),
            HeaderValue::from_static("application/json"),
        );

        let mut has_custom_headers = false;
        let mut explicit_api_key: Option<&str> = None;
        let mut explicit_bearer: Option<&str> = None;

        match auth {
            Some(ExecuteAuth::ApiKey(k)) => {
                if !k.trim().is_empty() {
                    explicit_api_key = Some(k.trim());
                }
            }
            Some(ExecuteAuth::Detailed {
                api_key,
                bearer,
                headers,
            }) => {
                if let Some(k) = api_key.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                    explicit_api_key = Some(k);
                }
                if let Some(b) = bearer.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                    explicit_bearer = Some(b);
                }
                for (hk, hv) in headers {
                    let hk_trim = hk.trim();
                    let hv_trim = hv.trim();
                    if hk_trim.is_empty()
                        || hv_trim.is_empty()
                        || hk_trim.to_ascii_lowercase().starts_with("x-search-")
                    {
                        continue;
                    }
                    if let (Ok(name), Ok(val)) = (
                        HeaderName::from_bytes(hk_trim.as_bytes()),
                        HeaderValue::from_str(hv_trim),
                    ) {
                        map.insert(name, val);
                        has_custom_headers = true;
                    }
                }
            }
            None => {}
        }

        if let Some(b) = explicit_bearer {
            let formatted = if b.starts_with("Bearer ") || b.starts_with("bearer ") {
                b.to_string()
            } else {
                format!("Bearer {b}")
            };
            let val = HeaderValue::from_str(&formatted)
                .map_err(|_| "Error: Invalid characters in bearer token.".to_string())?;
            map.insert(HeaderName::from_static("authorization"), val);
        } else if let Some(k) = explicit_api_key {
            let val = HeaderValue::from_str(k)
                .map_err(|_| "Error: Invalid characters in You.com API key.".to_string())?;
            map.insert(HeaderName::from_static("x-api-key"), val);
        } else if !map.contains_key("authorization") && !map.contains_key("x-api-key") {
            if let Some(ref def_key) = defaults.default_api_key {
                let val = HeaderValue::from_str(def_key)
                    .map_err(|_| "Error: Invalid characters in default YDC_API_KEY.".to_string())?;
                map.insert(HeaderName::from_static("x-api-key"), val);
            } else if !has_custom_headers && !allow_unauthenticated {
                return Err(format!(
                    "Error: Authentication required. {tool_label} requires a valid You.com API key."
                ));
            }
        }

        Ok(map)
    }

    /// Executes `you-search` end-to-end: Gate-1 preflight, parallel upstream `/v1/search` fan-out,
    /// budget-safe 0-result quote-relaxation retry, Gate-2 ranking, and telemetry collection.
    pub async fn search(&self, req: SearchRequest) -> ExecuteResponse {
        let defaults = self.snapshot_defaults();
        let allow_unauth = req
            .endpoints
            .as_ref()
            .is_some_and(|e| e.allow_unauthenticated);
        let headers = match self.resolve_headers(
            YOU_SEARCH_TOOL_NAME,
            &defaults,
            req.auth.as_ref(),
            allow_unauth,
        ) {
            Ok(h) => h,
            Err(msg) => return ExecuteResponse::simple_error(msg, None),
        };

        let search_url = req
            .endpoints
            .as_ref()
            .and_then(|e| e.search_url.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&defaults.search_url)
            .to_string();
        let timeout_ms = req
            .endpoints
            .as_ref()
            .and_then(|e| e.timeout_ms)
            .unwrap_or(defaults.timeout_ms)
            .max(1_000);

        let (mut plan_ctx, effective_zdr, _bypass_cache, debug_exchanges) =
            self.resolve_plan_context(&defaults, req.context.as_ref());
        if let Some(ExecuteAuth::Detailed { headers, .. }) = &req.auth
            && let Err(msg) = plan_ctx.search_overrides.apply_headers(headers)
        {
            return ExecuteResponse::simple_error(format!("Error: {msg}"), None);
        }
        let max_branches_cap = plan_ctx.max_branches;

        // One shared wait budget per call (only permit-wait time is charged, summed across stages);
        // permits held only around encoder compute, never across the HTTP fan-out. The Gate-1 plan
        // stage needs a permit only when it will actually run the encoder (well-formed within-budget
        // searches fast-path, zero passes). Calibration is supplied independent of admission.
        let mut queued = Duration::ZERO;
        let raw_args = req.args;
        let needs_plan_s1 = !effective_zdr
            && self.s1_engine.is_some()
            && search_plan_needs_s1(raw_args.clone(), plan_ctx.clone());
        let plan_permit = if needs_plan_s1 {
            match self
                .acquire_s1_compute_permit(effective_zdr, &mut queued)
                .await
            {
                Ok(permit) => permit,
                Err(reason) => {
                    let mut r = ExecuteResponse::simple_error(
                        format!("Error: {reason} during search planning."),
                        None,
                    );
                    r.telemetry.s1_plan_admission_degraded = true;
                    r.telemetry.s1_queue_ms = queued.as_millis() as u64;
                    return r;
                }
            }
        } else {
            None
        };
        let eng_for_plan = if plan_permit.is_some() {
            self.s1_engine.clone()
        } else {
            None
        };

        let plan_ctx_clone = plan_ctx.clone();
        let plan_perf_slot: Arc<Mutex<Option<S1StagePerf>>> = Arc::new(Mutex::new(None));
        let plan_perf_w = plan_perf_slot.clone();
        let plan_out = tokio::task::spawn_blocking(move || {
            let had_s1 = eng_for_plan.is_some();
            if had_s1 {
                reset_s1_stage_stats();
            }
            let t0 = Instant::now();
            let out = search_plan(eng_for_plan.as_deref(), raw_args, plan_ctx_clone);
            if had_s1 {
                *plan_perf_w.lock().expect("plan perf lock") = Some(S1StagePerf {
                    ms: t0.elapsed().as_millis() as u64,
                    stats: take_s1_stage_stats(),
                });
            }
            drop(plan_permit);
            out
        })
        .await;
        let s1_plan_perf = plan_perf_slot.lock().expect("plan perf lock").take();

        let state = match plan_out {
            Ok(SearchPlanOutcome::Ready { state }) => *state,
            Ok(SearchPlanOutcome::BudgetExhausted) => {
                let mut resp =
                    ExecuteResponse::simple_error("Error: Search budget exhausted.", None);
                resp.telemetry.budget_exhausted = true;

                return resp;
            }
            Ok(SearchPlanOutcome::Error { response }) => {
                let mut telemetry = ExecuteTelemetry {
                    s1_queue_ms: queued.as_millis() as u64,
                    ..ExecuteTelemetry::default()
                };
                if debug_exchanges {
                    telemetry.exchanges = Some(Vec::new());
                }
                return ExecuteResponse::from_wire(response, telemetry, None);
            }
            Err(e) => {
                return ExecuteResponse::simple_error(
                    format!("Error: search_plan worker panicked: {e}"),
                    None,
                );
            }
        };

        // Atomic retry budget so 0-result quote-relaxation retries NEVER overshoot `max_branches`.
        let planned_count = state.branches.len();
        let extra_retry_budget = Arc::new(AtomicUsize::new(
            max_branches_cap
                .map(|cap| cap.saturating_sub(planned_count))
                .unwrap_or(usize::MAX / 2),
        ));
        let answered_counter = Arc::new(AtomicUsize::new(0));
        let exchange_sink: Option<Arc<Mutex<Vec<DebugHttpExchange>>>> =
            debug_exchanges.then(|| Arc::new(Mutex::new(Vec::new())));
        let fatal_detail_slot: Arc<Mutex<Option<UpstreamErrorDetail>>> = Arc::new(Mutex::new(None));

        let mut tasks = Vec::with_capacity(planned_count);
        for branch in state.branches.clone() {
            let client = self.http_client.clone();
            let url = search_url.clone();
            let hdrs = headers.clone();
            let retry_budget = extra_retry_budget.clone();
            let answered = answered_counter.clone();
            let ex_sink = exchange_sink.clone();
            let fatal_slot = fatal_detail_slot.clone();

            tasks.push(tokio::spawn(async move {
                let mut primary_body = branch.primary_body;
                if effective_zdr && let Some(obj) = primary_body.as_object_mut() {
                    obj.remove("knowledge");
                }

                match send_search_post(
                    &client,
                    &url,
                    &hdrs,
                    &primary_body,
                    timeout_ms,
                    ex_sink.as_deref(),
                )
                .await
                {
                    Err(SearchPostErr::Fatal(detail)) => {
                        let msg = detail.message.clone();
                        let mut guard = fatal_slot.lock().expect("fatal_slot lock");
                        if guard.is_none() {
                            *guard = Some(detail);
                        }
                        UpstreamSearchBranchResponse {
                            branch_idx: branch.branch_idx,
                            executed_query: None,
                            used_relaxed_retry: false,
                            calls_made: 1,
                            data: Value::Null,
                            billed: None,
                            fatal_error: Some(msg),
                            recoverable_error: None,
                        }
                    }
                    Err(SearchPostErr::Recoverable(r)) => UpstreamSearchBranchResponse {
                        branch_idx: branch.branch_idx,
                        executed_query: None,
                        used_relaxed_retry: false,
                        calls_made: 1,
                        data: Value::Null,
                        billed: None,
                        fatal_error: None,
                        recoverable_error: Some(r),
                    },
                    Ok((first_data, b1)) => {
                        answered.fetch_add(1, Ordering::Relaxed);
                        let total_first = count_search_hits(&first_data);
                        if total_first == 0
                            && let Some(mut retry_body) = branch.relaxed_fallback_body
                            && claim_one_slot(&retry_budget)
                        {
                            if effective_zdr && let Some(obj) = retry_body.as_object_mut() {
                                obj.remove("knowledge");
                            }
                            if let Ok((second_data, b2)) = send_search_post(
                                &client,
                                &url,
                                &hdrs,
                                &retry_body,
                                timeout_ms,
                                ex_sink.as_deref(),
                            )
                            .await
                            {
                                answered.fetch_add(1, Ordering::Relaxed);
                                return UpstreamSearchBranchResponse {
                                    branch_idx: branch.branch_idx,
                                    executed_query: branch.relaxed_query,
                                    used_relaxed_retry: true,
                                    calls_made: 2,
                                    data: second_data,
                                    billed: merge_billed_usage(&[b1, b2]),
                                    fatal_error: None,
                                    recoverable_error: None,
                                };
                            }
                            return UpstreamSearchBranchResponse {
                                branch_idx: branch.branch_idx,
                                executed_query: Some(branch.normalized_query),
                                used_relaxed_retry: false,
                                calls_made: 2,
                                data: first_data,
                                billed: b1,
                                fatal_error: None,
                                recoverable_error: None,
                            };
                        }
                        UpstreamSearchBranchResponse {
                            branch_idx: branch.branch_idx,
                            executed_query: Some(branch.normalized_query),
                            used_relaxed_retry: false,
                            calls_made: 1,
                            data: first_data,
                            billed: b1,
                            fatal_error: None,
                            recoverable_error: None,
                        }
                    }
                }
            }));
        }

        let mut responses = Vec::with_capacity(tasks.len());
        for (i, task) in tasks.into_iter().enumerate() {
            match task.await {
                Ok(r) => responses.push(r),
                Err(e) => responses.push(UpstreamSearchBranchResponse {
                    branch_idx: i,
                    executed_query: None,
                    used_relaxed_retry: false,
                    calls_made: 1,
                    data: Value::Null,
                    billed: None,
                    fatal_error: None,
                    recoverable_error: Some(format!("search branch task panicked: {e}")),
                }),
            }
        }

        let searches_used: usize = responses.iter().map(|r| r.calls_made).sum();
        let answered_searches = answered_counter.load(Ordering::Relaxed);
        let reduce_permit = match self
            .acquire_s1_compute_permit(effective_zdr, &mut queued)
            .await
        {
            Ok(permit) => permit,
            Err(reason) => {
                let mut r = ExecuteResponse::simple_error(
                    format!("Error: {reason} during search reduction."),
                    None,
                );
                r.telemetry.s1_degraded_concurrency = true;
                r.telemetry.s1_queue_ms = queued.as_millis() as u64;
                r.telemetry.s1_plan = s1_plan_perf;
                r.telemetry.exchanges =
                    exchange_sink.map(|s| s.lock().expect("exchanges lock").clone());
                r.telemetry.searches_used = searches_used;
                r.telemetry.answered_searches = answered_searches;
                return r;
            }
        };
        let eng_for_reduce = if reduce_permit.is_some() {
            self.s1_engine.clone()
        } else {
            None
        };
        let reduce_perf_slot: Arc<Mutex<Option<S1StagePerf>>> = Arc::new(Mutex::new(None));
        let reduce_perf_w = reduce_perf_slot.clone();
        let reduced = tokio::task::spawn_blocking(move || {
            let had_s1 = eng_for_reduce.is_some();
            if had_s1 {
                reset_s1_stage_stats();
            }
            let t0 = Instant::now();
            let out = search_reduce(eng_for_reduce.as_deref(), state, &responses);
            if had_s1 {
                *reduce_perf_w.lock().expect("reduce perf lock") = Some(S1StagePerf {
                    ms: t0.elapsed().as_millis() as u64,
                    stats: take_s1_stage_stats(),
                });
            }
            drop(reduce_permit);
            out
        })
        .await;
        let s1_reduce_perf = reduce_perf_slot.lock().expect("reduce perf lock").take();

        let mut wire = match reduced {
            Ok(w) => w,
            Err(e) => {
                return ExecuteResponse::simple_error(
                    format!("Error: search_reduce worker panicked: {e}"),
                    None,
                );
            }
        };

        let citations = wire
            .structured_content
            .as_ref()
            .map(extract_search_citations)
            .unwrap_or_default();
        let exchanges = exchange_sink.map(|s| s.lock().expect("exchanges lock").clone());
        let fatal_detail = fatal_detail_slot.lock().expect("fatal_slot lock").take();

        let telemetry = ExecuteTelemetry {
            searches_used,
            answered_searches,
            extract_calls: 0,
            extract_urls_used: 0,
            budget_exhausted: false,
            s1_degraded_concurrency: false,
            s1_plan_admission_degraded: false,
            s1_queue_ms: queued.as_millis() as u64,
            citations,
            prune_events: Vec::new(),
            exchanges,
            s1_plan: s1_plan_perf.clone(),
            s1_reduce: s1_reduce_perf.clone(),
        };
        inject_s1_stages_meta(&mut wire.meta, &s1_plan_perf, &s1_reduce_perf);
        ExecuteResponse::from_wire(wire, telemetry, fatal_detail)
    }

    /// Executes `you-extract` end-to-end: SSRF validation, `PublicPageLru` lookup, cache-first
    /// `/v1/extract` with per-URL source selection and timeout-cache fallback, BM25 windowing,
    /// `ScoreHead` relevance scoring, and single-counted telemetry.
    pub async fn extract(&self, req: ExtractRequest) -> ExecuteResponse {
        let defaults = self.snapshot_defaults();
        let allow_unauth = req
            .endpoints
            .as_ref()
            .is_some_and(|e| e.allow_unauthenticated);
        let headers = match self.resolve_headers(
            YOU_EXTRACT_TOOL_NAME,
            &defaults,
            req.auth.as_ref(),
            allow_unauth,
        ) {
            Ok(h) => h,
            Err(msg) => return ExecuteResponse::simple_error(msg, None),
        };

        let extract_url = req
            .endpoints
            .as_ref()
            .and_then(|e| e.extract_url.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&defaults.extract_url)
            .to_string();
        let timeout_ms = req
            .endpoints
            .as_ref()
            .and_then(|e| e.timeout_ms)
            .unwrap_or(defaults.timeout_ms)
            .max(1_000);

        let (plan_ctx, effective_zdr, bypass_page_cache, debug_exchanges) =
            self.resolve_plan_context(&defaults, req.context.as_ref());

        let mut queued = Duration::ZERO;
        // extract_plan runs no S1 encoder (its only engine use is the adapter calibration lookup),
        // so it takes no admission permit and never waits. The cache lock here covers cache reads
        // only (quick); S1 scoring in extract_reduce runs without the lock held.
        let active_s1 = self.s1_engine.clone();
        let raw_args = req.args;
        let plan_out = if bypass_page_cache {
            let mut ephemeral = PublicPageLru::default();
            extract_plan(active_s1.as_deref(), &mut ephemeral, raw_args, plan_ctx)
        } else {
            let mut cache = self.page_cache.lock().expect("page_cache lock");
            extract_plan(active_s1.as_deref(), &mut cache, raw_args, plan_ctx)
        };
        let s1_plan_perf: Option<S1StagePerf> = None;

        let state = match plan_out {
            ExtractPlanOutcome::Ready { state } => *state,
            ExtractPlanOutcome::Error { response } => {
                let mut telemetry = ExecuteTelemetry::default();
                if debug_exchanges {
                    telemetry.exchanges = Some(Vec::new());
                }
                return ExecuteResponse::from_wire(response, telemetry, None);
            }
        };

        let exchange_sink: Option<Arc<Mutex<Vec<DebugHttpExchange>>>> =
            debug_exchanges.then(|| Arc::new(Mutex::new(Vec::new())));
        let http_calls_sent = Arc::new(AtomicUsize::new(0));
        let slots_succeeded = Arc::new(AtomicUsize::new(0));
        let first_err_detail: Arc<Mutex<Option<UpstreamErrorDetail>>> = Arc::new(Mutex::new(None));

        let mut tasks = Vec::new();
        for slot in state
            .slots
            .iter()
            .filter(|s| s.pre_resolved.is_none())
            .cloned()
        {
            let client = self.http_client.clone();
            let url = extract_url.clone();
            let hdrs = headers.clone();
            let ex_sink = exchange_sink.clone();
            let sent_counter = http_calls_sent.clone();
            let ok_slots = slots_succeeded.clone();
            let err_slot = first_err_detail.clone();

            tasks.push(tokio::spawn(async move {
                let Some(p_body) = slot.primary_body else {
                    return UpstreamExtractSlotResponse {
                        slot_idx: slot.slot_idx,
                        raw_json: None,
                        billed: None,
                        upstream_zdr: false,
                        http_status_error: None,
                        transport_error: Some("Missing primary extract body".to_string()),
                    };
                };

                sent_counter.fetch_add(1, Ordering::Relaxed);
                let mut attempt = send_extract_post(
                    &client,
                    &url,
                    &hdrs,
                    &p_body,
                    timeout_ms,
                    ex_sink.as_deref(),
                )
                .await;

                let mut first_billed: Option<Value> = match &attempt {
                    ExtractAttempt::Ok { billed, .. } => billed.clone(),
                    _ => None,
                };
                let mut any_2xx = matches!(&attempt, ExtractAttempt::Ok { .. });

                let cache_miss = match &attempt {
                    ExtractAttempt::Status {
                        code: 404 | 422, ..
                    } => true,
                    ExtractAttempt::Ok { raw_json, .. } => is_empty_extract_payload(raw_json),
                    _ => false,
                };

                if slot.prefer_upstream_cache
                    && cache_miss
                    && let Some(b_body) = slot.blend_fallback_body
                {
                    sent_counter.fetch_add(1, Ordering::Relaxed);
                    let second = send_extract_post(
                        &client,
                        &url,
                        &hdrs,
                        &b_body,
                        timeout_ms,
                        ex_sink.as_deref(),
                    )
                    .await;
                    if matches!(&second, ExtractAttempt::Ok { .. }) {
                        any_2xx = true;
                    }
                    if let ExtractAttempt::Ok {
                        raw_json,
                        billed: b2,
                        upstream_zdr,
                    } = second
                    {
                        let merged = merge_billed_usage(&[first_billed.take(), b2]);
                        attempt = ExtractAttempt::Ok {
                            raw_json,
                            billed: merged,
                            upstream_zdr,
                        };
                    } else {
                        attempt = second;
                    }
                } else if matches!(
                    &attempt,
                    ExtractAttempt::Status {
                        code: 408 | 502 | 504,
                        ..
                    } | ExtractAttempt::Transport(_, true)
                ) && let Some(c_body) = slot.timeout_cache_fallback_body
                {
                    sent_counter.fetch_add(1, Ordering::Relaxed);
                    let second = send_extract_post(
                        &client,
                        &url,
                        &hdrs,
                        &c_body,
                        timeout_ms,
                        ex_sink.as_deref(),
                    )
                    .await;
                    if matches!(&second, ExtractAttempt::Ok { .. }) {
                        any_2xx = true;
                    }
                    attempt = second;
                }

                // Single-count per requested URL slot, including retries.
                if any_2xx {
                    ok_slots.fetch_add(1, Ordering::Relaxed);
                }

                match attempt {
                    ExtractAttempt::Ok {
                        raw_json,
                        billed,
                        upstream_zdr,
                    } => UpstreamExtractSlotResponse {
                        slot_idx: slot.slot_idx,
                        raw_json: Some(raw_json),
                        billed,
                        upstream_zdr,
                        http_status_error: None,
                        transport_error: None,
                    },
                    ExtractAttempt::Status { code, detail } => {
                        {
                            let mut guard = err_slot.lock().expect("err_slot lock");
                            if guard.is_none() {
                                *guard = Some(detail);
                            }
                        }
                        UpstreamExtractSlotResponse {
                            slot_idx: slot.slot_idx,
                            raw_json: None,
                            billed: first_billed,
                            upstream_zdr: false,
                            http_status_error: Some(code),
                            transport_error: None,
                        }
                    }
                    ExtractAttempt::Transport(msg, _) => UpstreamExtractSlotResponse {
                        slot_idx: slot.slot_idx,
                        raw_json: None,
                        billed: first_billed,
                        upstream_zdr: false,
                        http_status_error: None,
                        transport_error: Some(msg),
                    },
                }
            }));
        }

        let mut responses = Vec::with_capacity(tasks.len());
        for task in tasks {
            if let Ok(r) = task.await {
                responses.push(r);
            }
        }

        let reduce_permit = match self
            .acquire_s1_compute_permit(effective_zdr, &mut queued)
            .await
        {
            Ok(permit) => permit,
            Err(reason) => {
                let mut r = ExecuteResponse::simple_error(
                    format!("Error: {reason} during extract reduction."),
                    None,
                );
                r.telemetry.s1_degraded_concurrency = true;
                r.telemetry.s1_queue_ms = queued.as_millis() as u64;
                r.telemetry.s1_plan = s1_plan_perf;
                r.telemetry.exchanges =
                    exchange_sink.map(|s| s.lock().expect("exchanges lock").clone());
                r.telemetry.extract_calls =
                    usize::from(http_calls_sent.load(Ordering::Relaxed) > 0);
                r.telemetry.extract_urls_used = slots_succeeded.load(Ordering::Relaxed);
                return r;
            }
        };
        let eng_for_reduce = if reduce_permit.is_some() {
            self.s1_engine.clone()
        } else {
            None
        };
        let cache_arc = self.page_cache.clone();
        let reduce_perf_slot: Arc<Mutex<Option<S1StagePerf>>> = Arc::new(Mutex::new(None));
        let reduce_perf_w = reduce_perf_slot.clone();
        let reduced = tokio::task::spawn_blocking(move || {
            let had_s1 = eng_for_reduce.is_some();
            if had_s1 {
                reset_s1_stage_stats();
            }
            let t0 = Instant::now();
            let out = if bypass_page_cache {
                let ephemeral = Mutex::new(PublicPageLru::default());
                extract_reduce_shared(eng_for_reduce.as_deref(), &ephemeral, state, &responses)
            } else {
                extract_reduce_shared(eng_for_reduce.as_deref(), &cache_arc, state, &responses)
            };
            if had_s1 {
                *reduce_perf_w.lock().expect("reduce perf lock") = Some(S1StagePerf {
                    ms: t0.elapsed().as_millis() as u64,
                    stats: take_s1_stage_stats(),
                });
            }
            drop(reduce_permit);
            out
        })
        .await;
        let s1_reduce_perf = reduce_perf_slot.lock().expect("reduce perf lock").take();

        let mut wire = match reduced {
            Ok(w) => w,
            Err(e) => {
                return ExecuteResponse::simple_error(
                    format!("Error: extract_reduce worker panicked: {e}"),
                    None,
                );
            }
        };

        let citations = wire
            .structured_content
            .as_ref()
            .map(extract_doc_citations)
            .unwrap_or_default();
        let exchanges = exchange_sink.map(|s| s.lock().expect("exchanges lock").clone());
        let extract_calls = usize::from(http_calls_sent.load(Ordering::Relaxed) > 0);
        let extract_urls_used = slots_succeeded.load(Ordering::Relaxed);
        let upstream_err = if wire.is_error {
            first_err_detail.lock().expect("err_slot lock").take()
        } else {
            None
        };

        let telemetry = ExecuteTelemetry {
            searches_used: 0,
            answered_searches: 0,
            extract_calls,
            extract_urls_used,
            budget_exhausted: false,
            s1_degraded_concurrency: false,
            s1_plan_admission_degraded: false,
            s1_queue_ms: queued.as_millis() as u64,
            citations,
            prune_events: Vec::new(),
            exchanges,
            s1_plan: s1_plan_perf.clone(),
            s1_reduce: s1_reduce_perf.clone(),
        };
        inject_s1_stages_meta(&mut wire.meta, &s1_plan_perf, &s1_reduce_perf);
        ExecuteResponse::from_wire(wire, telemetry, upstream_err)
    }

    /// Executes `you-calibrate` in-memory on the worker pool (`0` upstream network calls).
    pub async fn calibrate(&self, raw_args: Value) -> ExecuteResponse {
        let eng = self.s1_engine.clone();
        let res = tokio::task::spawn_blocking(move || calibrate(eng.as_deref(), raw_args)).await;
        match res {
            Ok(wire) => ExecuteResponse::from_wire(wire, ExecuteTelemetry::default(), None),
            Err(e) => ExecuteResponse::simple_error(
                format!("Error: you-calibrate worker panicked: {e}"),
                None,
            ),
        }
    }

    /// Unified router dispatching `"you-search"`, `"you-extract"`, and `"you-calibrate"`
    /// (also accepting `"reflex-search"` / `"reflex-extract"` / `"search"` / `"extract"` aliases).
    pub async fn execute(&self, req: ExecuteRequest) -> ExecuteResponse {
        match req.tool.trim() {
            YOU_SEARCH_TOOL_NAME | "reflex-search" | "you_search" | "reflex_search" | "search" => {
                self.search(SearchRequest {
                    args: req.args,
                    auth: req.auth,
                    endpoints: req.endpoints,
                    context: req.context,
                })
                .await
            }
            YOU_EXTRACT_TOOL_NAME
            | "reflex-extract"
            | "you_extract"
            | "reflex_extract"
            | "extract" => {
                self.extract(ExtractRequest {
                    args: req.args,
                    auth: req.auth,
                    endpoints: req.endpoints,
                    context: req.context,
                })
                .await
            }
            YOU_CALIBRATE_TOOL_NAME | "you_calibrate" | "calibrate" => {
                self.calibrate(req.args).await
            }
            other => ExecuteResponse::simple_error(
                format!(
                    "Error: Unknown tool '{other}'. Expected '{YOU_SEARCH_TOOL_NAME}', '{YOU_EXTRACT_TOOL_NAME}', or '{YOU_CALIBRATE_TOOL_NAME}'."
                ),
                None,
            ),
        }
    }
}

fn claim_one_slot(counter: &AtomicUsize) -> bool {
    let mut cur = counter.load(Ordering::Relaxed);
    while cur > 0 {
        match counter.compare_exchange_weak(cur, cur - 1, Ordering::SeqCst, Ordering::Relaxed) {
            Ok(_) => return true,
            Err(actual) => cur = actual,
        }
    }
    false
}

fn count_search_hits(data: &Value) -> usize {
    data["results"]["web"].as_array().map_or(0, Vec::len)
        + data["results"]["news"].as_array().map_or(0, Vec::len)
        + data["results"]["knowledge"].as_array().map_or(0, Vec::len)
}

fn is_empty_extract_payload(raw_json: &Value) -> bool {
    let md = raw_json["contents"]["full_page"]["markdown"]
        .as_str()
        .or_else(|| raw_json["markdown"].as_str())
        .unwrap_or("");
    let html = raw_json["contents"]["full_page"]["html"]
        .as_str()
        .or_else(|| raw_json["html"].as_str())
        .unwrap_or("");
    let chunks = raw_json["chunks"].as_array().map_or(0, Vec::len);
    md.is_empty() && html.is_empty() && chunks == 0
}

enum SearchPostErr {
    Fatal(UpstreamErrorDetail),
    Recoverable(String),
}

async fn send_search_post(
    client: &reqwest::Client,
    url: &str,
    headers: &HeaderMap,
    body: &Value,
    timeout_ms: u64,
    exchanges: Option<&Mutex<Vec<DebugHttpExchange>>>,
) -> std::result::Result<(Value, Option<Value>), SearchPostErr> {
    let mut resp_opt = None;
    let mut started = Instant::now();
    for attempt in 0..3u64 {
        started = Instant::now();
        let send_res = client
            .post(url)
            .headers(headers.clone())
            .timeout(Duration::from_millis(timeout_ms))
            .json(body)
            .send()
            .await;
        match send_res {
            Ok(r) => {
                let code = r.status().as_u16();
                if (code == 429 || code >= 502) && attempt < 2 {
                    tokio::time::sleep(Duration::from_millis(750 * (attempt + 1))).await;
                    continue;
                }
                resp_opt = Some(r);
                break;
            }
            Err(e) => {
                let dur = started.elapsed().as_secs_f64() * 1000.0;
                let msg = format!("Search API request failed: {e}");
                record_exchange(
                    exchanges,
                    "search",
                    body,
                    None,
                    None,
                    Some(msg.clone()),
                    dur,
                );
                return Err(SearchPostErr::Recoverable(msg));
            }
        }
    }
    let resp = resp_opt.expect("at least one search attempt");
    let status = resp.status().as_u16();
    let www_auth = resp
        .headers()
        .get("www-authenticate")
        .and_then(|h| h.to_str().ok())
        .map(ToString::to_string);
    let usage_hdr = resp
        .headers()
        .get("x-ydc-usage")
        .and_then(|h| h.to_str().ok())
        .map(ToString::to_string);

    if !resp.status().is_success() {
        let raw_err = resp.text().await.unwrap_or_default();
        let dur = started.elapsed().as_secs_f64() * 1000.0;
        let err_snippet: String = raw_err.chars().take(2000).collect();
        record_exchange(
            exchanges,
            "search",
            body,
            Some(status),
            None,
            Some(err_snippet.clone()),
            dur,
        );
        let (parsed_msg, upgrade_url) = parse_error_body_fields(&raw_err);
        return match status {
            401 => Err(SearchPostErr::Fatal(UpstreamErrorDetail {
                status_code: Some(401),
                www_authenticate: www_auth,
                upgrade_url,
                message: "Authentication failed (HTTP 401): invalid You.com API key.".to_string(),
            })),
            402 => {
                let base_msg = parsed_msg.unwrap_or_else(|| {
                    "Payment required (HTTP 402): insufficient You.com API credits.".to_string()
                });
                let up = upgrade_url.unwrap_or_else(|| "https://you.com/platform".to_string());
                Err(SearchPostErr::Fatal(UpstreamErrorDetail {
                    status_code: Some(402),
                    www_authenticate: www_auth,
                    upgrade_url: Some(up.clone()),
                    message: format!("{base_msg} Upgrade at: {up}"),
                }))
            }
            403 => Err(SearchPostErr::Fatal(UpstreamErrorDetail {
                status_code: Some(403),
                www_authenticate: www_auth,
                upgrade_url,
                message: "Forbidden (HTTP 403): API key lacks access to upstream Search API."
                    .to_string(),
            })),
            _ => Err(SearchPostErr::Recoverable(format!(
                "Search API returned HTTP {status}"
            ))),
        };
    }

    let billed = parse_billed_usage_header(usage_hdr.as_deref());
    match resp.json::<Value>().await {
        Ok(data) => {
            let dur = started.elapsed().as_secs_f64() * 1000.0;
            record_exchange(
                exchanges,
                "search",
                body,
                Some(status),
                Some(data.clone()),
                None,
                dur,
            );
            Ok((data, billed))
        }
        Err(e) => {
            let dur = started.elapsed().as_secs_f64() * 1000.0;
            let msg = format!("Invalid Search API JSON: {e}");
            record_exchange(
                exchanges,
                "search",
                body,
                Some(status),
                None,
                Some(msg.clone()),
                dur,
            );
            Err(SearchPostErr::Recoverable(msg))
        }
    }
}

enum ExtractAttempt {
    Ok {
        raw_json: Value,
        billed: Option<Value>,
        upstream_zdr: bool,
    },
    Status {
        code: u16,
        detail: UpstreamErrorDetail,
    },
    Transport(String, bool),
}

async fn send_extract_post(
    client: &reqwest::Client,
    url: &str,
    headers: &HeaderMap,
    body: &Value,
    timeout_ms: u64,
    exchanges: Option<&Mutex<Vec<DebugHttpExchange>>>,
) -> ExtractAttempt {
    let mut resp_opt = None;
    let mut started = Instant::now();
    for attempt in 0..3u64 {
        started = Instant::now();
        match client
            .post(url)
            .headers(headers.clone())
            .timeout(Duration::from_millis(timeout_ms))
            .json(body)
            .send()
            .await
        {
            Ok(r) => {
                let c = r.status().as_u16();
                if (c == 429 || c >= 502) && attempt < 2 {
                    tokio::time::sleep(Duration::from_millis(750 * (attempt + 1))).await;
                    continue;
                }
                resp_opt = Some(r);
                break;
            }
            Err(e) => {
                let dur = started.elapsed().as_secs_f64() * 1000.0;
                let msg = format!("Extract request failed: {e}");
                record_exchange(
                    exchanges,
                    "extract",
                    body,
                    None,
                    None,
                    Some(msg.clone()),
                    dur,
                );
                return ExtractAttempt::Transport(msg, e.is_timeout());
            }
        }
    }

    let resp = resp_opt.expect("at least one extract attempt");
    let code = resp.status().as_u16();
    let www_auth = resp
        .headers()
        .get("www-authenticate")
        .and_then(|h| h.to_str().ok())
        .map(ToString::to_string);
    let usage_hdr = resp
        .headers()
        .get("x-ydc-usage")
        .and_then(|h| h.to_str().ok())
        .map(ToString::to_string);
    let upstream_zdr = resp
        .headers()
        .get("x-ydc-zdr")
        .and_then(|h| h.to_str().ok())
        .is_some_and(|v| v.trim() == "1" || v.eq_ignore_ascii_case("true"));

    if !resp.status().is_success() {
        let raw_err = resp.text().await.unwrap_or_default();
        let dur = started.elapsed().as_secs_f64() * 1000.0;
        let err_snippet: String = raw_err.chars().take(2000).collect();
        record_exchange(
            exchanges,
            "extract",
            body,
            Some(code),
            None,
            Some(err_snippet),
            dur,
        );
        let (parsed_msg, upgrade_url) = parse_error_body_fields(&raw_err);
        let detail = UpstreamErrorDetail {
            status_code: Some(code),
            www_authenticate: www_auth,
            upgrade_url,
            message: parsed_msg.unwrap_or_else(|| format!("Extract API returned HTTP {code}")),
        };
        return ExtractAttempt::Status { code, detail };
    }

    let billed = parse_billed_usage_header(usage_hdr.as_deref());
    match resp.json::<Value>().await {
        Ok(raw_json) => {
            let dur = started.elapsed().as_secs_f64() * 1000.0;
            record_exchange(
                exchanges,
                "extract",
                body,
                Some(code),
                Some(raw_json.clone()),
                None,
                dur,
            );
            ExtractAttempt::Ok {
                raw_json,
                billed,
                upstream_zdr,
            }
        }
        Err(e) => {
            let dur = started.elapsed().as_secs_f64() * 1000.0;
            let msg = format!("Invalid Extract JSON: {e}");
            record_exchange(
                exchanges,
                "extract",
                body,
                Some(code),
                None,
                Some(msg.clone()),
                dur,
            );
            ExtractAttempt::Transport(msg, false)
        }
    }
}

fn record_exchange(
    sink: Option<&Mutex<Vec<DebugHttpExchange>>>,
    endpoint: &str,
    request_body: &Value,
    status_code: Option<u16>,
    response_json: Option<Value>,
    error_body: Option<String>,
    duration_ms: f64,
) {
    if let Some(m) = sink {
        m.lock().expect("exchanges lock").push(DebugHttpExchange {
            endpoint: endpoint.to_string(),
            request_body: request_body.clone(),
            status_code,
            response_json,
            error_body,
            duration_ms,
        });
    }
}

fn parse_error_body_fields(raw: &str) -> (Option<String>, Option<String>) {
    let Ok(v) = serde_json::from_str::<Value>(raw) else {
        return (None, None);
    };
    let msg = v
        .get("message")
        .or_else(|| v.get("detail"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);
    let up = v
        .get("upgrade_url")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);
    (msg, up)
}

/// Injects per-stage S1 timing + forward-pass counts into `_meta["you/reflex"]["s1_stages"]`.
fn inject_s1_stages_meta(
    meta: &mut Option<Map<String, Value>>,
    plan: &Option<S1StagePerf>,
    reduce: &Option<S1StagePerf>,
) {
    if plan.is_none() && reduce.is_none() {
        return;
    }
    let mut stages = Map::new();
    if let Some(p) = plan {
        stages.insert(
            "plan".to_string(),
            serde_json::to_value(p).unwrap_or(Value::Null),
        );
    }
    if let Some(r) = reduce {
        stages.insert(
            "reduce".to_string(),
            serde_json::to_value(r).unwrap_or(Value::Null),
        );
    }
    let total_passes = plan.as_ref().map(|p| p.stats.total_passes()).unwrap_or(0)
        + reduce.as_ref().map(|r| r.stats.total_passes()).unwrap_or(0);
    let map = meta.get_or_insert_with(Map::new);
    let reflex = map
        .entry("you/reflex".to_string())
        .or_insert_with(|| Value::Object(Map::new()));
    if let Some(obj) = reflex.as_object_mut() {
        obj.insert("s1_stages".to_string(), Value::Object(stages));
        obj.insert(
            "s1_forward_passes".to_string(),
            Value::from(total_passes as u64),
        );
    }
}

fn extract_search_citations(structured: &Value) -> Vec<CitationItem> {
    let Some(ev) = structured.get("evidence").and_then(Value::as_array) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(ev.len());
    for item in ev {
        match item.get("kind").and_then(Value::as_str) {
            Some("web_highlight") => {
                let Some(url) = item
                    .get("url")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                else {
                    continue;
                };
                out.push(CitationItem {
                    kind: "web".to_string(),
                    url: Some(url.to_string()),
                    title: item
                        .get("title")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                    snippet: item
                        .get("highlights")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                    attribution: Vec::new(),
                    knowledge_type: None,
                    page_age: item
                        .get("page_age")
                        .and_then(Value::as_str)
                        .map(ToString::to_string),
                    content_format: None,
                });
            }
            Some("knowledge") => {
                let title = item
                    .get("title")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let desc = item
                    .get("description")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                if title.is_empty() && desc.is_empty() {
                    continue;
                }
                let attr = item
                    .get("attribution")
                    .and_then(Value::as_array)
                    .map(|a| {
                        a.iter()
                            .filter_map(Value::as_str)
                            .map(ToString::to_string)
                            .collect()
                    })
                    .unwrap_or_default();
                out.push(CitationItem {
                    kind: "knowledge".to_string(),
                    url: None,
                    title,
                    snippet: desc,
                    attribution: attr,
                    knowledge_type: item
                        .get("type")
                        .and_then(Value::as_str)
                        .map(ToString::to_string),
                    page_age: item
                        .get("as_of")
                        .and_then(Value::as_str)
                        .map(ToString::to_string),
                    content_format: None,
                });
            }
            _ => {}
        }
    }
    out
}

fn extract_doc_citations(structured: &Value) -> Vec<CitationItem> {
    let Some(docs) = structured.get("results").and_then(Value::as_array) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for doc in docs {
        if !doc
            .get("extracted")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            continue;
        }
        let Some(url) = doc
            .get("url")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        let md = doc.get("markdown").and_then(Value::as_str).unwrap_or("");
        let html = doc.get("html").and_then(Value::as_str).unwrap_or("");
        let body = if !md.is_empty() { md } else { html };
        let snippet: String = body.chars().take(1_000).collect();
        let fmt = if !md.is_empty() {
            Some("markdown".to_string())
        } else if !html.is_empty() {
            Some("html".to_string())
        } else {
            None
        };
        out.push(CitationItem {
            kind: "extract".to_string(),
            url: Some(url.to_string()),
            title: doc
                .get("title")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            snippet,
            attribution: Vec::new(),
            knowledge_type: None,
            page_age: None,
            content_format: fmt,
        });
    }
    out
}
