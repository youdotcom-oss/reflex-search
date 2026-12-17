//! Trusted per-request search settings. Never deserialize these from tool arguments.
use super::{SUPPORTED_COUNTRIES, SUPPORTED_LANGUAGES};
use crate::schemas::{
    ExtractionSource, FanoutSearchInput, KnowledgeQuery, SafesearchMode, SearchExtractionMode,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const SEARCH_META_KEY: &str = "com.you.com/search";

/// Host values replace model settings on every branch, including retries.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SearchOverrides {
    #[schemars(range(min = 1, max = 100))]
    pub count: Option<u8>,
    pub extraction: Option<SearchExtractionMode>,
    pub extraction_source: Option<ExtractionSource>,
    pub knowledge: Option<KnowledgeQuery>,
    #[schemars(length(max = 500))]
    pub exclude_domains: Option<Vec<String>>,
    pub safesearch: Option<SafesearchMode>,
    #[schemars(range(min = 1, max = 60))]
    pub crawl_timeout: Option<u8>,
    pub language: Option<String>,
    pub country: Option<String>,
    #[schemars(length(max = 500))]
    pub include_domains: Option<Vec<String>>,
    #[schemars(length(max = 500))]
    pub boost_domains: Option<Vec<String>>,
}

impl SearchOverrides {
    /// Apply trusted HTTP headers after MCP metadata, before planning. Never forward
    /// these control headers as credentials or as parameters of a different tool.
    pub fn apply_headers(
        &mut self,
        headers: &std::collections::BTreeMap<String, String>,
    ) -> Result<(), String> {
        self.validate()?;
        let mut next = self.clone();
        for (name, raw) in headers {
            let lower = name.to_ascii_lowercase();
            let Some(key) = lower.strip_prefix("x-search-") else {
                continue;
            };
            let value = raw.trim();
            let invalid = || format!("Invalid {name} override");
            let number = || value.parse::<u8>().map_err(|_| invalid());
            let domains = || {
                value
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .collect()
            };
            match key {
                "count" => next.count = Some(number()?),
                "crawl-timeout" => next.crawl_timeout = Some(number()?),
                "language" => next.language = Some(value.to_owned()),
                "country" => next.country = Some(value.to_owned()),
                "include-domains" => next.include_domains = Some(domains()),
                "exclude-domains" => next.exclude_domains = Some(domains()),
                "boost-domains" => next.boost_domains = Some(domains()),
                "knowledge-count" => next.knowledge.get_or_insert_default().count = Some(number()?),
                "knowledge" => {
                    next.knowledge.get_or_insert_default().mode =
                        Some(serde_json::from_value(value.into()).map_err(|_| invalid())?)
                }
                "extraction" => {
                    next.extraction =
                        Some(serde_json::from_value(value.into()).map_err(|_| invalid())?)
                }
                "extraction-source" => {
                    next.extraction_source =
                        Some(serde_json::from_value(value.into()).map_err(|_| invalid())?)
                }
                "safesearch" => {
                    next.safesearch =
                        Some(serde_json::from_value(value.into()).map_err(|_| invalid())?)
                }
                _ => return Err(format!("Unknown search override: {name}")),
            }
        }
        next.validate()?;
        *self = next;
        Ok(())
    }

    fn validate(&self) -> Result<(), String> {
        for (name, value, limit) in [
            ("count", self.count, 100),
            ("crawl_timeout", self.crawl_timeout, 60),
            ("knowledge.count", self.knowledge.and_then(|k| k.count), 25),
        ] {
            if value.is_some_and(|n| !(1..=limit).contains(&n)) {
                return Err(format!("{name} must be between 1 and {limit}"));
            }
        }
        for (name, value, codes) in [
            ("language", &self.language, SUPPORTED_LANGUAGES),
            ("country", &self.country, SUPPORTED_COUNTRIES),
        ] {
            if value.as_deref().is_some_and(|s| !codes.contains(&s)) {
                return Err(format!("Unsupported search {name}"));
            }
        }
        for list in [
            &self.include_domains,
            &self.exclude_domains,
            &self.boost_domains,
        ]
        .into_iter()
        .flatten()
        {
            if list.len() > 500 || list.iter().any(|d| d.trim().is_empty()) {
                return Err("Supply at most 500 non-empty domains per list".into());
            }
        }
        if self.include_domains.as_ref().is_some_and(|v| !v.is_empty())
            && [&self.exclude_domains, &self.boost_domains]
                .into_iter()
                .flatten()
                .any(|v| !v.is_empty())
        {
            return Err("include_domains conflicts with exclude_domains or boost_domains".into());
        }
        Ok(())
    }

    pub(crate) fn apply(&self, input: &mut FanoutSearchInput) -> Result<(), String> {
        self.validate()?;
        let shared = input.exclude_domains.take().unwrap_or_default();
        for sub in &mut input.sub_queries {
            sub.count = self.count.or(sub.count);
            sub.extraction = self.extraction.or(sub.extraction);
            sub.extraction_source = if matches!(
                self.extraction,
                Some(SearchExtractionMode::None | SearchExtractionMode::Highlights)
            ) {
                None
            } else {
                self.extraction_source.or(sub.extraction_source)
            };
            sub.crawl_timeout = self.crawl_timeout.or(sub.crawl_timeout);
            sub.safesearch = self.safesearch.or(sub.safesearch);
            if let Some(host) = self.knowledge {
                let k = sub.knowledge.get_or_insert_default();
                k.mode = host.mode.or(k.mode);
                k.count = host.count.or(k.count);
            }
            if let Some(excluded) = &self.exclude_domains {
                sub.exclude_domains = Some(excluded.clone());
            } else if !shared.is_empty() && !sub.query.to_ascii_lowercase().contains("site:") {
                let domains = sub.exclude_domains.get_or_insert_default();
                for domain in &shared {
                    if !domains.contains(domain) {
                        domains.push(domain.clone());
                    }
                    if domains.len() > 500 {
                        return Err("Combined exclude_domains exceeds 500 domains".into());
                    }
                }
            }
        }
        Ok(())
    }
}
