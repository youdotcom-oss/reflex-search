//! Bounded ZDR-safe in-memory LRU cache (`<= 128 MB`) for public extracted webpages and PDFs.

use crate::search::{dedupe_url_key, domain_of_url};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, VecDeque};
use std::time::{Duration, Instant};

const MAX_CACHE_BYTES: usize = 128 * 1024 * 1024;
const MAX_CACHE_ENTRIES: usize = 96;
const MAX_SINGLE_DOC_BYTES: usize = 4 * 1024 * 1024;

const IMMUTABLE_FILING_HUBS: &[&str] = &[
    "sec.gov",
    "ncbi.nlm.nih.gov",
    "pmc.ncbi.nlm.nih.gov",
    "clinicaltrials.gov",
    "law.cornell.edu",
    "arxiv.org",
    "wikipedia.org",
    "en.wikipedia.org",
];

#[derive(Clone, Debug)]
pub struct CachedPublicPage {
    pub canonical_url: String,
    pub title: String,
    pub full_md: String,
    pub full_html: Option<String>,
    pub bytes: usize,
    pub expires_at: Instant,
}

#[derive(Default)]
pub struct PublicPageLru {
    entries: HashMap<String, CachedPublicPage>,
    order: VecDeque<String>,
    total_bytes: usize,
}

impl PublicPageLru {
    fn cache_key(url: &str, formats: &[&str]) -> String {
        let mut sorted = formats.to_vec();
        sorted.sort_unstable();
        let mut h = Sha256::new();
        h.update(format!("{}|{}", dedupe_url_key(url), sorted.join(",")).as_bytes());
        let d = h.finalize();
        let mut hex = String::with_capacity(64);
        for b in d {
            use std::fmt::Write as _;
            let _ = write!(&mut hex, "{b:02x}");
        }
        hex
    }

    pub fn get(&mut self, url: &str, formats: &[&str]) -> Option<CachedPublicPage> {
        let key = Self::cache_key(url, formats);
        let now = Instant::now();
        let hit = self.entries.get(&key)?.clone();
        if hit.expires_at <= now {
            if let Some(removed) = self.entries.remove(&key) {
                self.total_bytes = self.total_bytes.saturating_sub(removed.bytes);
            }
            self.order.retain(|k| k != &key);
            return None;
        }
        self.order.retain(|k| k != &key);
        self.order.push_back(key);
        Some(hit)
    }

    pub fn put(
        &mut self,
        url: &str,
        formats: &[&str],
        title: String,
        full_md: String,
        full_html: Option<String>,
    ) {
        if full_md.is_empty() && full_html.as_ref().is_none_or(String::is_empty) {
            return;
        }
        let bytes = full_md.len() + full_html.as_ref().map_or(0, String::len);
        if bytes == 0 || bytes > MAX_SINGLE_DOC_BYTES {
            return;
        }
        let key = Self::cache_key(url, formats);
        if let Some(prev) = self.entries.remove(&key) {
            self.total_bytes = self.total_bytes.saturating_sub(prev.bytes);
            self.order.retain(|k| k != &key);
        }
        while self.entries.len() >= MAX_CACHE_ENTRIES || self.total_bytes + bytes > MAX_CACHE_BYTES
        {
            let Some(oldest_k) = self.order.pop_front() else {
                break;
            };
            if let Some(old_v) = self.entries.remove(&oldest_k) {
                self.total_bytes = self.total_bytes.saturating_sub(old_v.bytes);
            }
        }
        let dom = domain_of_url(url);
        let ttl = if IMMUTABLE_FILING_HUBS.contains(&dom.as_str()) {
            Duration::from_secs(300)
        } else {
            Duration::from_secs(180)
        };
        self.order.push_back(key);
        self.total_bytes += bytes;
        self.entries.insert(
            Self::cache_key(url, formats),
            CachedPublicPage {
                canonical_url: url.to_string(),
                title,
                full_md,
                full_html,
                bytes,
                expires_at: Instant::now() + ttl,
            },
        );
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
        self.total_bytes = 0;
    }
}
