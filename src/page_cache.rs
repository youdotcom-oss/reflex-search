//! Bounded ZDR-safe in-memory LRU cache (`<= 128 MB`) for public extracted webpages and PDFs.

use sha2::{Digest, Sha256};
use std::collections::{HashMap, VecDeque};
use std::time::{Duration, Instant};

const MAX_CACHE_BYTES: usize = 128 * 1024 * 1024;
const MAX_CACHE_ENTRIES: usize = 96;
const MAX_SINGLE_DOC_BYTES: usize = 4 * 1024 * 1024;
const DEFAULT_CACHE_TTL: Duration = Duration::from_secs(300);

#[derive(Clone, Debug)]
pub struct CachedPublicPage {
    pub canonical_url: String,
    pub title: String,
    pub full_md: String,
    pub full_html: Option<String>,
    pub bytes: usize,
    pub expires_at: Instant,
    pub index: Option<std::sync::Arc<crate::evidence::Index>>,
}

#[derive(Default)]
pub struct PublicPageLru {
    entries: HashMap<String, CachedPublicPage>,
    order: VecDeque<String>,
    total_bytes: usize,
}

// Search result fusion is intentionally looser than fetch identity. Never fold path/query
// case, ports, schemes or trailing slashes. Keep hash routes distinct from document anchors.
pub(crate) fn document_url(url: &str) -> &str {
    match url.split_once('#') {
        Some((base, anchor)) if !anchor.starts_with(['/', '!']) => base,
        _ => url,
    }
}

impl PublicPageLru {
    fn cache_key(url: &str, formats: &[&str]) -> String {
        let mut sorted = formats.to_vec();
        sorted.sort_unstable();
        let mut h = Sha256::new();
        h.update(document_url(url).as_bytes());
        h.update([0]);
        h.update(sorted.join(",").as_bytes());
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
        self.put_indexed(url, formats, title, full_md, full_html, None);
    }

    pub fn put_indexed(
        &mut self,
        url: &str,
        formats: &[&str],
        title: String,
        full_md: String,
        full_html: Option<String>,
        index: Option<std::sync::Arc<crate::evidence::Index>>,
    ) {
        if full_md.is_empty() && full_html.as_ref().is_none_or(String::is_empty) {
            return;
        }
        let bytes = full_md.len() + full_html.as_ref().map_or(0, String::len);
        if bytes == 0 || bytes > MAX_SINGLE_DOC_BYTES {
            return;
        }
        let index = index.filter(|v| v.bytes + bytes <= MAX_SINGLE_DOC_BYTES);
        let bytes = bytes + index.as_ref().map_or(0, |v| v.bytes);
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
        self.order.push_back(key);
        self.total_bytes += bytes;
        self.entries.insert(
            Self::cache_key(url, formats),
            CachedPublicPage {
                canonical_url: url.to_string(),
                title,
                full_md,
                full_html,
                index,
                bytes,
                expires_at: Instant::now() + DEFAULT_CACHE_TTL,
            },
        );
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
        self.total_bytes = 0;
    }
}
#[cfg(test)]
mod expiry89 {
    use super::*;
    #[test]
    fn drop_index_on_expiry_clear_and_eviction() {
        let mut c = PublicPageLru::default();
        for action in 0..3 {
            let d = "| year | value |\n|---|---|\n| 2025 | 42 |";
            let x = crate::evidence::Index::build(d).unwrap();
            let w = std::sync::Arc::downgrade(&x);
            let url = "https://example.org/cache";
            c.put_indexed(url, &[], String::new(), d.into(), None, Some(x));
            match action {
                0 => {
                    c.entries.values_mut().next().unwrap().expires_at = Instant::now();
                    assert!(c.get(url, &[]).is_none());
                    assert_eq!(c.total_bytes, 0);
                }
                1 => c.clear(),
                _ => {
                    for i in 0..MAX_CACHE_ENTRIES {
                        c.put(
                            &format!("https://example.org/{i}"),
                            &[],
                            String::new(),
                            d.into(),
                            None,
                        )
                    }
                }
            }
            assert!(w.upgrade().is_none());
        }
    }
}
