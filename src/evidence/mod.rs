use std::collections::BTreeSet;
fn row(s: &str) -> bool {
    s.trim().starts_with('|') && s.matches('|').count() >= 2
}
fn gap(s: &str) -> bool {
    s.starts_with("...[window #") || s.trim() == "[…]"
}
fn title(s: &str) -> bool {
    let s = s.trim();
    s.starts_with('#') && s.trim_start_matches('#').starts_with(' ')
        || s.len() < 100 && (s.ends_with(':') || s.starts_with("(in ") || s.starts_with("(In "))
}
fn terms(s: &str) -> Vec<String> {
    s.split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .filter(|w| {
            !matches!(
                w.as_str(),
                "the"
                    | "of"
                    | "what"
                    | "is"
                    | "return"
                    | "only"
                    | "in"
                    | "a"
                    | "to"
                    | "which"
                    | "for"
                    | "and"
                    | "does"
                    | "how"
            )
        })
        .collect()
}

mod hybrid;
use sha2::{Digest, Sha256};
use std::{mem::size_of, sync::Arc};
#[derive(Debug)]
pub struct Index {
    hash: [u8; 32],
    lines: Vec<(usize, usize)>,
    pub bytes: usize,
}
#[derive(serde::Serialize, Debug, PartialEq)]
pub struct Selection {
    pub text: String,
    pub ranges: Vec<(usize, usize)>,
    pub reason: &'static str,
}
impl Index {
    pub fn build(text: &str) -> Option<Arc<Self>> {
        if text.is_empty()
            || text.len() > 160_000
            || text.lines().count() > 2048
            || text.matches("[^").count() > 256
        {
            return None;
        }
        let ls: Vec<_> = text.lines().collect();
        let mut run = 0;
        for l in &ls {
            if row(l) {
                run += 1
            } else {
                run = 0
            }
            if run > 650 {
                return None;
            }
        }
        if !ls.iter().any(|s| row(s)) {
            return None;
        }
        let mut start = 0;
        let lines: Vec<_> = text
            .split_inclusive('\n')
            .map(|s| {
                let a = start;
                start += s.len();
                (a, a + s.trim_end_matches(['\r', '\n']).len())
            })
            .collect();
        if lines.len() != ls.len() {
            return None;
        }
        let bytes = size_of::<Self>() + 64 + lines.capacity() * size_of::<(usize, usize)>();
        Some(Arc::new(Self {
            lines,
            hash: Sha256::digest(text).into(),
            bytes,
        }))
    }
    fn ranges(&self, ids: &BTreeSet<usize>) -> Vec<(usize, usize)> {
        let mut v = vec![];
        let mut it = ids.iter().copied().peekable();
        while let Some(i) = it.next() {
            let mut j = i;
            while it.peek() == Some(&(j + 1)) {
                it.next();
                j += 1
            }
            v.push((self.lines[i].0, self.lines[j].1))
        }
        v
    }
    pub fn select(
        &self,
        text: &str,
        q: &str,
        base: &str,
        limit: usize,
        cap: usize,
        cost: impl Fn(&str) -> usize,
    ) -> Selection {
        let fallback = |reason| Selection {
            text: base.into(),
            ranges: vec![],
            reason,
        };
        if self.hash != <[u8; 32]>::from(Sha256::digest(text)) {
            return fallback("changed");
        }
        if text.chars().count() <= limit {
            return fallback("fits");
        }
        if q.len() > 4096 || terms(q).is_empty() {
            return fallback("empty");
        }
        self.hybrid(text, q, base, limit, cap, cost)
    }
}
