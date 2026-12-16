use super::{Index, Selection, gap, row, title};
use std::collections::BTreeSet;
fn fields(s: &str) -> Vec<&str> {
    let t = s.trim().trim_end_matches('|');
    if !t.starts_with('|') || t.contains("\\|") {
        return vec![];
    }
    t[1..].split('|').map(str::trim).collect()
}
fn literal(q: &str, v: &str) -> bool {
    let v = v.trim_matches(['`', '*', ' ']).to_lowercase();
    if v.len() < 2 || v.len() > 128 || !v.chars().any(char::is_alphanumeric) {
        return false;
    }
    let word = |c: char| c.is_alphanumeric() || c == '_';
    q.match_indices(&v).any(|(i, _)| {
        !q[..i].chars().next_back().is_some_and(word)
            && !q[i + v.len()..].chars().next().is_some_and(word)
    })
}
impl Index {
    pub(super) fn hybrid(
        &self,
        text: &str,
        q: &str,
        base: &str,
        limit: usize,
        cap: usize,
        cost: impl Fn(&str) -> usize,
    ) -> Selection {
        let native = |reason| Selection {
            text: base.to_owned(),
            ranges: vec![],
            reason,
        };
        let q = q.to_lowercase();
        let ls: Vec<_> = text.lines().collect();
        let mut candidate = None;
        let mut i = 0;
        while i + 2 < ls.len() {
            if !row(ls[i]) || !row(ls[i + 1]) {
                i += 1;
                continue;
            }
            let h = fields(ls[i]);
            let sep = fields(ls[i + 1]);
            if h.len() < 2
                || h.len() > 40
                || h.len() != sep.len()
                || !sep.iter().all(|s| {
                    let v = s.trim_matches(':');
                    !v.is_empty() && v.chars().all(|c| c == '-')
                })
            {
                i += 1;
                continue;
            }
            let first = i;
            i += 2;
            while i < ls.len() && row(ls[i]) {
                i += 1
            }
            let mut distinct = BTreeSet::new();
            if h.iter().enumerate().any(|(j, v)| {
                (j > 0 && v.is_empty()) || !distinct.insert(v.to_lowercase()) || v.contains("span=")
            }) {
                continue;
            }
            for j in first + 2..i {
                let c = fields(ls[j]);
                if c.len() != h.len() || ls[j].contains("span=") {
                    continue;
                }
                let matched: Vec<_> = c
                    .iter()
                    .enumerate()
                    .filter(|(k, v)| {
                        let key = v.split("[^").next().unwrap().trim_matches(['`', '*', ' ']);
                        key.len() >= 3
                            && (*k == 0
                                || key.starts_with("0x")
                                || key.contains('/')
                                || key.len() >= 8 && key.contains('-'))
                            && literal(&q, key)
                    })
                    .map(|(k, _)| k)
                    .collect();
                if matched.is_empty() {
                    continue;
                }
                if candidate.is_some() || matched.len() != 1 {
                    return native("ambiguous");
                }
                let cols: Vec<_> = h
                    .iter()
                    .enumerate()
                    .filter(|(k, t)| *k != matched[0] && literal(&q, t))
                    .map(|(k, _)| k)
                    .collect();
                if cols.len() > 1 || cols.first().is_some_and(|&k| c[k].is_empty()) {
                    return native("ambiguous");
                }
                let mut ids = BTreeSet::from([first, first + 1, j]);
                if let Some(k) = (first.saturating_sub(60)..first)
                    .rev()
                    .take_while(|&k| !gap(ls[k]))
                    .find(|&k| title(ls[k]))
                {
                    ids.insert(k);
                }
                for z in ls[j].split("[^").skip(1) {
                    let Some((key, _)) = z.split_once(']') else {
                        return native("note");
                    };
                    let prefix = format!("[^{key}]:");
                    let defs: Vec<_> = ls
                        .iter()
                        .enumerate()
                        .filter(|(_, s)| s.trim().starts_with(&prefix))
                        .collect();
                    if defs.len() != 1 {
                        return native("note");
                    }
                    ids.insert(defs[0].0);
                }
                if i < ls.len() && ls[i].trim().starts_with('*') {
                    ids.insert(i);
                }
                if j > first + 2 {
                    ids.insert(j - 1);
                }
                if j + 1 < i {
                    ids.insert(j + 1);
                }
                candidate = Some((ids, if cols.is_empty() { "row" } else { "row_field" }));
            }
        }
        let Some((ids, reason)) = candidate else {
            return native("unresolved");
        };
        let ranges = self.ranges(&ids);
        let mut parts = vec![];
        let mut end = 0;
        for &(l, h) in &ranges {
            if !text[end..l].trim().is_empty() {
                parts.push("[…]")
            }
            parts.push(&text[l..h]);
            end = h;
        }
        if !text[end..].trim().is_empty() {
            parts.push("[…]")
        }
        let out = parts.join("\n");
        if out.chars().count() > limit || cost(&out) > cap {
            return native("overflow");
        }
        Selection {
            text: out,
            ranges,
            reason,
        }
    }
}
