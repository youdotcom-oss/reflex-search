//! Request preparation for one agent run. Keep one instance per conversation, never per worker.
use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Clone, Default, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Harness {
    last_turn: u64,
    wave: u8,
    searches: Option<usize>,
    pages: Option<usize>,
    history: History,
    pending: std::collections::BTreeMap<usize, History>,
}

#[derive(Clone, Default, Debug, Serialize, Deserialize)]
struct History {
    queries: Vec<String>,
    urls: Vec<String>,
}
fn extend(dst: &mut Vec<String>, values: &Value) {
    for s in values
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
    {
        if dst.len() >= 128 {
            break;
        }
        if !s.is_empty() && s.encode_utf16().count() <= 4096 && !dst.iter().any(|v| v == s) {
            dst.push(s.into());
        }
    }
}
impl Harness {
    pub fn stage(&mut self, index: usize, response: &Value) {
        if !response.is_object() {
            return;
        }
        let mut h = History::default();
        extend(&mut h.queries, &response["seen_query_hashes"]);
        extend(&mut h.urls, &response["seen_extract_urls"]);
        self.pending.insert(index, h);
    }
    pub fn commit(&mut self) {
        for h in std::mem::take(&mut self.pending).into_values() {
            extend(&mut self.history.queries, &json!(h.queries));
            extend(&mut self.history.urls, &json!(h.urls));
        }
    }
    pub fn new(searches: Option<usize>, pages: Option<usize>) -> Self {
        Self {
            searches,
            pages,
            ..Self::default()
        }
    }
    /// Prepare once before dispatch. Reuse the returned params on transport retries.
    pub fn prepare(&mut self, turn: u64, name: &str, mut args: Value) -> Result<Value> {
        ensure!(args.is_object(), "Invalid tool arguments");
        let (remaining, field) = match name {
            "you-search" | "reflex-search" => (&mut self.searches, "sub_queries"),
            "you-extract" | "reflex-extract" => (&mut self.pages, "requests"),
            _ => bail!("Unknown tool"),
        };
        if let Some(left) = remaining {
            let n = args[field].as_array().map_or(1, |a| a.len().max(1));
            ensure!(
                *left >= n,
                "Request exceeds remaining research allowance. Use fewer items or synthesize from verified evidence."
            );
            *left -= n;
        }
        let mut params = json!({"name":name});
        match name {
            "you-search" | "reflex-search" => {
                let requested = match &args["round"] {
                    Value::Null => 1,
                    x => x.as_u64().unwrap_or(0),
                };
                ensure!(
                    turn > 0
                        && turn >= self.last_turn
                        && (1..=u64::from(u8::MAX)).contains(&requested),
                    "Invalid search round"
                );
                if turn != self.last_turn {
                    self.wave = self.wave.saturating_add(1);
                    self.last_turn = turn;
                }
                args["round"] = json!(requested.max(self.wave as u64));
                for (key, entries) in [
                    ("seen_query_hashes", &self.history.queries),
                    ("seen_extract_urls", &self.history.urls),
                ] {
                    if !entries.is_empty() {
                        let mut prior = entries.clone();
                        extend(&mut prior, &args[key]);
                        args[key] = json!(prior);
                    }
                }
                params["_meta"] = json!({"you/host_round":self.wave});
            }
            "you-extract" | "reflex-extract" => {}
            _ => bail!("Unknown tool"),
        }
        params["arguments"] = args;
        Ok(params)
    }
}

pub(crate) fn dispatch(mut request: Value) -> Result<Value> {
    let mut state: Harness = serde_json::from_value(request["state"].take())?;
    let args = request["arguments"].take();
    let params = match request["op"].as_str() {
        Some("prepare") => state.prepare(
            request["turn"].as_u64().unwrap_or(0),
            request["name"].as_str().unwrap_or_default(),
            args,
        ),
        Some("render") => {
            let mut response = request["response"].take();
            let search = response.get("evidence").is_some();
            let field = if search { "evidence" } else { "results" };
            let citations: Vec<(usize, u64)> = serde_json::from_value(request["citations"].take())?;
            for (i, n) in citations {
                let Some(item) = response.get_mut(field).and_then(|items| items.get_mut(i)) else {
                    bail!("Missing citation target")
                };
                ensure!(
                    n > 0
                        && item.is_object()
                        && item.get("citation").is_none()
                        && (search || item["extracted"] == true),
                    "Invalid citation binding"
                );
                item["citation"] = json!(format!("[[{n}]]"));
            }
            Ok(response)
        }
        Some("stage") => {
            state.stage(
                serde_json::from_value(request["index"].clone())?,
                &request["response"],
            );
            Ok(Value::Null)
        }
        Some("commit") => {
            state.commit();
            Ok(Value::Null)
        }
        _ => bail!("Unknown harness operation"),
    };
    Ok(match params {
        Ok(p) => json!({"state":state,"params":p}),
        Err(e) => json!({"state":state,"error":e.to_string()}),
    })
}
