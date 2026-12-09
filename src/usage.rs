//! Upstream `X-YDC-Usage` header parser and lossless multi-call billing aggregator.

use serde_json::{Map, Value, json};

/// Parses an upstream `X-YDC-Usage` header JSON string when `v` (number) and `usage` (array) are valid.
pub fn parse_billed_usage_header(raw: Option<&str>) -> Option<Value> {
    let raw = raw?.trim();
    if raw.is_empty() {
        return None;
    }
    let parsed: Value = serde_json::from_str(raw).ok()?;
    let obj = parsed.as_object()?;
    if obj.get("v")?.as_number().is_some() && obj.get("usage")?.is_array() {
        Some(parsed)
    } else {
        None
    }
}

/// Sums per-SKU `count` lines, sums `estimated_cost_usd`, and merges `pricing` across parallel calls.
pub fn merge_billed_usage(items: &[Option<Value>]) -> Option<Value> {
    let valid: Vec<&Value> = items.iter().filter_map(Option::as_ref).collect();
    if valid.is_empty() {
        return None;
    }
    if valid.len() == 1 {
        return Some(valid[0].clone());
    }

    let mut sku_order: Vec<String> = Vec::new();
    let mut sku_counts: Map<String, Value> = Map::new();
    let mut passthrough: Vec<Value> = Vec::new();
    let mut cost_sum = 0.0f64;
    let mut has_cost = false;
    let mut merged_pricing = Map::new();
    let mut has_pricing = false;

    for b in &valid {
        let Some(obj) = b.as_object() else { continue };
        if let Some(c) = obj.get("estimated_cost_usd").and_then(Value::as_f64)
            && c.is_finite()
        {
            cost_sum += c;
            has_cost = true;
        }
        if let Some(pr) = obj.get("pricing").and_then(Value::as_object) {
            for (k, v) in pr {
                merged_pricing.insert(k.clone(), v.clone());
            }
            has_pricing = true;
        }
        if let Some(lines) = obj.get("usage").and_then(Value::as_array) {
            for line in lines {
                if let Some(lobj) = line.as_object()
                    && let (Some(sku), Some(cnt)) = (
                        lobj.get("sku").and_then(Value::as_str),
                        lobj.get("count").and_then(Value::as_f64),
                    )
                {
                    if !sku_counts.contains_key(sku) {
                        sku_order.push(sku.to_string());
                    }
                    let prev = sku_counts.get(sku).and_then(Value::as_f64).unwrap_or(0.0);
                    let next = prev + cnt;
                    if (next - next.round()).abs() < 1e-9 {
                        sku_counts.insert(sku.to_string(), json!(next.round() as i64));
                    } else {
                        sku_counts.insert(sku.to_string(), json!(next));
                    }
                    continue;
                }
                passthrough.push(line.clone());
            }
        }
    }

    let mut aggregated_lines = Vec::new();
    for sku in sku_order {
        if let Some(cnt) = sku_counts.remove(&sku) {
            aggregated_lines.push(json!({ "sku": sku, "count": cnt }));
        }
    }
    aggregated_lines.extend(passthrough);

    let v_val = valid[0].get("v").cloned().unwrap_or_else(|| json!(1));
    let mut out = Map::new();
    out.insert("v".to_string(), v_val);
    out.insert("usage".to_string(), Value::Array(aggregated_lines));
    if has_cost {
        let rounded = (cost_sum * 1_000_000.0).round() / 1_000_000.0;
        out.insert("estimated_cost_usd".to_string(), json!(rounded));
    }
    if has_pricing {
        out.insert("pricing".to_string(), Value::Object(merged_pricing));
    }
    Some(Value::Object(out))
}

/// Builds the `you/usage` metadata object attached to `_meta["you/usage"]`.
pub fn build_you_usage_meta(
    sku: &str,
    results_returned: usize,
    extraction_mode: Option<&str>,
    extraction_source: Option<&str>,
    pages_extracted: Option<usize>,
    billed: Option<Value>,
) -> Value {
    let mut usage = Map::new();
    usage.insert("sku".to_string(), json!(sku));
    usage.insert("results_returned".to_string(), json!(results_returned));
    if let Some(em) = extraction_mode {
        usage.insert("extraction_mode".to_string(), json!(em));
    }
    if let Some(es) = extraction_source {
        usage.insert("extraction_source".to_string(), json!(es));
    }
    if let Some(pe) = pages_extracted {
        usage.insert("pages_extracted".to_string(), json!(pe));
    }
    if let Some(b) = billed {
        usage.insert("billed".to_string(), b);
    }
    Value::Object(usage)
}
