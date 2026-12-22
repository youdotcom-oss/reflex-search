use super::*;
use crate::{
    consolidated::Gate2Context,
    pipeline::ToolWireResponse,
    s1_engine::S1Engine,
    schemas::{CalibrateDocKind, CalibrateInput, CalibrateTarget, CalibrationSplit},
};
use serde_json::Value;
use std::collections::HashSet;

#[test]
fn branch_cap_signed_scope() {
    for n in [0, 1, 2, 3] {
        let fp = "d0:test";
        let mut w = make_identity_wire("personal", fp, "k1");
        w.policy = Some(serde_json::from_value(json!({"covered_branch":[1,n]})).unwrap());
        let token = sign_reflex_adapter_token(&w, "local-only").unwrap();
        match verify_reflex_adapter_token_for_fingerprint(&token, "local-only", "k1", fp) {
            VerifyAdapterOutcome::Ok(a) => assert!(!a.is_identity() && n <= 2),
            VerifyAdapterOutcome::Invalid { .. } => assert!(n > 2),
        }
    }
}

#[cfg(test)]
#[test]
fn climb_cap_signed_scope() {
    for n in [349, 350, 612, 850, 851] {
        let fp = "d0:test";
        let mut w = make_identity_wire("climb", fp, "k1");
        w.policy = Some(serde_json::from_value(json!({"early_worth_milli":[600,n,605]})).unwrap());
        let token = sign_reflex_adapter_token(&w, "local-only").unwrap();
        match verify_reflex_adapter_token_for_fingerprint(&token, "local-only", "k1", fp) {
            VerifyAdapterOutcome::Ok(a) => assert!(!a.is_identity() && (350..=850).contains(&n)),
            VerifyAdapterOutcome::Invalid { .. } => assert!(!(350..=850).contains(&n)),
        }
    }
}

#[test]
fn focused_cap_signed_scope() {
    let fp = "d0:fixture";
    for n in [0, 1, 2, 3] {
        let mut w = make_identity_wire("focus", fp, "k1");
        w.policy = Some(serde_json::from_value(json!({"focused_read_cap":n})).unwrap());
        let t = sign_reflex_adapter_token(&w, "local-only").unwrap();
        assert!(t.len() < 4096);
        match verify_reflex_adapter_token_for_fingerprint(&t, "local-only", "k1", fp) {
            VerifyAdapterOutcome::Ok(a) => {
                assert!((1..=2).contains(&n));
                assert!(!a.is_identity());
            }
            VerifyAdapterOutcome::Invalid { .. } => assert!(!(1..=2).contains(&n)),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Hit {
    context: Gate2Context,
    candidate_id: String,
}

pub(crate) fn calibrate(e: &S1Engine, input: CalibrateInput) -> Result<ToolWireResponse> {
    let start = std::time::Instant::now();
    let fp = expected_fingerprint_for_artifact(Some(e.artifact_calibration()));
    ensure!(
        fp.starts_with("d0:") && (1..=300).contains(&input.cases.len()),
        "consolidated calibration requires direct grouped cases only"
    );
    let caller = input.caller_model.as_deref();
    if let Some(id) = caller {
        ensure!(
            input.target == CalibrateTarget::ExtractRelevance,
            "caller_model requires extract_relevance"
        );
        ensure!(
            !id.is_empty() && id.len() <= 128 && !id.chars().any(char::is_whitespace),
            "invalid caller_model"
        );
    }
    let mut cases = Vec::new();
    let mut rules = Vec::new();
    let mut validation = Vec::new();
    let mut groups = HashMap::new();
    let mut documents = HashMap::new();
    let mut seen = HashSet::new();
    let mut owners = HashMap::new();
    let mut cache = HashMap::new();
    for row in &input.cases {
        let group = row.group_id.trim();
        ensure!(!group.is_empty(), "consolidated group required");
        ensure!(
            caller.is_some() || row.split == CalibrationSplit::Fit,
            "validation requires caller_model"
        );
        ensure!(
            *groups.entry(group).or_insert(row.split) == row.split,
            "group crosses splits"
        );
        ensure!(
            row.text.len() <= 131072 && row.weight.is_none_or(|w| (0.1..=5.).contains(&w)),
            "case bounds"
        );
        let mut rule = None;
        let (z, p_base) = match (input.target, row.doc_kind) {
            (CalibrateTarget::WorthReading, CalibrateDocKind::SearchHit) => {
                let Hit {
                    context: c,
                    candidate_id,
                } = serde_json::from_str(&row.text)
                    .context("expected consolidated context and candidate_id")?;
                let n = c.candidates.len();
                let mut ids = HashSet::new();
                ensure!(
                    (1..=16).contains(&n)
                        && !c.summary_text.trim().is_empty()
                        && c.candidates.iter().all(|x| !x.id.is_empty()
                            && ids.insert(&x.id)
                            && !x.line.trim().is_empty()),
                    "invalid fused list"
                );
                let idx = c
                    .candidates
                    .iter()
                    .position(|x| x.id == candidate_id && x.is_web && x.finalist)
                    .context("unknown finalist")?;
                let key = serde_json::to_string(&c)?;
                ensure!(
                    *owners.entry(key.clone()).or_insert(group) == group
                        && seen.insert((key.clone(), candidate_id)),
                    "duplicate or split fused state"
                );
                if !cache.contains_key(&key) {
                    cache.insert(key.clone(), e.consolidated_outputs(&c)?);
                }
                let out = &cache[&key];
                ensure!(out.rank.len() == n, "missing raw worth");
                (out.span_embeddings[idx].clone(), out.rank[idx].1 as f64)
            }
            (CalibrateTarget::ExtractRelevance, CalibrateDocKind::ExtractedDoc) => {
                let d: crate::judge::DocToScore = serde_json::from_str(&row.text)?;
                ensure!(
                    d.extracted
                        && !d.markdown.trim().is_empty()
                        && !d.document_intent.trim().is_empty(),
                    "expected successful extraction with displayed Markdown and intent"
                );
                let text = crate::judge::extraction_text(&d);
                ensure!(
                    seen.insert((text.clone(), String::new())),
                    "duplicate extraction"
                );
                if caller.is_some() {
                    let url = url::Url::parse(d.url.trim()).context("invalid document URL")?;
                    ensure!(
                        matches!(url.scheme(), "https" | "http")
                            && url.has_host()
                            && url.username().is_empty()
                            && url.password().is_none(),
                        "invalid document URL"
                    );
                    let key = crate::search::dedupe_url_key(url.as_str());
                    let owner = documents.entry(key).or_insert((row.split, group));
                    ensure!(owner.0 == row.split, "document crosses splits");
                    ensure!(
                        owner.1 == group,
                        "document crosses groups; keep all intents in one group"
                    );
                    rule = Some(crate::judge::ExtractionRule::for_doc(&d));
                }
                crate::judge::extraction_features(e, &text)
                    .context("missing extraction features")?
            }
            _ => bail!("unsupported consolidated target or kind"),
        };
        ensure!(
            z.len() == 768 && z.iter().all(|x| x.is_finite()) && p_base.is_finite(),
            "bad activation"
        );
        let case = EncodedCalibrationCase {
            z,
            p_base,
            outcome: row.outcome,
            weight: row.weight.unwrap_or(1.),
            group_id: Some(group.into()),
        };
        match row.split {
            CalibrationSplit::Fit => {
                cases.push(case);
                rules.extend(rule);
            }
            CalibrationSplit::Validation => {
                validation.push((case, rule.context("expected extraction rule")?))
            }
        }
    }
    let (pos, neg): (Vec<_>, Vec<_>) = (0..cases.len()).partition(|&i| cases[i].outcome);
    let mut token = None;
    let mut report = Value::Null;
    let kid = resolve_adapter_active_kid();
    let target = input.target.as_str();
    let candidate = if let Some(id) = caller {
        let (cv, winner) = super::climb::select(
            id,
            e.artifact_calibration(),
            e.extract_meets_intent_floor().unwrap_or(0.42),
            &kid,
            &cases,
            &rules,
            &validation,
        )?;
        report = cv;
        winner
    } else if cases.len() >= 60 && groups.len() >= 10 && pos.len() >= 5 && neg.len() >= 5 {
        let (cv, passed) = cross_validate(&cases, &pos, &neg, target, fp, &kid)?;
        report = cv;
        passed.then(|| fit(&cases.iter().collect::<Vec<_>>(), target, fp, &kid))
    } else {
        None
    };
    if let Some(wire) = candidate {
        let t = sign_reflex_adapter_token(&wire, &resolve_adapter_hmac_secret())?;
        ensure!(t.len() < 4096, "token size");
        token = Some(t);
    }
    let out = json!({"graduated":token.is_some(),"adapter_token":token,"byte_length":token.as_ref().map(String::len),"encoder_fingerprint":fp,"kid":kid,"cv_report":report,"cases":input.cases.len(),"groups":groups.len(),"target":target,"schema_version":"d0-v1"});
    let meta = json!({"you/reflex":{"schema_version":"d0-v1","s1_latency_ms":start.elapsed().as_millis()}});
    Ok(ToolWireResponse {
        is_error: false,
        content: vec![out.to_string()],
        structured_content: Some(out),
        meta: meta.as_object().cloned(),
        prune_events: vec![],
    })
}
fn fit(
    train: &[&EncodedCalibrationCase],
    target: &str,
    fp: &str,
    kid: &str,
) -> ReflexAdapterWirePayload {
    let (q, s) = encode_int8_vec(&fit_directional_logistic_residual(train));
    let shift = WireHeadShift {
        delta_b: Some(0.),
        temp_scale: Some(1.),
        w_f16: None,
        q_i8: Some(q),
        q_scale: Some(s),
    };
    let mut w = make_identity_wire("d0-calibrated", fp, kid);
    if target == "worth_reading" {
        w.worth_reading = Some(shift)
    } else {
        w.extract_relevance = Some(shift)
    }
    w
}
fn cross_validate(
    cases: &[EncodedCalibrationCase],
    pos: &[usize],
    neg: &[usize],
    target: &str,
    fp: &str,
    kid: &str,
) -> Result<(Value, bool)> {
    let folds = assign_group_stratified_folds(cases, pos, neg);
    let mut pairs = vec![];
    let mut deltas = HashMap::new();
    let mut b = 0.;
    let mut a = 0.;
    for fold in 0..5 {
        let train: Vec<_> = cases
            .iter()
            .enumerate()
            .filter(|(i, _)| folds[*i] != fold)
            .map(|(_, r)| r)
            .collect();
        ensure!(
            train.iter().any(|r| r.outcome) && train.iter().any(|r| !r.outcome),
            "missing training class"
        );
        let ad = parse_wire_payload(fit(&train, target, fp, kid))?;
        for (i, r) in cases.iter().enumerate().filter(|(i, _)| folds[*i] == fold) {
            let p = apply_adapter_prob_shift(
                r.p_base,
                Some(&r.z),
                ad.worth_reading.as_ref().or(ad.extract_relevance.as_ref()),
                Some(&ad),
            );
            let y = if r.outcome { 1. } else { 0. };
            let base = (r.p_base - y).powi(2);
            let new = (p - y).powi(2);
            b += base;
            a += new;
            pairs.push((p, y));
            *deltas
                .entry(cases[i].group_id.as_deref().unwrap())
                .or_insert(0.) += new - base;
        }
    }
    pairs.sort_by(|x, y| x.0.total_cmp(&y.0));
    let n = pairs.len();
    let ece = (0..10)
        .map(|i| {
            pairs[i * n / 10..(i + 1) * n / 10]
                .iter()
                .map(|(p, y)| p - y)
                .sum::<f64>()
                .abs()
        })
        .sum::<f64>()
        / n as f64;
    let wins = deltas.values().filter(|&&v| v < -1e-4).count();
    let wilson = wilson_lower_bound_95(wins, deltas.len());
    let delta = (a - b) / n as f64;
    Ok((
        json!({"folds":5,"brier_base":b/n as f64,"brier_adapted":a/n as f64,"brier_delta":delta,"ece_adapted":ece,"root_wins":wins,"wilson_lower_95":wilson}),
        delta <= -0.003 && ece <= 0.08 && wilson >= 0.52,
    ))
}

#[test]
fn grouped_quantized_gate_handles_signal_and_identity() {
    let mut cases: Vec<_> = (0..100)
        .map(|i| {
            let outcome = i % 2 == 0;
            let mut z = vec![0.; 768];
            z[0] = if outcome { 1. } else { -1. };
            EncodedCalibrationCase {
                z,
                p_base: if outcome { 0.89 } else { 0.11 },
                outcome,
                weight: 1.,
                group_id: Some(format!("root{}", i / 2)),
            }
        })
        .collect();
    let (pos, neg): (Vec<_>, Vec<_>) = (0..100).partition(|&i| cases[i].outcome);
    let folds = assign_group_stratified_folds(&cases, &pos, &neg);
    assert!(folds.as_chunks::<2>().0.iter().all(|f| f[0] == f[1]));
    for target in ["worth_reading", "extract_relevance"] {
        let (cv, ok) = cross_validate(&cases, &pos, &neg, target, "d0:unit", "test").unwrap();
        assert!(ok, "{cv}");
    }
    for x in &mut cases {
        x.z[0] = 1.;
    }
    assert!(
        !cross_validate(&cases, &pos, &neg, "worth_reading", "d0:unit", "test")
            .unwrap()
            .1
    );
}
