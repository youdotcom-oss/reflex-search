//! Caller-specific extraction calibration. Never use validation labels to choose a neighbor.
use super::*;
use crate::judge::ExtractionRule;
use serde_json::Value;
use std::collections::{BTreeMap, HashSet};

#[cfg(test)]
mod tests;

type Case = EncodedCalibrationCase;

#[derive(Clone, Copy, Default, Serialize)]
struct Metrics {
    correct: usize,
    positives_kept: usize,
    negatives_rejected: usize,
    accepted: usize,
    brier: f64,
}

impl Metrics {
    fn measure<'a>(
        rows: impl Iterator<Item = (&'a Case, ExtractionRule, Option<&'a VerifiedReflexAdapter>)>,
        floor: f64,
    ) -> Self {
        let mut m = Self::default();
        let mut n = 0;
        for (case, rule, adapter) in rows {
            n += 1;
            let raw = apply_adapter_prob_shift(
                case.p_base,
                Some(&case.z),
                adapter.and_then(|a| a.extract_relevance.as_ref()),
                adapter,
            );
            let score = rule.score(
                raw,
                adapter
                    .and_then(|a| a.policy.bare_root_min_score)
                    .unwrap_or(0.65),
                adapter
                    .and_then(|a| a.policy.doc_meets_intent_floor)
                    .unwrap_or(floor),
            );
            m.accepted += usize::from(score.meets_intent);
            m.positives_kept += usize::from(case.outcome && score.meets_intent);
            m.negatives_rejected += usize::from(!case.outcome && !score.meets_intent);
            m.brier += (score.intent_match_score - f64::from(case.outcome)).powi(2);
        }
        m.correct = m.positives_kept + m.negatives_rejected;
        m.brier /= n as f64;
        m
    }

    fn safe(self, controls: [Self; 2], n: usize, require_gain: bool) -> bool {
        self.accepted.abs_diff(controls[0].accepted) * 100 <= n * 3
            && controls.iter().all(|c| {
                self.positives_kept >= c.positives_kept
                    && self.negatives_rejected >= c.negatives_rejected
                    && self.brier <= c.brier + 1e-10
                    && (!require_gain || self.correct * 100 >= c.correct * 100 + n)
            })
    }

    fn better(self, other: Self) -> bool {
        self.correct > other.correct
            || (self.correct == other.correct && self.brier < other.brier - 1e-10)
    }
}

struct Directions {
    dense: Vec<f32>,
    sparse: Vec<f32>,
}

impl Directions {
    fn fit(train: &[&Case]) -> Self {
        let dense = fit_directional_logistic_residual(train);
        let mut groups = BTreeMap::new();
        let mut mean = vec![0.; STATE_DIM];
        for &case in train {
            groups
                .entry(&case.group_id)
                .or_insert_with(Vec::new)
                .push(case);
            for (v, z) in mean.iter_mut().zip(&case.z) {
                *v += z * case.weight as f32;
            }
        }
        // Contrast positive and negative siblings within each root. Give each mixed
        // root one vote and shrink per-coordinate variance toward the pooled variance.
        let mut sums = vec![0.; STATE_DIM];
        let mut squares = vec![0.; STATE_DIM];
        let mut count = 0;
        for group in groups.values() {
            let mut mass = [0.; 2];
            let mut weighted = [vec![0.; STATE_DIM], vec![0.; STATE_DIM]];
            for row in group {
                let k = usize::from(row.outcome);
                let weight = row.weight * (k as f64 - row.p_base).abs();
                mass[k] += weight;
                for (v, z) in weighted[k].iter_mut().zip(&row.z) {
                    *v += weight * f64::from(*z);
                }
            }
            if mass.contains(&0.) {
                continue;
            }
            count += 1;
            for j in 0..STATE_DIM {
                let d = weighted[1][j] / mass[1] - weighted[0][j] / mass[0];
                sums[j] += d;
                squares[j] += d * d;
            }
        }
        let mut sparse = vec![0.; STATE_DIM];
        if count >= 5 {
            let n = count as f64;
            for (sq, s) in squares.iter_mut().zip(&sums) {
                *sq = (*sq - s * s / n).max(0.);
            }
            let pooled = squares.iter().sum::<f64>() / ((n - 1.) * STATE_DIM as f64);
            for (s, sq) in sums.iter_mut().zip(squares) {
                *s /= (sq + 8. * pooled + 1e-12).sqrt();
            }
            let mut indices: Vec<_> = (0..STATE_DIM).collect();
            indices.sort_by(|&i, &j| sums[j].abs().total_cmp(&sums[i].abs()));
            for &j in &indices[..32] {
                sparse[j] = sums[j] as f32;
            }
            let proj = dot768(&sparse, &mean) / dot768(&mean, &mean).max(1e-12);
            for (v, m) in sparse.iter_mut().zip(mean) {
                *v -= m * proj as f32;
            }
            let norm = dot768(&sparse, &sparse).sqrt().max(1e-12);
            for v in &mut sparse {
                *v /= norm as f32;
            }
        }
        Self { dense, sparse }
    }

    fn candidate(
        &self,
        template: &ReflexAdapterWirePayload,
        [dense, sparse, temp, floor]: [f64; 4],
    ) -> ReflexAdapterWirePayload {
        let w = self
            .dense
            .iter()
            .zip(&self.sparse)
            .map(|(d, s)| *d * dense as f32 + *s * sparse as f32)
            .collect();
        let (q, scale) = encode_int8_vec(&clamp_vec_norm(w, 1.245));
        let mut wire = template.clone();
        wire.extract_relevance = Some(WireHeadShift {
            delta_b: Some(0.),
            temp_scale: Some(temp),
            w_f16: None,
            q_i8: Some(q),
            q_scale: Some(scale),
        });
        wire.policy
            .get_or_insert_with(Default::default)
            .doc_meets_intent_floor = Some(floor);
        wire
    }
}

fn sufficient<'a>(rows: impl Iterator<Item = &'a Case>) -> bool {
    let mut groups = HashSet::new();
    let mut counts = [0; 2];
    for row in rows {
        groups.insert(&row.group_id);
        counts[usize::from(row.outcome)] += 1;
    }
    groups.len() >= 10 && counts.iter().sum::<usize>() >= 60 && counts.iter().all(|&n| n >= 5)
}

pub(super) fn select(
    id: &str,
    cal: &Value,
    floor: f64,
    kid: &str,
    fit: &[Case],
    rules: &[ExtractionRule],
    validation: &[(Case, ExtractionRule)],
) -> Result<(Value, Option<ReflexAdapterWirePayload>)> {
    let mut report = json!({"caller_model":id,"fit_cases":fit.len(),"validation_cases":validation.len(),"status":"insufficient_fit"});
    ensure!(
        find_preset(id).is_none_or(|p| p.slug == id),
        "use exact caller slug"
    );
    let incumbent = resolve_artifact_model_adapter(Some(cal), id);
    let base = incumbent.as_ref();
    if !sufficient(fit.iter()) {
        return Ok((report, None));
    }
    let (pos, neg): (Vec<_>, Vec<_>) = (0..fit.len()).partition(|&i| fit[i].outcome);
    let folds = assign_group_stratified_folds(fit, &pos, &neg);
    let mut directions = Vec::new();
    for fold in 0..5 {
        let train: Vec<_> = fit
            .iter()
            .zip(&folds)
            .filter_map(|(x, &f)| (f != fold).then_some(x))
            .collect();
        if !train.iter().any(|x| x.outcome) || !train.iter().any(|x| !x.outcome) {
            report["status"] = json!("missing_training_class");
            return Ok((report, None));
        }
        directions.push(Directions::fit(&train));
    }
    let mut template =
        make_identity_wire("calibrated-extraction", CURRENT_ENCODER_FINGERPRINT, kid);
    let policy = base.map(|a| &a.policy);
    template.policy = Some(AdapterPolicyWire {
        bare_root_min_score: policy.and_then(|p| p.bare_root_min_score),
        bm25_secondary_peak_ratio: policy.and_then(|p| p.bm25_secondary_peak_ratio),
        ..Default::default()
    });
    let controls = [None, base].map(|ad| {
        Metrics::measure(
            fit.iter().enumerate().map(|(i, x)| (x, rules[i], ad)),
            floor,
        )
    });
    let mut settings = [
        0.,
        0.,
        1.,
        policy
            .and_then(|p| p.doc_meets_intent_floor)
            .unwrap_or(floor),
    ];
    let mut best = controls[1];
    let mut path = vec![];
    let strengths = vec![0., 0.25, 0.5, 0.75, 1., 1.5];
    let grids = [
        strengths.clone(),
        strengths,
        vec![0.8, 0.9, 1., 1.1, 1.2, 1.35, 1.5, 1.65],
        (38..=62).map(|v| f64::from(v) / 100.).collect(),
    ];
    for _ in 0..8 {
        let start = settings;
        for (axis, grid) in grids.iter().enumerate() {
            for &value in grid {
                if value == start[axis] {
                    continue;
                }
                let mut next = start;
                next[axis] = value;
                let adapters = directions
                    .iter()
                    .map(|d| parse_wire_payload(d.candidate(&template, next)))
                    .collect::<Result<Vec<_>>>()?;
                let score = Metrics::measure(
                    fit.iter()
                        .enumerate()
                        .map(|(i, x)| (x, rules[i], Some(&adapters[folds[i]]))),
                    floor,
                );
                if score.safe(controls, fit.len(), false) && score.better(best) {
                    best = score;
                    settings = next;
                }
            }
        }
        if settings == start {
            break;
        }
        path.push(settings);
    }
    report["discovery"] = json!({"folds":5,"identity":controls[0],"incumbent":controls[1],"candidate":best,"path":path});
    if !best.safe(controls, fit.len(), true) {
        report["status"] = json!("no_discovery_gain");
        return Ok((report, None));
    }
    if !sufficient(validation.iter().map(|x| &x.0)) {
        report["status"] = json!("insufficient_validation");
        return Ok((report, None));
    }
    let winner = Directions::fit(&fit.iter().collect::<Vec<_>>()).candidate(&template, settings);
    let parsed = parse_wire_payload(winner.clone())?;
    let [identity, incumbent, candidate] = [None, base, Some(&parsed)]
        .map(|ad| Metrics::measure(validation.iter().map(|(x, r)| (x, *r, ad)), floor));
    let passed = candidate.safe([identity, incumbent], validation.len(), true);
    report["validation"] = json!({"identity":identity,"incumbent":incumbent,"candidate":candidate});
    report["status"] = json!(if passed {
        "passed"
    } else {
        "validation_rejected"
    });
    Ok((report, passed.then_some(winner)))
}
