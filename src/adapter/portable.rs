//! Portable corrections are untrusted scoring inputs, not authenticated preset payloads.
use super::*;
use crate::schemas::CalibrateTarget;

const PREFIX: &str = "rxp1.";
const LIMIT: usize = 4096;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Correction {
    encoder_fingerprint: String,
    target: CalibrateTarget,
    q_i8: String,
    q_scale: f64,
    temp_scale: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    doc_meets_intent_floor: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    bare_root_min_score: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    bm25_secondary_peak_ratio: Option<f64>,
}

pub(super) fn encode(wire: ReflexAdapterWirePayload) -> Result<String> {
    let (target, head) = match (wire.extract_relevance, wire.worth_reading) {
        (Some(head), None) => (CalibrateTarget::ExtractRelevance, head),
        (None, Some(head)) => (CalibrateTarget::WorthReading, head),
        _ => bail!("expected one calibrated head"),
    };
    let policy = wire.policy.unwrap_or_default();
    let data = Correction {
        encoder_fingerprint: wire.encoder_fingerprint,
        target,
        q_i8: head.q_i8.context("missing calibrated direction")?,
        q_scale: head.q_scale.context("missing calibrated scale")?,
        temp_scale: head.temp_scale.unwrap_or(1.),
        doc_meets_intent_floor: policy.doc_meets_intent_floor,
        bare_root_min_score: policy.bare_root_min_score,
        bm25_secondary_peak_ratio: policy.bm25_secondary_peak_ratio,
    };
    let token = format!("{PREFIX}{}", B64_URL.encode(serde_json::to_vec(&data)?));
    ensure!(token.len() < LIMIT, "oversized correction");
    Ok(token)
}

impl Correction {
    fn into_adapter(self) -> Result<VerifiedReflexAdapter> {
        let extraction = self.target == CalibrateTarget::ExtractRelevance;
        ensure!(self.q_i8.len() == STATE_DIM * 4 / 3 && (0.0..=0.01).contains(&self.q_scale));
        let w = decode_int8_vec(&self.q_i8, self.q_scale, STATE_DIM)?;
        ensure!((0.8..=1.65).contains(&self.temp_scale));
        for (value, low, high) in [
            (self.doc_meets_intent_floor, 0.38, 0.62),
            (self.bare_root_min_score, 0.50, 0.85),
            (self.bm25_secondary_peak_ratio, 0.35, 0.85),
        ] {
            ensure!(value.is_none_or(|v| extraction && (low..=high).contains(&v)));
        }
        let head = ParsedHeadShift {
            delta_b: 0.,
            temp_scale: self.temp_scale,
            w: Some(clamp_vec_norm(w, 1.25)),
        };
        let (worth_reading, extract_relevance) = if extraction {
            (None, Some(head))
        } else {
            (Some(head), None)
        };
        Ok(VerifiedReflexAdapter {
            encoder_fingerprint: self.encoder_fingerprint,
            preset_slug: "custom".into(),
            nn_floor: 0.,
            centroids: vec![],
            worth_reading,
            extract_relevance,
            next_step_stop: None,
            set_shape: None,
            policy: ParsedAdapterPolicy {
                doc_meets_intent_floor: self.doc_meets_intent_floor,
                bare_root_min_score: self.bare_root_min_score,
                bm25_secondary_peak_ratio: self.bm25_secondary_peak_ratio,
                ..Default::default()
            },
        })
    }
}

pub(super) fn resolve(token: &str, cal: Option<&serde_json::Value>) -> ResolvedInboundAdapter {
    let invalid = |stale| ResolvedInboundAdapter {
        adapter: resolve_artifact_consensus_adapter(cal),
        explicit: false,
        stale,
        warning: Some(
            if stale {
                "Incompatible portable adapter; using base heads."
            } else {
                "Invalid portable adapter; using base heads."
            }
            .into(),
        ),
    };
    let Some(data) = token
        .strip_prefix(PREFIX)
        .filter(|_| token.len() < LIMIT)
        .and_then(|s| B64_URL.decode(s).ok())
        .and_then(|bytes| serde_json::from_slice::<Correction>(&bytes).ok())
    else {
        return invalid(false);
    };
    if data.encoder_fingerprint != CURRENT_ENCODER_FINGERPRINT
        || data.encoder_fingerprint != expected_fingerprint_for_artifact(cal)
    {
        return invalid(true);
    }
    match data.into_adapter() {
        Ok(ad) => ResolvedInboundAdapter {
            adapter: Some(with_consensus_set_shape(ad, cal)),
            explicit: true,
            stale: false,
            warning: None,
        },
        Err(_) => invalid(false),
    }
}
