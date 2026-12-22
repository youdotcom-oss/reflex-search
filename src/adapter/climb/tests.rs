use super::*;
use crate::judge::DocToScore;

fn rule() -> ExtractionRule {
    ExtractionRule::for_doc(&DocToScore {
        url: "https://example.org/article".into(),
        title: "Report".into(),
        markdown: "Report text".into(),
        extracted: true,
        document_intent: "Find the deadline".into(),
    })
}

fn panel(prefix: &str) -> Vec<Case> {
    (0..100)
        .map(|i| {
            let outcome = i % 2 == 0;
            let mut z = vec![0.; STATE_DIM];
            z[0] = if outcome { 1. } else { -1. };
            Case {
                z,
                p_base: if i < 4 {
                    0.5
                } else if outcome {
                    0.8
                } else {
                    0.2
                },
                outcome,
                weight: 1.,
                group_id: Some(format!("{prefix}-{}", i / 2)),
            }
        })
        .collect()
}

#[test]
fn validation_can_veto_but_never_pick_the_head() {
    let fit = panel("train");
    let rules = vec![rule(); 100];
    let mut held: Vec<_> = panel("held").into_iter().map(|x| (x, rule())).collect();
    let run = |data: &[(Case, ExtractionRule)]| {
        select("reader", &json!({}), 0.46, &fit, &rules, data).unwrap()
    };
    let (report, wire) = run(&held);
    let wire = wire.unwrap_or_else(|| panic!("{report}"));
    assert_eq!(report["validation"]["candidate"]["correct"], 100);
    assert_eq!(report["validation"]["identity"]["correct"], 98);
    let token = portable::encode(wire.clone()).unwrap();
    assert!(token.len() < 4096);
    let route = resolve_adapter(None, None, None, None, Some(&token));
    assert!(route.explicit && route.warning.is_none());
    let ad = route.adapter.unwrap();
    let expected = parse_wire_payload(wire.clone()).unwrap();
    assert_eq!(
        ad.policy.doc_meets_intent_floor,
        expected.policy.doc_meets_intent_floor
    );
    assert_eq!(
        ad.extract_relevance.as_ref().unwrap().w,
        expected.extract_relevance.as_ref().unwrap().w
    );
    assert_eq!(
        ad.extract_relevance.as_ref().unwrap().temp_scale,
        expected.extract_relevance.as_ref().unwrap().temp_scale
    );
    let head = ad.extract_relevance.as_ref().unwrap();
    assert_eq!(head.delta_b, 0.);
    assert!(apply_adapter_prob_shift(0.5, Some(&held[1].0.z), Some(head), Some(&ad)) < 0.46);
    let (missing, none) = run(&held[..12]);
    assert!(none.is_none());
    assert_eq!(missing["status"], "insufficient_validation");
    for (x, _) in &mut held {
        x.outcome = !x.outcome;
    }
    let (rejected, none) = run(&held);
    assert!(none.is_none());
    assert_eq!(rejected["discovery"], report["discovery"]);
    assert_eq!(rejected["status"], "validation_rejected");
    let cal = json!({"model_adapters":{"reader":wire}});
    let (same, none) = select("reader", &cal, 0.46, &fit, &rules, &[]).unwrap();
    assert_eq!(same["discovery"]["incumbent"]["correct"], 100);
    assert_eq!(same["status"], "no_discovery_gain");
    assert!(none.is_none());
}

#[test]
fn extra_rejections_cannot_buy_a_positive_loss_or_large_drift() {
    let baseline = Metrics {
        correct: 80,
        positives_kept: 50,
        negatives_rejected: 30,
        accepted: 70,
        brier: 0.2,
    };
    let controls = [baseline; 2];
    assert!(
        !Metrics {
            correct: 81,
            positives_kept: 49,
            negatives_rejected: 32,
            accepted: 67,
            ..baseline
        }
        .safe(controls, 100, true)
    );
    assert!(
        !Metrics {
            correct: 84,
            negatives_rejected: 34,
            accepted: 66,
            ..baseline
        }
        .safe(controls, 100, true)
    );
    assert!(
        Metrics {
            correct: 81,
            negatives_rejected: 31,
            accepted: 69,
            ..baseline
        }
        .safe(controls, 100, true)
    );
}
