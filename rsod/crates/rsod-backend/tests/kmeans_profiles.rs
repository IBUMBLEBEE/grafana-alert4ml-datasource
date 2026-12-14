//! Fixed-window profile comparison. Never train on evaluation labels or
//! convert missing context / incomplete warmup into normal predictions.
use rsod_core::{DetectRequest, Detector, TimeSeriesInput};
use rsod_kmeans::KmeansEngine;
use rsod_utils::eval::{read_testdata_csv, AnomalyMetrics};
use serde_json::json;

#[test]
fn compare_profiles_on_fixed_labelled_ranges() {
    for (prefix, series, step) in [
        ("realKnownCause/p7d", "nyc_taxi", 1800),
        ("realAWSCloudwatch/p24h", "ec2_53ea38", 300),
        ("realAWSCloudwatch/p24h", "rds_cc0c53", 300),
        ("realAWSCloudwatch/p24h", "rds_e47b3b", 300),
    ] {
        let (ht, hv, hl) = read_testdata_csv(&format!("{prefix}_clean_hist_{series}.csv"));
        let (ts, values, labels) = read_testdata_csv(&format!("{prefix}_anom_curr_{series}.csv"));
        assert!(hl.iter().all(|l| *l == 0));
        assert_eq!(ht.last().unwrap() + step as f64, ts[0]);
        assert!(labels.contains(&1));
        for (name, params) in [
            ("legacy", json!({"seed":42})),
            (
                "quorum",
                json!({"seed":42,"v2":{"profile":"legacy","scoring":"legacy"}}),
            ),
            ("balanced", json!({"seed":42,"v2":{}})),
            ("seasonal", json!({"seed":42,"v2":{"profile":"seasonal"}})),
            (
                "adaptive",
                json!({"seed":42,"v2":{"scoring":"adaptive","confirmPoints":2,"windowPoints":3}}),
            ),
        ] {
            let req = DetectRequest {
                storage: None,
                uuid: format!("replay-{series}-{name}"),
                current: TimeSeriesInput::new(&ts, &values),
                history: TimeSeriesInput::new(&ht, &hv),
                interval_ms: step * 1000,
                hyper_params: params,
                cancelled: None,
            };
            let out = KmeansEngine.detect(&req).unwrap().result;
            let hot = KmeansEngine.detect(&req).unwrap().result;
            assert_eq!(out.anomalies, hot.anomalies);
            assert_eq!(out.validity, hot.validity);
            let scores = out.scores.unwrap();
            let hot_scores = hot.scores.unwrap();
            let validity = out.validity.unwrap();
            assert_eq!(validity.len(), labels.len());
            let mut predicted = vec![];
            let mut observed = vec![];
            let mut delays = Vec::new();
            let mut start = None;
            for (i, &label) in labels.iter().enumerate() {
                assert_eq!(out.timestamps[i], (ts[i] * 1000.) as i64);
                assert_eq!(scores[i].to_bits(), hot_scores[i].to_bits());
                if label == 0 {
                    start = None;
                } else if start.is_none() {
                    start = Some(ts[i]);
                    delays.push(None);
                }
                if !validity[i] {
                    continue;
                }
                assert!((0.0..=100.).contains(&scores[i]));
                predicted.push(out.anomalies[i]);
                observed.push(label);
                if let Some(t) = start.filter(|_| out.anomalies[i] == 1.) {
                    delays
                        .last_mut()
                        .unwrap()
                        .get_or_insert(((ts[i] - t) / 60.) as i64);
                }
            }
            if series == "rds_e47b3b" {
                assert!(
                    predicted.is_empty(),
                    "short history must not produce normal signals"
                );
                continue;
            }
            // Derive validity from the source grid, independently of the feature code.
            // A gap also removes the matching time on the following day.
            let available: std::collections::HashSet<_> =
                ht.iter().chain(&ts).map(|&t| t as i64).collect();
            for (i, &t) in ts.iter().enumerate() {
                let expected = (0..=8).all(|lag| available.contains(&(t as i64 - lag * step)))
                    && (name != "seasonal" || available.contains(&(t as i64 - 86400)));
                assert_eq!(validity[i], expected, "{series} {name} {i}");
            }
            let m = AnomalyMetrics::compute(&predicted, &observed);
            println!("{series} {name} valid={}/{} TP={} FP={} FN={} P={:.4} R={:.4} F1={:.4} delay_min={delays:?}",
                predicted.len(),ts.len(),m.true_positives,m.false_positives,m.false_negatives,m.precision,m.recall,m.f1);
        }
    }
}
