//! Fixed-window comparison using the registered Grafana detectors.
//! Run with cargo test -p rsod-backend --test replay -- --nocapture
use rsod_core::{DetectRequest, DetectionReadiness, DetectionResult, Detector, TimeSeriesInput};
use rsod_utils::eval::{read_testdata_csv, AnomalyMetrics};
use serde_json::json;
use std::time::Instant;

const STEP_MS: i64 = 1_800_000;

fn report(name: &str, labels: &[u8], observed: &[f64], result: &DetectionResult) {
    let warming = result
        .diagnostics
        .as_ref()
        .is_some_and(|d| d.readiness == DetectionReadiness::WarmingUp);
    let mut valid = vec![];
    let mut predictions = vec![];
    let (mut missing, mut warmup, mut invalid) = (0, 0, 0);
    let mut delays = vec![];
    let mut start = None;
    for (i, &label) in labels.iter().enumerate() {
        if label == 1 && start.is_none() {
            start = Some(i);
            delays.push(None);
        } else if label == 0 {
            start = None;
        }
        let prediction = result.anomalies[i];
        if !observed[i].is_finite() {
            missing += 1;
        } else if warming {
            warmup += 1;
        } else if result.validity.as_ref().is_some_and(|v| !v[i])
            || !result.values[i].is_finite()
            || !prediction.is_finite()
        {
            invalid += 1;
        } else {
            valid.push(label);
            predictions.push(prediction);
            if let Some(first) = start.filter(|_| prediction >= 0.5) {
                delays
                    .last_mut()
                    .unwrap()
                    .get_or_insert((i - first) as i64 * STEP_MS / 60_000);
            }
        }
    }
    assert_eq!(valid.len() + missing + warmup + invalid, labels.len());
    if valid.is_empty() {
        println!("{name} valid=0 missing={missing} warmup={warmup} invalid={invalid} metrics=unavailable");
        return;
    }
    let m = AnomalyMetrics::compute(&predictions, &valid);
    let days = labels.len() as f64 * STEP_MS as f64 / 86_400_000.;
    println!("{name} valid={} missing={missing} warmup={warmup} invalid={invalid} TP={} FP={} FN={} precision={:.4} recall={:.4} F1={:.4} FP/day={:.3} delay_min={delays:?}",
        valid.len(),m.true_positives,m.false_positives,m.false_negatives,m.precision,m.recall,m.f1,m.false_positives as f64/days);
}

#[test]
fn replay_nyc_taxi() {
    let (history_ts, history_values, history_labels) =
        read_testdata_csv("realKnownCause/p7d_clean_hist_nyc_taxi.csv");
    let (ts, values, labels) = read_testdata_csv("realKnownCause/p7d_anom_curr_nyc_taxi.csv");
    assert_eq!((history_ts.len(), ts.len()), (5639, 607));
    assert!(history_labels.iter().all(|&l| l == 0));
    assert_eq!(labels.iter().filter(|&&l| l == 1).count(), 207);
    let all: Vec<_> = history_ts
        .iter()
        .chain(&ts)
        .map(|t| (t * 1000.) as i64)
        .collect();
    assert_eq!(
        (all[0], all[history_ts.len()], all[all.len() - 1]),
        (1404172800000, 1414323000000, 1415413800000)
    );
    assert!(all.windows(2).all(|pair| pair[1] - pair[0] == STEP_MS));
    let baseline = &rsod_baseline::DynamicsEngine as &dyn Detector;
    let forecast = &rsod_forecaster::ForecastEngine;
    let kmeans = &rsod_kmeans::KmeansEngine;
    let storage = rsod_storage::Storage::new("replay".into(), None);
    for (i, (name, engine, params)) in [
        ("daily", baseline, json!({"trend":"daily","periodDays":30})),
        (
            "weekly",
            baseline,
            json!({"trend":"weekly","periodDays":90}),
        ),
        (
            "weekly-28d",
            baseline,
            json!({"trend":"weekly","periodDays":28}),
        ),
        (
            "forecast",
            forecast,
            json!({"periods":"24h,7d","numThreads":1,"seed":42,"iterationLimit":32}),
        ),
        (
            "forecast-day",
            forecast,
            json!({"periods":"24h","numThreads":1,"seed":42,"iterationLimit":32}),
        ),
        ("kmeans", kmeans, json!({"seed":42})),
        (
            "kmeans-95",
            kmeans,
            json!({"seed":42,"anomalyThreshold":95}),
        ),
        ("kmeans-cold", kmeans, json!({"seed":42})),
    ]
    .into_iter()
    .enumerate()
    {
        let from = if name == "kmeans-cold" {
            history_ts.len() - 48
        } else {
            0
        };
        let req = DetectRequest {
            current: TimeSeriesInput::new(&ts, &values),
            history: TimeSeriesInput::new(&history_ts[from..], &history_values[from..]),
            interval_ms: STEP_MS,
            uuid: uuid::Uuid::from_u128(i as u128 + 1).to_string(),
            storage: Some(&storage),
            cancelled: None,
            hyper_params: params,
        };
        let start = Instant::now();
        let result = engine.detect(&req).unwrap().result;
        println!("{name} cold_us={}", start.elapsed().as_micros());
        assert_eq!(result.timestamps, all[history_ts.len()..]);
        assert_eq!(result.anomalies.len(), ts.len());
        assert_eq!(result.values.len(), ts.len());
        report(name, &labels, &values, &result);
        if engine.name() == "forecast" {
            let before = rsod_forecaster::MODEL_USAGE.counts();
            let mut changed = values.clone();
            changed[0] += 1e6;
            let altered = DetectRequest {
                current: TimeSeriesInput::new(&ts, &changed),
                ..req
            };
            let cached = engine.detect(&altered).unwrap().result;
            assert_eq!(
                rsod_forecaster::MODEL_USAGE.counts(),
                (before.0, before.1 + 1)
            );
            assert!((cached.values[0] - result.values[0]).abs() < 1e-6);
        } else if engine.name() == "kmeans" {
            let ready = name != "kmeans-cold";
            assert!(result
                .validity
                .as_ref()
                .unwrap()
                .iter()
                .all(|&v| v == ready));
            let start = Instant::now();
            let cached = engine.detect(&req).unwrap().result;
            println!("{name} warm_us={}", start.elapsed().as_micros());
            assert_eq!(result.anomalies, cached.anomalies);
            assert_eq!(result.validity, cached.validity);
            assert_eq!(result.scores, cached.scores);
            if name == "kmeans" {
                let mut gap = values.clone();
                gap[100] = f64::NAN;
                let interrupted = DetectRequest {
                    current: TimeSeriesInput::new(&ts, &gap),
                    ..req
                };
                let output = engine.detect(&interrupted).unwrap().result;
                report("kmeans-gap", &labels, &gap, &output);
                let valid = output.validity.unwrap();
                assert!(valid[99] && valid[109]);
                assert!(valid[100..109].iter().all(|&v| !v));
            }
        }
    }
}
