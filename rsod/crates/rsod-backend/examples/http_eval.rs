//! Emit detector decisions for scripts/quality/evaluate.py. The artifact is
//! written separately from stdout because native forecast libraries can log.
use rsod_core::{DetectRequest, Detector, TimeSeriesInput};
use rsod_kmeans::KmeansEngine;
use rsod_utils::eval::read_testdata_csv;
use serde_json::{json, Value};
use std::io::{BufWriter, Write};

fn score(engine: &dyn Detector, req: &DetectRequest<'_>) -> Vec<Option<u8>> {
    let r = engine.detect(req).expect("detector failed").result;
    assert_eq!(r.timestamps.len(), req.current.len());
    assert_eq!(r.anomalies.len(), req.current.len());
    r.timestamps
        .iter()
        .enumerate()
        .map(|(i, &ts)| {
            assert_eq!(
                ts,
                rsod_core::types::epoch_millis(req.current.timestamps[i])
            );
            let valid = r.validity.as_ref().is_none_or(|v| v[i]);
            if !req.current.values[i].is_finite() {
                assert!(!valid, "missing input returned a valid decision");
            }
            let valid = valid && r.values[i].is_finite();
            valid.then(|| {
                assert!(matches!(r.anomalies[i], 0.0 | 1.0));
                r.anomalies[i] as u8
            })
        })
        .collect()
}

fn parameters(profile: &str, hours: usize, threshold: u8) -> Value {
    let mut p = json!({"trainWindowSecs": hours*3600, "retrainEverySecs":3600,
        "minTrainVectors":20, "maxTrainVectors":1440, "maxModels":1,
        "minModelsForAlert":1, "seed":42, "persistModel":false, "anomalyThreshold":threshold});
    if profile != "legacy" {
        let multi = profile != "balanced";
        p["v2"] = json!({"profile":"balanced","scoring":"percentile","noiseFilter":false,
            "sparseCounts":profile=="sparse", "confirmPoints":if multi {2} else {1},
            "windowPoints":if multi {3} else {1}});
    }
    p
}

// All events start at minute ten. Always use an independent copy, including
// for subsequent training, so the same control is shared by all injections.
fn inject(original: &[f64], kind: &str) -> (Vec<f64>, usize) {
    let mut v = original.to_vec();
    let end = if kind == "spike" { 3 } else { 8 };
    for i in 2..end {
        v[i] = match kind {
            "zero" => 0.,
            "drop80" => (original[i] * 0.2).round(),
            "spike" | "triple" => original[i] * 3.,
            "shift" => (original[i] * 1.4).round(),
            "drift" => (original[i] * (1. - (i - 1) as f64 / 12.)).round(),
            "flat" => original[1],
            "missing" => f64::NAN,
            "plus100" | "5xx" => original[i] + 100.,
            _ => unreachable!(),
        };
    }
    (v, end)
}

fn replay(out: &mut impl Write, source: &str, data: &str, errors: bool) {
    assert_eq!(
        data.lines().next(),
        Some("timestamp_ms,requests,bytes,4xx,5xx")
    );
    let (times, values): (Vec<f64>, Vec<f64>) = data
        .lines()
        .skip(1)
        .map(|line| {
            let row: Vec<_> = line.split(',').collect();
            let ts = row[0].parse::<u64>().unwrap();
            assert_eq!(ts % 300_000, 0);
            (
                ts as f64 / 1000.,
                row[if errors { 4 } else { 1 }].parse::<f64>().unwrap(),
            )
        })
        .unzip();
    assert!(times.windows(2).all(|pair| pair[1] - pair[0] == 300.));
    let cases: &[&str] = if errors {
        &["5xx"]
    } else if source == "elastic-apache" {
        &["plus100", "missing"]
    } else {
        &[
            "zero", "drop80", "triple", "spike", "drift", "shift", "flat", "missing",
        ]
    };
    let metric = if errors { "5xx" } else { "requests" };
    for hours in [6, 24] {
        for profile in ["legacy", "balanced", "two_of_three", "sparse"] {
            for threshold in [99, 95] {
                let params = parameters(profile, hours, threshold);
                let config = format!("{profile}-{hours}h-{threshold}");
                for i in hours * 12 + 8..=values.len() - 12 {
                    if times[i] as i64 % 3600 != 0 {
                        continue;
                    }
                    let start = i - hours * 12 - 8;
                    let original = &values[i..i + 12];
                    let detect = |v: &[f64]| {
                        score(
                            &KmeansEngine,
                            &DetectRequest {
                                storage: None,
                                cancelled: None,
                                uuid: format!("eval-{source}-{metric}-{config}"),
                                history: TimeSeriesInput::new(&times[start..i], &values[start..i]),
                                current: TimeSeriesInput::new(&times[i..i + 12], v),
                                interval_ms: 300000,
                                hyper_params: params.clone(),
                            },
                        )
                    };
                    let control = detect(original);
                    let mut events = Vec::new();
                    for &kind in cases {
                        let (modified, end) = inject(original, kind);
                        if modified == original {
                            continue;
                        }
                        let signals = detect(&modified);
                        assert_eq!(
                            control[..2],
                            signals[..2],
                            "future data changed a prediction"
                        );
                        if kind == "missing" {
                            assert!(signals[2..end].iter().all(Option::is_none));
                        }
                        events.push(json!({"kind":kind,"start":2,"end":end,"signals":signals}));
                    }
                    let trial = json!({
                        "source": source, "metric": metric, "config": config,
                        "params": params, "start": times[i] as i64 * 1000,
                        "control": control, "events": events,
                    });
                    writeln!(out, "{trial}").unwrap();
                }
            }
        }
    }
}

fn labeled(out: &mut impl Write) {
    let (ht, hv, _) = read_testdata_csv("realKnownCause/p7d_clean_hist_nyc_taxi.csv");
    let (t, v, labels) = read_testdata_csv("realKnownCause/p7d_anom_curr_nyc_taxi.csv");
    assert!(ht.last().unwrap() < &t[0]);
    for (index, (name, engine, params)) in [
        (
            "kmeans",
            &KmeansEngine as &dyn Detector,
            json!({"seed":42,"persistModel":false}),
        ),
        (
            "dynamics",
            &rsod_baseline::DynamicsEngine,
            json!({"trend":"weekly","periodDays":28}),
        ),
        (
            "forecast",
            &rsod_forecaster::ForecastEngine,
            json!({"periods":"24h,7d","seed":42,"numThreads":1,"iterationLimit":32}),
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let signals = score(
            engine,
            &DetectRequest {
                storage: None,
                cancelled: None,
                uuid: uuid::Uuid::from_u128(index as u128 + 1).to_string(),
                history: TimeSeriesInput::new(&ht, &hv),
                current: TimeSeriesInput::new(&t, &v),
                interval_ms: 1800000,
                hyper_params: params,
            },
        );
        let trial = json!({
            "source": "nab-nyc-taxi", "config": name,
            "labels": labels, "signals": signals, "step": 30,
        });
        writeln!(out, "{trial}").unwrap();
    }
}

fn main() {
    let file = std::fs::File::create(std::env::args().nth(1).expect("output JSONL path")).unwrap();
    let mut out = BufWriter::new(file);
    for (source, data) in [
        (
            "zanbil",
            include_str!("../../../../scripts/mock-metrics/fixtures/zanbil.csv"),
        ),
        (
            "worldcup98",
            include_str!("../../../../scripts/mock-metrics/fixtures/worldcup98.csv"),
        ),
        (
            "elastic-apache",
            include_str!("../../../../scripts/mock-metrics/fixtures/elastic-apache.csv"),
        ),
    ] {
        for errors in [false, true] {
            replay(&mut out, source, data, errors);
        }
    }
    labeled(&mut out);
    out.flush().unwrap();
}
