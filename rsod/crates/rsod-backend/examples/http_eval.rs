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
        let multi = matches!(profile, "two_of_three" | "sparse");
        let features = if profile == "metric" {
            "metric"
        } else {
            "balanced"
        };
        p["v2"] = json!({"profile":features,"scoring":"percentile","noiseFilter":false,
            "sparseCounts":profile=="sparse", "confirmPoints":if multi {2} else {1},
            "windowPoints":if multi {3} else {1}});
    }
    p
}

// Always use an independent copy of the hour, including
// for subsequent training, so the same control is shared by all injections.
fn inject(original: &[f64], kind: &str, start: usize) -> (Vec<f64>, usize) {
    let mut v = original.to_vec();
    let end = start + if kind == "spike" { 1 } else { 6 };
    for i in start..end {
        v[i] = match kind {
            "zero" => 0.,
            "drop80" => (original[i] * 0.2).round(),
            "spike" | "triple" => original[i] * 3.,
            "shift" => (original[i] * 1.4).round(),
            "drift" => (original[i] * (1. - (i - start + 1) as f64 / 12.)).round(),
            "flat" => original[start - 1],
            "missing" => f64::NAN,
            "plus100" | "5xx" => original[i] + 100.,
            _ => unreachable!(),
        };
    }
    (v, end)
}

fn replay(out: &mut impl Write, source: &str, data: &str, errors: bool) {
    let external = source == "external";
    let header = data.lines().next();
    if external {
        assert!(matches!(
            header,
            Some("timestamp_ms,value" | "timestamp_ms,requests")
        ));
    } else {
        assert_eq!(header, Some("timestamp_ms,requests,bytes,4xx,5xx"));
    }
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
    assert!(values.iter().all(|v| v.is_finite() && *v >= 0.));
    assert!(times.windows(2).all(|pair| if external {
        pair[1] > pair[0]
    } else {
        pair[1] - pair[0] == 300.
    }));
    let cases: &[&str] = if errors {
        &["5xx"]
    } else if source == "elastic-apache" {
        &["plus100", "missing"]
    } else {
        &[
            "zero", "drop80", "triple", "spike", "drift", "shift", "flat", "missing",
        ]
    };
    if source == "zanbil" && !errors {
        forecast_replay(out, source, &times, &values, "adaptive");
    }
    let metric = if errors { "5xx" } else { "requests" };
    let mut trials = 0;
    for hours in [6, 24] {
        for profile in ["legacy", "balanced", "two_of_three", "sparse", "metric"] {
            for threshold in [99, 95] {
                if external
                    && !(hours == 24 && threshold == 99 && matches!(profile, "balanced" | "metric"))
                {
                    continue;
                }
                let params = parameters(profile, hours, threshold);
                let config = format!("{profile}-{hours}h-{threshold}");
                for i in hours * 12 + 8..=values.len().saturating_sub(12) {
                    if times[i] as i64 % 3600 != 0 {
                        continue;
                    }
                    let start = i - hours * 12 - 8;
                    // On a strictly increasing five-minute grid an elapsed
                    // span longer than the row count implies a missing bin.
                    if times[i + 11] - times[start] != (i + 11 - start) as f64 * 300. {
                        continue;
                    }
                    trials += 1;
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
                        let (modified, end) = inject(original, kind, 2);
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
    assert!(trials > 0, "no complete evaluation hours");
}

// Train at each UTC day boundary. Replay each intervention with the original
// prefix so that its lags and continuous evidence match a real refresh.
fn forecast_replay(out: &mut dyn Write, source: &str, times: &[f64], values: &[f64], mode: &str) {
    let late = source == "nasa-late";
    let window = if late { 864 } else { 2016 };
    let pos = if late { 4 } else { 2 };
    let params = match mode {
        "tuned" | "confirmed" => json!({"intervalMode":"adaptive","autoLags":true,"periods":"24h",
            "tolerancePct":1.0, "volatilityScaling":true, "confirmPoints":if mode=="confirmed" {2} else {1},
            "numThreads":1,"seed":0}),
        _ => {
            json!({"intervalMode":mode,"autoLags":true,"periods":"24h,7d","seed":0,"numThreads":1})
        }
    };
    let config = format!("forecast-{mode}");
    for i in 1..times.len() {
        if times[i] as i64 % 86400 != 0 {
            continue;
        }
        // The short NASA replay starts after the final gap in August.
        // Never interpolate missing buckets or train across the gaps.
        if late && times[i] < 809_568_000. {
            continue;
        }
        let start = i.saturating_sub(window);
        if source.starts_with("nasa")
            && (i < window
                || i + 288 > times.len()
                || times[start..i + 288]
                    .windows(2)
                    .any(|w| w[1] - w[0] != 300.))
        {
            continue;
        }
        let storage = rsod_storage::Storage::new(format!("forecast-{source}-{i}"), None);
        let detect = |v: &[f64]| {
            score(
                &rsod_forecaster::ForecastEngine,
                &DetectRequest {
                    storage: Some(&storage),
                    cancelled: None,
                    uuid: uuid::Uuid::from_u128(i as u128).to_string(),
                    history: TimeSeriesInput::new(&times[start..i], &values[start..i]),
                    current: TimeSeriesInput::new(&times[i..i + v.len()], v),
                    interval_ms: 300000,
                    hyper_params: params.clone(),
                },
            )
        };
        let day = &values[i..(i + 288).min(values.len())];
        let control = detect(day);
        for (hour, original) in day.chunks_exact(12).enumerate() {
            let offset = hour * 12;
            let mut events = Vec::new();
            for kind in [
                "zero", "drop80", "triple", "spike", "drift", "shift", "flat",
            ] {
                let (modified, end) = inject(original, kind, pos);
                if modified == original {
                    continue;
                }
                let mut series = day[..offset].to_vec();
                series.extend_from_slice(&modified);
                let scores = detect(&series);
                assert_eq!(scores[..offset + pos], control[..offset + pos]);
                events.push(json!({"kind":kind,"start":pos,"end":end,"signals":&scores[offset..]}));
            }
            let trial = json!({
                "source":source, "metric":"requests", "config":config,
                "params":params, "start":times[i+offset] as i64*1000,
                "control":&control[offset..offset+12], "events":events,
            });
            writeln!(out, "{trial}").unwrap();
        }
    }
}

fn labeled(out: &mut impl Write) {
    let (ht, hv, hl) = read_testdata_csv("realKnownCause/p7d_clean_hist_nyc_taxi.csv");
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
            "forecast-adaptive",
            &rsod_forecaster::ForecastEngine,
            json!({"periods":"24h,7d","seed":42,"numThreads":1,"iterationLimit":32,"intervalMode":"adaptive","autoLags":true}),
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
    // Rolling clean windows also guard against a detector that fires throughout
    // normal traffic but happens to behave well on the single annotated event.
    let start = ht.len() - 21 * 48;
    let mut signals = Vec::new();
    for i in (start..ht.len()).step_by(48) {
        signals.extend(score(&rsod_forecaster::ForecastEngine, &DetectRequest {
            storage: None, cancelled: None,
            uuid: uuid::Uuid::from_u128(i as u128).to_string(),
            history: TimeSeriesInput::new(&ht[i-336..i], &hv[i-336..i]),
            current: TimeSeriesInput::new(&ht[i..i+48], &hv[i..i+48]),
            interval_ms: 1800000,
            hyper_params: json!({"intervalMode":"adaptive","autoLags":true,"periods":"24h,7d","seed":0,"numThreads":1}),
        }));
    }
    let trial = json!({"source":"nab-nyc-taxi-clean","config":"forecast-adaptive",
        "labels":&hl[start..],"signals":signals,"step":30});
    writeln!(out, "{trial}").unwrap();
}

fn forecast_pairs(out: &mut impl Write, nasa: Option<String>, modes: &[&str]) {
    let zanbil = include_str!("../../../../scripts/mock-metrics/fixtures/zanbil.csv");
    let run = |out: &mut dyn Write, source: &str, csv: &str| {
        let (times, values): (Vec<_>, Vec<_>) = csv
            .lines()
            .skip(1)
            .map(|line| {
                let mut cols = line.split(',');
                let ms = cols.next().unwrap().parse::<i64>().unwrap();
                let value = cols.next().unwrap().parse::<f64>().unwrap();
                assert!(ms % 300_000 == 0 && value.is_finite() && value >= 0.);
                (ms as f64 / 1000., value)
            })
            .unzip();
        assert!(!times.is_empty() && times.windows(2).all(|w| w[1] > w[0]));
        for mode in modes {
            forecast_replay(out, source, &times, &values, mode);
        }
    };
    run(out, "zanbil", zanbil);
    if let Some(path) = nasa {
        let csv = std::fs::read_to_string(path).expect("NASA 5-minute request CSV");
        assert!(matches!(
            csv.lines().next(),
            Some("timestamp_ms,value" | "timestamp_ms,requests")
        ));
        run(out, "nasa", &csv);
        run(out, "nasa-late", &csv);
    }
}

fn main() {
    let file = std::fs::File::create(std::env::args().nth(1).expect("output JSONL path")).unwrap();
    let mut out = BufWriter::new(file);
    if let Some(action) = std::env::args().nth(2) {
        if action == "--kmeans-requests" {
            let path = std::env::args()
                .nth(3)
                .expect("five-minute request CSV path");
            let data = std::fs::read_to_string(path).unwrap();
            replay(&mut out, "external", &data, false);
            out.flush().unwrap();
            return;
        }
        let modes: &[&str] = match action.as_str() {
            "--forecast-pairs" => &["adaptive", "conformal"],
            "--forecast-filters" => &["adaptive", "tuned", "confirmed"],
            _ => panic!("unknown action"),
        };
        forecast_pairs(&mut out, std::env::args().nth(3), modes);
        out.flush().unwrap();
        return;
    }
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
