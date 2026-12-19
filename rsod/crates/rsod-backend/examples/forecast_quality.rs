//! Replay a single sequence for scripts/quality/forecast_quality.py. Labels
//! stay outside this process. Match windows::detect's UTC day and hidden prefix.
use rsod_core::{DetectRequest, Detector, TimeSeriesInput};
use rsod_forecaster::ForecastEngine;
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize)]
struct Input {
    times: Vec<i64>,
    values: Vec<f64>,
    first: usize,
    step_ms: i64,
    periods: String,
}

fn main() {
    let Input {
        times,
        values,
        first,
        step_ms,
        periods,
    } = serde_json::from_reader(std::io::stdin().lock()).unwrap();
    assert_eq!(times.len(), values.len());
    assert!(first > 0 && first < times.len() && times.windows(2).all(|t| t[1] > t[0]));
    let seconds: Vec<_> = times.iter().map(|&t| t as f64 / 1000.).collect();
    let series = |a, b| TimeSeriesInput::new(&seconds[a..b], &values[a..b]);
    let auto_lags = !std::env::args().skip(1).any(|arg| arg == "--fixed-lags");
    let mode = if std::env::args().any(|arg| arg == "--conformal") {
        "conformal"
    } else {
        "adaptive"
    };
    let mut params = json!({
        "periods": periods, "numThreads": 1, "nLags": 5, "autoLags": auto_lags,
        "budget": 1.0, "seed": 0, "maxBin": 255, "intervalMode": mode,
        "detectShifts": true, "detectFreezes": true
    });
    if std::env::args().any(|arg| arg == "--filters") {
        assert_eq!(mode, "adaptive");
        params["tolerancePct"] = json!(1.0);
        params["volatilityScaling"] = json!(true);
    }
    let mut pos = first;
    const DAY: i64 = 86_400_000;
    while pos < times.len() {
        let anchor = times[pos].div_euclid(DAY) * DAY;
        let end = times.partition_point(|&t| t < anchor + DAY);
        let begin = times.partition_point(|&t| t < anchor);
        let start = times.partition_point(|&t| t < anchor - 7 * DAY);
        let r = ForecastEngine
            .detect(&DetectRequest {
                history: series(start, begin),
                current: series(begin, end),
                storage: None,
                cancelled: None,
                uuid: uuid::Uuid::from_u128(3).to_string(),
                interval_ms: step_ms,
                hyper_params: params.clone(),
            })
            .unwrap()
            .result;
        let skip = pos - begin;
        assert_eq!(&r.timestamps[skip..], &times[pos..end]);
        let signals: Vec<_> = (skip..r.timestamps.len())
            .map(|i| {
                if !r.validity.as_ref().unwrap()[i] {
                    return None;
                }
                assert!(matches!(r.anomalies[i], 0.0 | 1.0));
                Some(r.anomalies[i] as u8)
            })
            .collect();
        println!(
            "{}",
            json!({"pos":pos,"history":begin-start,"s":signals,"pred":&r.values[skip..],
            "lo":&r.lower_bound.unwrap()[skip..],"hi":&r.upper_bound.unwrap()[skip..],
            "diagnostics":r.diagnostics.unwrap().forecast})
        );
        pos = end;
    }
}
