//! Run in a separate process so usage counts are isolated from other tests.
use rsod_core::{DetectRequest, Detector, ModelStorage, TimeSeriesInput};
use rsod_forecaster::{forecast_with_storage, ForecastEngine, ForecasterOptions, MODEL_USAGE};
use rsod_storage::Storage;
use serde_json::json;

#[test]
fn concurrent_forecast_misses_share_one_fit_and_only_reuse_matching_history() {
    let store = Storage::new("forecast-cache".into(), None);
    let times: Vec<_> = (0..303)
        .map(|i| 1_735_689_600. + f64::from(i * 300))
        .collect();
    let mut values: Vec<_> = (0..300).map(|i| 100. + f64::from(i % 13)).collect();
    values[18] = f64::NAN;
    let run = |history: &[f64], mode: &str, x: f64| {
        let params = json!({
            "intervalMode": mode,
            "numThreads": 1,
            "iterationLimit": 3,
            "periods": "1h,24h"
        });
        ForecastEngine
            .detect(&DetectRequest {
                history: TimeSeriesInput::new(&times[..300], history),
                current: TimeSeriesInput::new(&times[300..], &[x, 105., 101.]),
                interval_ms: 300000,
                hyper_params: params,
                storage: Some(&store),
                cancelled: None,
                uuid: uuid::Uuid::nil().to_string(),
            })
            .unwrap()
            .result
    };
    let gate = std::sync::Barrier::new(2);
    let cold = || {
        gate.wait();
        run(&values, "standard", 100.)
    };
    let (a, b) = std::thread::scope(|s| {
        let job = s.spawn(cold);
        (cold(), job.join().unwrap())
    });
    assert_eq!(a.values, b.values);
    assert_eq!(MODEL_USAGE.counts(), (1, 1));
    // Adding calibration fits only the chronological prefix. The 24h column
    // is usable in the full history but not in that prefix.
    let calibrated = run(&values, "adaptive", 100.);
    assert_eq!(calibrated.values, a.values);
    assert_eq!(MODEL_USAGE.counts(), (2, 2));
    let updated = run(&values, "adaptive", 1e6);
    assert_eq!(calibrated.values[0], updated.values[0]);
    assert_eq!(updated.anomalies[0], 1.);
    assert_eq!(MODEL_USAGE.counts(), (2, 4));
    let again = run(&values, "adaptive", 100.);
    assert_eq!(calibrated.lower_bound, again.lower_bound);
    assert_eq!(calibrated.upper_bound, again.upper_bound);
    assert_eq!(calibrated.anomalies, again.anomalies);
    assert_eq!(MODEL_USAGE.counts(), (2, 6));
    values[18] = 101.;
    run(&values, "adaptive", 100.);
    assert_eq!(MODEL_USAGE.counts(), (4, 6));
    values[299] += 1.;
    run(&values, "adaptive", 100.);
    assert_eq!(MODEL_USAGE.counts(), (6, 6));

    // Remove the backfills used for invalidation above. The same exact
    // 13-sample cycle is used on both sides of the feature switch.
    values[18] = 105.;
    values[299] = 100.;
    // Standalone callers can reuse a fixed UUID across training options.
    let standalone = |seed| {
        forecast_with_storage(
            TimeSeriesInput::new(&times[300..], &[100., 105., 101.]),
            TimeSeriesInput::new(&times[..300], &values),
            &ForecasterOptions {
                uuid: "fixed".into(),
                iteration_limit: Some(3),
                seed: Some(seed),
                ..Default::default()
            },
            Some(&store),
        )
        .unwrap()
    };
    let key = "forecast:v3:5:[]:fixed";
    store.save(key, b"legacy").unwrap();
    let expected = standalone(42);
    let mut snapshot = store.load(key).unwrap().unwrap();
    *snapshot.last_mut().unwrap() ^= 1;
    store.save(key, &snapshot).unwrap();
    assert_eq!(standalone(42).values, expected.values);
    assert_eq!(MODEL_USAGE.counts(), (8, 6));
    standalone(43);
    standalone(43);
    assert_eq!(MODEL_USAGE.counts(), (9, 7));

    // Automatic selection and manual lags must not reuse one another,
    // even when direct callers supply a constant model ID.
    let automatic = || {
        forecast_with_storage(
            TimeSeriesInput::new(&times[300..], &[100., 105., 101.]),
            TimeSeriesInput::new(&times[..300], &values),
            &ForecasterOptions {
                uuid: "fixed".into(),
                iteration_limit: Some(3),
                seed: Some(43),
                auto_lags: true,
                ..Default::default()
            },
            Some(&store),
        )
        .unwrap()
    };
    let selected = automatic();
    assert_eq!(
        selected
            .diagnostics
            .unwrap()
            .forecast
            .unwrap()
            .lag_reference
            .as_deref(),
        Some("auto, cycle of 13 samples")
    );
    assert_eq!(selected.values, automatic().values);
    assert_eq!(MODEL_USAGE.counts(), (10, 8));
    standalone(43);
    assert_eq!(MODEL_USAGE.counts(), (11, 8));
    let first = run(&values, "conformal", 100.);
    let changed = run(&values, "conformal", 1e6);
    let repeated = run(&values, "conformal", 100.);
    assert_eq!(first.values[0], changed.values[0]);
    assert_eq!(first.values, repeated.values);
    assert_eq!(first.anomalies, repeated.anomalies);
    assert_eq!(first.upper_bound, repeated.upper_bound);
    assert_eq!(MODEL_USAGE.counts(), (12, 10));
    values[299] += 50.;
    run(&values, "conformal", 100.);
    assert_eq!(MODEL_USAGE.counts(), (13, 10));
}
