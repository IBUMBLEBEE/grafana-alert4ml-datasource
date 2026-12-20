//! Label-free UTC day replay and single-window timings for scripts/quality/dynamics_eval.py.
use rsod_baseline::DynamicsEngine;
use rsod_core::{DetectRequest, Detector, TimeSeriesInput};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::time::Instant;

const DAY: i64 = 86_400_000;

#[derive(Deserialize)]
struct Input {
    times: Vec<i64>,
    values: Vec<f64>,
    first: usize,
    step_ms: i64,
    history_days: i64,
    // Offline counterfactuals only. Neither override affects the scored observations.
    #[serde(default)]
    training_values: Option<Vec<f64>>,
    #[serde(default)]
    freeze_days: BTreeMap<i64, u8>,
    params: Value,
    #[serde(default)]
    rounds: usize,
}

fn main() {
    let input: Input = serde_json::from_reader(std::io::stdin().lock()).unwrap();
    let times = &input.times;
    assert_eq!(times.len(), input.values.len());
    assert!(times.windows(2).all(|t| t[1] > t[0]));
    assert!(input.first < times.len() && input.history_days > 0 && input.step_ms > 0);
    let seconds: Vec<_> = times.iter().map(|&t| t as f64 / 1000.).collect();
    let training = input.training_values.as_deref().unwrap_or(&input.values);
    assert_eq!(training.len(), times.len());
    let series = |a, b| TimeSeriesInput::new(&seconds[a..b], &input.values[a..b]);
    let mut pos = input.first;
    while pos < times.len() {
        // Match windows::evaluate, including the hidden prefix before the first visible point.
        let anchor = times[pos].div_euclid(DAY) * DAY;
        // Replay the same daily phases from an earlier snapshot. Keep gaps intact.
        let delay = i64::from(*input.freeze_days.get(&anchor).unwrap_or(&0)) * DAY;
        let origin = anchor - delay;
        let start = times.partition_point(|&t| t < origin - input.history_days * DAY);
        let stop = times.partition_point(|&t| t < origin);
        let shifted;
        let history_times = if delay == 0 {
            &seconds[start..stop]
        } else {
            shifted = times[start..stop]
                .iter()
                .map(|&t| (t + delay) as f64 / 1000.)
                .collect::<Vec<_>>();
            &shifted[..]
        };
        let begin = times.partition_point(|&t| t < anchor);
        let end = times.partition_point(|&t| t < anchor + DAY);
        let request = DetectRequest {
            history: TimeSeriesInput::new(history_times, &training[start..stop]),
            current: series(begin, end),
            interval_ms: input.step_ms,
            hyper_params: input.params.clone(),
            storage: None,
            cancelled: None,
            uuid: "dynamics-eval".into(),
        };
        let r = DynamicsEngine.detect(&request).unwrap().result;
        assert_eq!(r.timestamps, times[begin..end]);
        assert_eq!(r.observed_values, input.values[begin..end]);
        let valid = r.validity.as_ref().unwrap();
        let lo = r.lower_bound.as_ref().unwrap();
        let hi = r.upper_bound.as_ref().unwrap();
        let skip = pos - begin;
        let signals: Vec<_> = (skip..r.timestamps.len())
            .map(|i| {
                let x = r.observed_values[i];
                assert_eq!(
                    valid[i],
                    r.values[i].is_finite()
                        && lo[i].is_finite()
                        && hi[i].is_finite()
                        && lo[i] <= hi[i]
                );
                valid[i].then(|| {
                    let alarm = u8::from(x < lo[i] || x > hi[i]);
                    assert_eq!(r.anomalies[i], f64::from(alarm));
                    alarm
                })
            })
            .collect();

        if input.rounds > 0 {
            assert!(begin == pos && end == times.len() && valid.iter().all(|v| *v));
            let mut samples = Vec::with_capacity(input.rounds);
            for i in 0..input.rounds + 5 {
                let now = Instant::now();
                let test = DynamicsEngine.detect(&request).unwrap().result;
                let elapsed = now.elapsed().as_nanos();
                assert_eq!(test.timestamps, r.timestamps);
                assert_eq!(test.observed_values, r.observed_values);
                assert_eq!(test.validity, r.validity);
                assert_eq!(test.values, r.values);
                assert_eq!(test.lower_bound, r.lower_bound);
                assert_eq!(test.upper_bound, r.upper_bound);
                assert_eq!(test.anomalies, r.anomalies);
                if i >= 5 {
                    samples.push(elapsed);
                }
            }
            let peak_kib = std::fs::read_to_string("/proc/self/status")
                .ok()
                .and_then(|s| {
                    s.lines().find_map(|line| {
                        line.strip_prefix("VmHWM:")?
                            .split_whitespace()
                            .next()?
                            .parse::<u64>()
                            .ok()
                    })
                });
            println!(
                "{}",
                json!({"ns":samples,"peak_kib":peak_kib,"history":stop-start,"points":end-begin,"s":signals})
            );
        } else {
            println!(
                "{}",
                json!({"pos":pos,"history":stop-start,"s":signals,
                "pred":&r.values[skip..],"lo":&lo[skip..],"hi":&hi[skip..]})
            );
        }
        pos = end;
    }
}
