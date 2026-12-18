//! Linux benchmark worker for scripts/quality/forecast_perf.py.
//! Each invocation starts with an empty in-memory SQLite store.
use rsod_core::{DetectRequest, DetectionResult, Detector, TimeSeriesInput};
use rsod_forecaster::{ForecastEngine, MODEL_USAGE};
use rsod_storage::Storage;
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::Barrier;
use std::time::Instant;

#[derive(Deserialize)]
struct Workload {
    start_ms: i64,
    step_ms: i64,
    history: usize,
    values: Vec<f64>,
    params: Value,
    workers: usize,
    refreshes: usize,
}

fn rss() -> (u64, u64) {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let kib = |key| -> u64 {
        status
            .lines()
            .find_map(|s| s.strip_prefix(key))
            .unwrap()
            .split_whitespace()
            .next()
            .unwrap()
            .parse()
            .unwrap()
    };
    (kib("VmRSS:"), kib("VmHWM:"))
}

fn cpu_ticks() -> u64 {
    // utime + stime across the entire process, including storage and Rayon.
    let stat = std::fs::read_to_string("/proc/self/stat").unwrap();
    stat.rsplit_once(')')
        .unwrap()
        .1
        .split_whitespace()
        .skip(11)
        .take(2)
        .map(|v| v.parse::<u64>().unwrap())
        .sum()
}

fn verify(r: &DetectionResult, current: TimeSeriesInput<'_>) -> String {
    let n = current.len();
    assert_eq!(r.timestamps.len(), n);
    assert!(r
        .timestamps
        .iter()
        .zip(current.timestamps)
        .all(|(&t, &s)| t == rsod_core::types::epoch_millis(s)));
    assert_eq!(r.observed_values, current.values);
    assert_eq!(r.validity.as_deref(), Some(vec![true; n].as_slice()));
    let mut hash = blake3::Hasher::new();
    for col in [
        &r.values,
        r.lower_bound.as_ref().unwrap(),
        r.upper_bound.as_ref().unwrap(),
        &r.anomalies,
    ] {
        assert_eq!(col.len(), n);
        assert!(col.iter().all(|v| v.is_finite()));
        hash.update(bytemuck::cast_slice(col));
    }
    assert!(r.anomalies.iter().all(|&x| x == 0. || x == 1.));
    hash.finalize().to_hex().to_string()
}

fn main() {
    let w: Workload = serde_json::from_reader(std::io::stdin().lock()).unwrap();
    let times: Vec<_> = (0..w.values.len())
        .map(|i| (w.start_ms + w.step_ms * i as i64) as f64 / 1000.)
        .collect();
    let history = TimeSeriesInput::new(&times[..w.history], &w.values[..w.history]);
    let n = times.len() - w.history;
    assert!(w.refreshes > 0 && w.refreshes < n && w.workers > 0);
    let store = Storage::new("forecast-perf".into(), None);
    let mut phases = Vec::new();
    let mut reference: Option<DetectionResult> = None;
    for (phase, rounds) in [
        ("cold", 1),
        ("refresh", w.refreshes),
        ("append", w.refreshes),
    ] {
        let (trained, reused) = MODEL_USAGE.counts();
        let mut samples = Vec::new();
        let mut batch_ms = 0.;
        let mut ticks = 0;
        for round in 0..rounds {
            let len = if phase == "append" {
                n - rounds + 1 + round
            } else {
                n
            };
            let current = TimeSeriesInput::new(
                &times[w.history..w.history + len],
                &w.values[w.history..w.history + len],
            );
            let gate = Barrier::new(w.workers + 1);
            let results = std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for lane in 0..w.workers {
                    let req = DetectRequest {
                        history,
                        current,
                        interval_ms: w.step_ms,
                        hyper_params: w.params.clone(),
                        storage: Some(&store),
                        cancelled: None,
                        uuid: uuid::Uuid::from_u128(lane as u128 + 1).to_string(),
                    };
                    let gate = &gate;
                    handles.push(scope.spawn(move || {
                        gate.wait(); // All lanes have finished building their requests.
                        gate.wait();
                        let start = Instant::now();
                        let result = ForecastEngine.detect(&req).unwrap().result;
                        (start.elapsed().as_secs_f64() * 1000., result)
                    }));
                }
                gate.wait();
                let cpu = cpu_ticks();
                let start = Instant::now();
                gate.wait();
                let outputs: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
                batch_ms += start.elapsed().as_secs_f64() * 1000.;
                ticks += cpu_ticks() - cpu;
                outputs
            });
            for (elapsed, r) in results {
                let digest = verify(&r, current);
                if let Some(base) = &reference {
                    assert_eq!(r.anomalies, base.anomalies[..len]);
                    assert_eq!(r.values, base.values[..len]);
                    assert_eq!(
                        r.lower_bound.as_ref().unwrap(),
                        &base.lower_bound.as_ref().unwrap()[..len]
                    );
                    assert_eq!(
                        r.upper_bound.as_ref().unwrap(),
                        &base.upper_bound.as_ref().unwrap()[..len]
                    );
                } else {
                    reference = Some(r);
                }
                samples.push(json!({"ms":elapsed,"points":len,"digest":digest}));
            }
        }
        let counts = MODEL_USAGE.counts();
        let (resident, peak) = rss();
        phases.push(json!({"phase":phase,"samples":samples,"trained":counts.0-trained,"reused":counts.1-reused,
            "rss_kib":resident,"peak_kib":peak,"batch_ms":batch_ms,"cpu_ticks":ticks}));
    }
    println!(
        "{}",
        json!({"phases":phases, "signals":reference.unwrap().anomalies})
    );
}
