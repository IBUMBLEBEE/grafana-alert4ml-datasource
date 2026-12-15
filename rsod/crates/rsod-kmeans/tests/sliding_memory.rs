//! Keep this workload in its own process so other tests cannot influence RSS
//! or the global training counters. Fixed size inputs avoid growing the fixture.
#![cfg(target_os = "linux")]
use rsod_core::{DetectRequest, Detector, TimeSeriesInput};
use rsod_kmeans::{KmeansEngine, WINDOW_USAGE};
use serde_json::json;

fn memory_kib() -> (usize, usize) {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let read = |key: &str| {
        status
            .lines()
            .find_map(|line| line.strip_prefix(key))
            .unwrap()
            .split_whitespace()
            .next()
            .unwrap()
            .parse::<usize>()
            .unwrap()
    };
    (read("VmRSS:"), read("VmHWM:"))
}

#[test]
fn sliding_windows_reuse_models_and_bound_resident_memory() {
    const WINDOWS: usize = 2048;
    const SERIES: usize = 8;
    const HISTORY: usize = 32 * 60;
    const STEP: usize = 30;
    let mut times = vec![0.; HISTORY + STEP];
    let mut values = times.clone();
    let mut warm = 0;
    let mut peak = 0;
    let mut end = 0;
    for w in 0..WINDOWS {
        let start = w * STEP;
        for (i, t) in times.iter_mut().enumerate() {
            *t = ((start + i) * 60) as f64;
        }
        for series in 0..SERIES {
            for (i, x) in values.iter_mut().enumerate() {
                *x = (((i + start) * 17 + series * 53) % 101) as f64;
            }
            let req = DetectRequest {
                storage: None,
                uuid: format!("sliding-{series}"),
                history: TimeSeriesInput::new(&times[..HISTORY], &values[..HISTORY]),
                current: TimeSeriesInput::new(&times[HISTORY..], &values[HISTORY..]),
                interval_ms: 60000,
                hyper_params: json!({"trainWindowSecs":3600,"retrainEverySecs":1800,
                    "minTrainVectors":30,"maxModels":4,"minModelsForAlert":4,
                    "v2":{"profile":if series%2==0 {"balanced"} else {"seasonal"},"noiseFilter":true}}),
                cancelled: None,
            };
            let result = KmeansEngine.detect(&req).unwrap().result;
            assert_eq!(result.validity.unwrap(), [true; STEP]);
        }
        if w % 32 == 31 {
            let (rss, hwm) = memory_kib();
            if w == 127 {
                warm = rss;
            }
            peak = peak.max(hwm);
            end = rss;
        }
    }
    let total = WINDOWS * SERIES;
    // Four models on first use. Each slide must fit exactly one new window.
    assert_eq!(
        WINDOW_USAGE.counts(),
        ((total + 3 * SERIES) as u64, (3 * (total - SERIES)) as u64)
    );
    eprintln!("{total} detections, RSS KiB warm={warm} end={end} peak={peak}");
    assert!(peak < 96 * 1024 && end <= warm + 8 * 1024 && peak <= warm + 16 * 1024);
}
