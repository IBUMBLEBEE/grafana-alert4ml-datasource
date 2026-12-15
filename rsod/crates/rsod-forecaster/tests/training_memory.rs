//! Isolate the process high-water mark from unrelated tests.
#![cfg(target_os = "linux")]

use rsod_core::TimeSeriesInput;
use rsod_forecaster::{forecast, ForecasterOptions};

#[test]
fn two_workers_can_train_on_seven_days_of_minute_samples() {
    const DAY: usize = 24 * 60;
    let timestamps: Vec<_> = (0..8 * DAY)
        .map(|i| 1_735_689_600. + (i * 60) as f64)
        .collect();
    let values: Vec<_> = (0..8 * DAY)
        .map(|i| match i % 239 {
            0..=3 => 100.,
            n => 10. + (n % 13) as f64,
        })
        .collect();
    let history = TimeSeriesInput::new(&timestamps[..7 * DAY], &values[..7 * DAY]);
    let current = TimeSeriesInput::new(&timestamps[7 * DAY..], &values[7 * DAY..]);
    let options = ForecasterOptions {
        periods: vec![60],
        iteration_limit: Some(5),
        seed: Some(42),
        ..Default::default()
    };
    let start = std::sync::Barrier::new(2);
    let train = || {
        start.wait();
        forecast(current, history, &options).unwrap()
    };
    let (a, b) = std::thread::scope(|s| {
        let worker = s.spawn(train);
        (train(), worker.join().unwrap())
    });
    assert_eq!(a.values.len(), DAY);
    assert!(a.values.iter().all(|v| v.is_finite()));
    assert!(a.anomalies.contains(&1.));
    assert_eq!(a.values, b.values);
    assert_eq!(a.anomalies, b.anomalies);

    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let peak_kib: usize = status
        .lines()
        .find_map(|line| line.strip_prefix("VmHWM:"))
        .unwrap()
        .split_whitespace()
        .next()
        .unwrap()
        .parse()
        .unwrap();
    eprintln!("two concurrent forecast fits peaked at {peak_kib} KiB");
    assert!(peak_kib < 256 * 1024, "peak RSS was {peak_kib} KiB");
}
