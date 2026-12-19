//! Compare the same valid points with the Grafana three-hour retraining cadence.
use rsod_core::{DetectRequest, Detector, TimeSeriesInput};
use rsod_kmeans::KmeansEngine;
use rsod_utils::eval::read_testdata_csv;
use serde_json::json;

fn replay(prefix: &str, name: &str, profile: &str) -> (Vec<Option<bool>>, Vec<u8>) {
    let (mut times, mut values, _) = read_testdata_csv(&format!("{prefix}_clean_hist_{name}.csv"));
    let (ts, v, labels) = read_testdata_csv(&format!("{prefix}_anom_curr_{name}.csv"));
    let first = times.len();
    let cadence = 3 * 3600;
    let history = 60 * 3600;
    assert!(times.last().unwrap() < &ts[0]);
    let step = (ts[1] - ts[0]) as i64;
    times.extend(ts);
    values.extend(v);
    let mut signals = vec![];
    let mut index = first;
    while index < times.len() {
        let anchor = (times[index] as i64).div_euclid(cadence) * cadence;
        let end = times.partition_point(|&t| t < (anchor + cadence) as f64);
        let begin = times.partition_point(|&t| t < anchor as f64);
        let start = times.partition_point(|&t| t < (anchor - history - 8 * step) as f64);
        let req = DetectRequest {
            storage: None,
            cancelled: None,
            uuid: format!("rolling-{name}-{profile}"),
            current: TimeSeriesInput::new(&times[begin..end], &values[begin..end]),
            history: TimeSeriesInput::new(&times[start..begin], &values[start..begin]),
            interval_ms: step * 1000,
            hyper_params: json!({"seed":42,"v2":{"profile":profile,"noiseFilter":true}}),
        };
        let r = KmeansEngine.detect(&req).unwrap().result;
        let valid = r.validity.unwrap();
        signals
            .extend((index - begin..end - begin).map(|i| valid[i].then_some(r.anomalies[i] == 1.)));
        index = end;
    }
    assert_eq!(signals.len(), labels.len());
    (signals, labels)
}

#[derive(Debug, Default)]
struct Counts {
    valid: usize,
    positives: usize,
    tp: usize,
    fp: usize,
    false_starts: usize,
    delays: Vec<Option<usize>>,
}

fn count(signals: &[Option<bool>], labels: &[u8]) -> Counts {
    let mut counts = Counts::default();
    let mut start = 0;
    for (i, &label) in labels.iter().enumerate() {
        if label == 1 && (i == 0 || labels[i - 1] == 0) {
            start = i;
            counts.delays.push(None);
        }
        let Some(bit) = signals[i] else { continue };
        counts.valid += 1;
        counts.positives += usize::from(label);
        if bit && label == 1 {
            counts.tp += 1;
            counts.delays.last_mut().unwrap().get_or_insert(i - start);
        } else if bit {
            counts.fp += 1;
            counts.false_starts += usize::from(i == 0 || signals[i - 1] != Some(true));
        }
    }
    counts
}

#[test]
fn compare_rolling_profiles() {
    // Absolute limits prevent both profiles regressing together. Event delays
    // are offsets in samples, measured from the first labelled point.
    let mut normal = 0;
    let mut false_positives = 0;
    for (prefix, name, valid, min_tp, max_fp, max_starts, max_delay) in [
        ("realKnownCause/p7d", "nyc_taxi", 607, 25, 16, 6, 19),
        ("realAWSCloudwatch/p24h", "ec2_53ea38", 777, 6, 18, 12, 27),
        ("realAWSCloudwatch/p24h", "rds_cc0c53", 584, 15, 4, 3, 16),
        ("realAWSCloudwatch/p24h", "rds_e47b3b", 615, 78, 24, 16, 30),
        ("realAWSCloudwatch/pnone", "ec2_24ae8d", 731, 18, 11, 2, 87),
        ("realKnownCause/p24h7d", "asg_cpu", 3515, 293, 8, 7, 44),
        ("realAdExchange/p24h7d", "exchange2_cpc", 433, 29, 45, 27, 1),
        (
            "realAdExchange/p24h7d",
            "exchange2_cpm",
            542,
            18,
            108,
            45,
            1,
        ),
    ] {
        let (before, labels) = replay(prefix, name, "balanced");
        let (after, _) = replay(prefix, name, "metric");
        assert!(
            before
                .iter()
                .zip(&after)
                .all(|(a, b)| a.is_some() == b.is_some()),
            "{name} validity"
        );
        let baseline = count(&before, &labels);
        let metric = count(&after, &labels);
        println!("{name} balanced={baseline:?} metric={metric:?}");
        normal += metric.valid - metric.positives;
        false_positives += metric.fp;
        assert!(
            metric.valid >= valid
                && metric.tp >= min_tp
                && metric.fp <= max_fp
                && metric.false_starts <= max_starts,
            "{name}: {metric:?}"
        );
        assert!(
            metric.delays[0].is_some_and(|d| d <= max_delay),
            "{name}: {metric:?}"
        );
        for (old, new) in baseline.delays.iter().zip(&metric.delays) {
            if let Some(limit) = old {
                assert!(new.is_some_and(|d| d <= *limit), "{name}: {metric:?}");
            }
        }
    }
    // The previous Per metric baseline had 285 false positives among
    // 4,937 valid normal points. Require at least a one percentage point drop.
    assert_eq!(normal, 4937);
    assert!(100 * false_positives + normal <= 100 * 285);
}
