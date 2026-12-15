//! Compare point false-positive rates only on valid, labelled normal samples.
//! Keep event hits and delays visible so suppressing all anomalies cannot pass.
use rsod_core::{DetectRequest, Detector, TimeSeriesInput};
use rsod_kmeans::KmeansEngine;
use rsod_utils::eval::read_testdata_csv;
use serde_json::json;
#[derive(Debug, Default)]
struct Counts {
    valid: usize,
    normal: usize,
    fp: usize,
    tp: usize,
    false_starts: usize,
    delays: Vec<Option<i64>>,
}
fn replay(prefix: &str, series: &str, profile: &str) -> [Counts; 2] {
    let (ht, hv, ts, v, labels) = if prefix.starts_with("artificial") {
        let (t, v, l) = read_testdata_csv(&format!("{prefix}/{series}.csv"));
        let split = 4 * 288;
        (
            t[..split].to_vec(),
            v[..split].to_vec(),
            t[split..].to_vec(),
            v[split..].to_vec(),
            l[split..].to_vec(),
        )
    } else {
        let (ht, hv, _) = read_testdata_csv(&format!("{prefix}_clean_hist_{series}.csv"));
        let (ts, v, l) = read_testdata_csv(&format!("{prefix}_anom_curr_{series}.csv"));
        (ht, hv, ts, v, l)
    };
    let step = ((ts[1] - ts[0]) * 1000.) as i64;
    let mut valid_before = None;
    [false, true].map(|enabled| {
        let req = DetectRequest {
            storage: None,
            uuid: format!("noise-{series}-{profile}"),
            current: TimeSeriesInput::new(&ts, &v),
            history: TimeSeriesInput::new(&ht, &hv),
            interval_ms: step,
            hyper_params: json!({"seed":42,"v2":{"profile":profile,"noiseFilter":enabled}}),
            cancelled: None,
        };
        let result = KmeansEngine.detect(&req).unwrap().result;
        let validity = result.validity.unwrap();
        if let Some(before) = &valid_before {
            assert_eq!(before, &validity);
        } else {
            valid_before = Some(validity.clone());
        }
        let mut counts = Counts::default();
        let mut start = None;
        let mut last = false;
        for (i, &label) in labels.iter().enumerate() {
            if label == 0 {
                start = None;
            } else if start.is_none() {
                start = Some(ts[i]);
                counts.delays.push(None);
            }
            if !validity[i] {
                last = false;
                continue;
            }
            counts.valid += 1;
            let alert = result.anomalies[i] == 1.;
            if label == 0 {
                counts.normal += 1;
                counts.fp += usize::from(alert);
                counts.false_starts += usize::from(alert && !last);
            } else if alert {
                counts.tp += 1;
                counts
                    .delays
                    .last_mut()
                    .unwrap()
                    .get_or_insert(((ts[i] - start.unwrap()) / 60.) as i64);
            }
            last = alert;
        }
        println!("{series} {profile} filter={enabled} {counts:?}");
        counts
    })
}
#[test]
fn lower_false_positive_rate_without_losing_detected_events() {
    for profile in ["balanced", "seasonal"] {
        let mut fp = [0; 2];
        let mut starts = [0; 2];
        let mut hits = [0; 2];
        for (prefix, series) in [
            ("realKnownCause/p7d", "nyc_taxi"),
            ("realAWSCloudwatch/p24h", "ec2_53ea38"),
            ("realAWSCloudwatch/p24h", "rds_cc0c53"),
            ("realAWSCloudwatch/pnone", "ec2_24ae8d"),
            ("realKnownCause/p24h7d", "asg_cpu"),
            ("realAdExchange/p24h7d", "exchange2_cpc"),
            ("realAdExchange/p24h7d", "exchange2_cpm"),
            ("artificialNoAnomaly", "p24h_clean_art_daily_small_noise"),
            ("artificialNoAnomaly", "p24h_clean_art_daily_no_noise"),
            ("artificialWithAnomaly", "p24h_anom_art_daily_jumpsup"),
            ("artificialWithAnomaly", "p24h_anom_art_daily_jumpsdown"),
            ("artificialWithAnomaly", "p24h_anom_art_daily_nojump"),
            ("artificialWithAnomaly", "p24h_anom_art_daily_flatmiddle"),
            (
                "artificialWithAnomaly",
                "p24h_anom_art_increase_spike_density",
            ),
            (
                "artificialWithAnomaly",
                "p24h_anom_art_load_balancer_spikes",
            ),
        ] {
            let [before, after] = replay(prefix, series, profile);
            assert!(after.fp <= before.fp, "{series} {profile}");
            for (old, new) in before.delays.iter().zip(&after.delays) {
                assert!(old.is_none() || new.is_some(), "{series} {profile}");
            }
            if prefix.starts_with("real") {
                for (i, result) in [before, after].iter().enumerate() {
                    fp[i] += result.fp;
                    starts[i] += result.false_starts;
                    hits[i] += result.tp;
                }
            }
        }
        assert!(fp[1] * 4 <= fp[0] * 3 && fp[0] > 0);
        assert!(starts[1] < starts[0]);
        assert!(hits[1] * 2 >= hits[0] && hits[0] > 0);
    }
}
