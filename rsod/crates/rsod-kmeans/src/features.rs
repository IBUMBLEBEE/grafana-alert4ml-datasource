use crate::config::{FEATURE_CONTEXT_POINTS, FEATURE_WIDTH};

pub type FeatureVector = [f64; FEATURE_WIDTH];

#[derive(Debug, Clone, PartialEq)]
pub struct FeaturePoint {
    pub timestamp: f64,
    pub source_index: usize,
    pub values: FeatureVector,
}

/// Netdata-style causal feature transform: diff(1) -> SMA(3) -> lag(5).
pub fn build_features(
    timestamps: &[f64],
    values: &[f64],
    interval_ms: i64,
) -> rsod_core::Result<Vec<Option<FeaturePoint>>> {
    profiled(
        timestamps,
        values,
        interval_ms,
        crate::Profile::Legacy,
        None,
    )
}

fn legacy(x: &[f64]) -> FeatureVector {
    std::array::from_fn(|i| {
        let d0 = x[i + 3] - x[i + 2];
        let d1 = x[i + 2] - x[i + 1];
        let d2 = x[i + 1] - x[i];
        (d0 + d1 + d2) / 3.0
    })
}

fn balanced(x: &[f64], prior: Option<f64>) -> FeatureVector {
    let mean = x.iter().sum::<f64>() / x.len() as f64;
    let vol = (x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / x.len() as f64).sqrt();
    let recent = x[6..].iter().sum::<f64>() / 3.;
    let delta = x[8] - x[7];
    let last = match prior {
        Some(value) => x[8] - value,
        None => x.windows(2).rev().take_while(|w| w[0] == w[1]).count() as f64,
    };
    [x[8], delta, delta - (x[7] - x[6]), vol, recent - mean, last]
}

/// Profiles use the same validity grid. Count each step and observation once,
/// then construct only the selected transform for each complete causal row.
pub(crate) fn profiled(
    times: &[f64],
    values: &[f64],
    interval_ms: i64,
    profile: crate::Profile,
    metric: Option<crate::metric::MetricKind>,
) -> rsod_core::Result<Vec<Option<FeaturePoint>>> {
    use crate::Profile;
    if times.len() != values.len() {
        return Err(rsod_core::RsodError::InvalidConfig(
            "timestamps and values must have equal length".into(),
        ));
    }
    if interval_ms <= 0 {
        return Err(rsod_core::RsodError::InvalidConfig(
            "detect interval must be > 0".into(),
        ));
    }
    let step = interval_ms as f64 / 1000.0;
    let tolerance = (step * 0.001).max(0.001);
    let mut exact = false;
    let mut coarse = false;
    let mut run = 0;
    let mut previous_day = std::collections::HashMap::new();
    let mut out = Vec::with_capacity(values.len());
    let logs = (metric == Some(crate::metric::MetricKind::Dense)).then(|| {
        values
            .iter()
            .map(|v| v.signum() * v.abs().ln_1p())
            .collect::<Vec<_>>()
    });
    for (i, &timestamp) in times.iter().enumerate() {
        let mut contiguous = false;
        if i > 0 && timestamp.is_finite() && times[i - 1].is_finite() {
            let delta = timestamp - times[i - 1];
            if delta <= 0.0 {
                return Err(rsod_core::RsodError::InvalidConfig(
                    "K-means timestamps must be strictly increasing".into(),
                ));
            }
            contiguous = (delta - step).abs() <= tolerance;
            exact |= contiguous;
            coarse |= delta > step + tolerance;
        }
        if !contiguous {
            run = 0;
        }
        run = if timestamp.is_finite() && values[i].is_finite() {
            run + 1
        } else {
            0
        };
        let mut prior = None;
        if profile == Profile::Seasonal && timestamp.is_finite() {
            let ms = (timestamp * 1000.).round() as i64;
            prior = ms
                .checked_sub(86_400_000)
                .and_then(|t| previous_day.get(&t).copied());
            previous_day.insert(ms, values[i]);
        }
        if run <= FEATURE_CONTEXT_POINTS || (profile == Profile::Seasonal && prior.is_none()) {
            out.push(None);
            continue;
        }
        let range = i - FEATURE_CONTEXT_POINTS..=i;
        let x = &values[range.clone()];
        let vector = if profile == Profile::Legacy {
            legacy(x)
        } else if let Some(kind) = metric {
            kind.vector(x, logs.as_ref().map(|v| &v[range]))
        } else {
            balanced(x, prior)
        };
        let valid = profile == Profile::Legacy || vector.iter().all(|v| v.is_finite());
        out.push(valid.then_some(FeaturePoint {
            timestamp,
            source_index: i,
            values: vector,
        }));
    }
    if times.len() > FEATURE_CONTEXT_POINTS && !exact && coarse {
        return Err(rsod_core::RsodError::InvalidConfig(format!(
            "ResolutionMismatch: upstream timestamps do not contain the configured {interval_ms}ms detection step"
        )));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_series_becomes_six_smoothed_differences() {
        let ts: Vec<f64> = (0..10).map(|i| i as f64 * 60.0).collect();
        let values: Vec<f64> = (0..10).map(|i| i as f64).collect();
        let got = build_features(&ts, &values, 60_000).unwrap();
        assert!(got[..8].iter().all(Option::is_none));
        assert_eq!(got[8].as_ref().unwrap().values, [1.0; 6]);
        assert_eq!(got[9].as_ref().unwrap().values, [1.0; 6]);
    }

    #[test]
    fn gap_invalidates_features_until_context_is_full_again() {
        let ts: Vec<f64> = (0..19)
            .filter(|i| *i != 9)
            .map(|i| i as f64 * 60.0)
            .collect();
        let values: Vec<f64> = (0..19).filter(|i| *i != 9).map(|i| i as f64).collect();
        let got = build_features(&ts, &values, 60_000).unwrap();
        assert!(got[9..17].iter().all(Option::is_none));
        assert!(got[17].is_some());
    }

    #[test]
    fn dense_features_keep_the_original_medians_and_reset_on_invalid_rows() {
        let mut times: Vec<_> = (0..64).map(|i| i as f64 * 60.).collect();
        let mut values: Vec<_> = (0..64).map(|i| ((i * 19) % 13) as f64 - 6.).collect();
        values[12] = f64::NAN;
        times[28] = f64::INFINITY;
        values[42] = -0.;
        values[43] = 0.;
        let rows = profiled(
            &times,
            &values,
            60000,
            crate::Profile::Metric,
            Some(crate::metric::MetricKind::Dense),
        )
        .unwrap();
        let log = |v: f64| v.signum() * v.abs().ln_1p();
        for (i, row) in rows.iter().enumerate() {
            if i < 8 || (12..=20).contains(&i) || (28..=36).contains(&i) {
                assert!(row.is_none());
                continue;
            }
            let x = &values[i - 8..=i];
            let mut earlier = x[..5].to_vec();
            let mut recent = x[5..8].to_vec();
            earlier.sort_unstable_by(f64::total_cmp);
            recent.sort_unstable_by(f64::total_cmp);
            let expected = [
                x[8],
                log(x[8]) - log(x[7]),
                log(x[8]) - log(recent[1]),
                log(x[8]) - log(earlier[2]),
                x[8] - recent[1],
                f64::from(x[8] == x[7] && x[8] == x[6]),
            ];
            assert_eq!(
                row.as_ref().unwrap().values.map(f64::to_bits),
                expected.map(f64::to_bits)
            );
        }
    }

    #[test]
    fn systematic_upstream_downsampling_is_rejected() {
        let ts: Vec<f64> = (0..10).map(|i| i as f64 * 300.0).collect();
        let values: Vec<f64> = (0..10).map(|i| i as f64).collect();
        let err = build_features(&ts, &values, 60_000)
            .unwrap_err()
            .to_string();
        assert!(err.contains("ResolutionMismatch"));
    }

    #[test]
    fn future_values_do_not_change_earlier_features() {
        let ts: Vec<f64> = (0..20).map(|i| i as f64 * 60.0).collect();
        let baseline: Vec<f64> = (0..20).map(|i| (i as f64).sin()).collect();
        let mut changed = baseline.clone();
        changed[19] += 10_000.0;
        let before = build_features(&ts, &baseline, 60_000).unwrap();
        let after = build_features(&ts, &changed, 60_000).unwrap();
        assert_eq!(before[..19], after[..19]);
        assert_ne!(before[19], after[19]);
    }
}
