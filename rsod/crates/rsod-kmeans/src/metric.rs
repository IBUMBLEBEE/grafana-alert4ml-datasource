//! Select features once per series at a retraining boundary. The choice is
//! shared by all staggered windows and their subsequent scoring rows.
use crate::FeatureVector;
use rsod_core::TimeSeriesInput;

pub(crate) const MIN_POINTS: usize = 48;

/// A missing observation must never increase the estimated proportion of zeros.
pub(crate) fn complete_window(
    history: TimeSeriesInput<'_>,
    anchor: i64,
    window: i64,
    step_ms: i64,
) -> Option<&[f64]> {
    let end = history.timestamps.partition_point(|&t| t < anchor as f64);
    let start =
        history.timestamps[..end].partition_point(|&t| t < anchor.saturating_sub(window) as f64);
    let times = &history.timestamps[start..end];
    let values = &history.values[start..end];
    let step = step_ms as f64 / 1000.;
    if values.len() < MIN_POINTS
        || values.len() != (window as f64 / step).ceil() as usize
        || !times.iter().all(|t| t.is_finite())
        || times
            .windows(2)
            .any(|w| ((w[1] - w[0]) - step).abs() > (step * 0.001).max(0.001))
        || !values.iter().all(|v| v.is_finite())
    {
        return None;
    }
    Some(values)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MetricKind {
    // Part of the model fingerprint. Keep these identifiers stable.
    Variable = 1,
    Dense = 2,
    Intermittent = 3,
    Sparse = 4,
}

impl MetricKind {
    /// None keeps Balanced features for short, incomplete or ambiguous series.
    pub fn select(sample: &[f64]) -> Option<Self> {
        if sample.iter().all(|&v| v >= 0. && v.fract() == 0.) {
            let zeros = sample.iter().filter(|&&v| v == 0.).count();
            return Some(if zeros * 5 >= sample.len() * 4 {
                Self::Sparse
            } else if zeros * 10 >= sample.len() {
                Self::Intermittent
            } else {
                Self::Dense
            });
        }

        // Rolling quartiles are unstable for highly quantized gauges. Use
        // them only for positive, wide-ranging data, ignoring the outer 5%.
        if sample.windows(2).filter(|p| p[0] == p[1]).count() * 10 >= sample.len() {
            return None;
        }
        let mut sorted = sample.to_vec();
        let trim = sample.len() / 20;
        let low = *sorted.select_nth_unstable_by(trim, f64::total_cmp).1;
        let high = *sorted
            .select_nth_unstable_by(sample.len() - 1 - trim, f64::total_cmp)
            .1;
        (low > 0. && high > 2. * low).then_some(Self::Variable)
    }

    pub fn vector(self, x: &[f64], logs: Option<&[f64]>) -> FeatureVector {
        let level = x[8];
        let pair = level.min(x[7]);
        match self {
            // Isolated peaks are common here. Require three buckets for
            // small counts, but let larger bursts register on the second.
            Self::Sparse => [
                (pair - 2.).max(0.).ln_1p(),
                pair.min(x[6]).max(0.).ln_1p(),
                0.,
                0.,
                0.,
                0.,
            ],
            Self::Intermittent => [level, pair, 0., 0., 0., 0.],
            Self::Variable => {
                let mut sorted = [0.; 9];
                sorted.copy_from_slice(x);
                sorted.sort_unstable_by(f64::total_cmp);
                let delta = level - x[7];
                [
                    level,
                    delta,
                    delta - (x[7] - x[6]),
                    sorted[4],
                    sorted[6] - sorted[2],
                    sorted[2],
                ]
            }
            Self::Dense => {
                // Two disjoint medians limit how long an isolated peak can
                // affect the reference. Signed log1p also accepts backfills
                // with negative corrections outside the selection window.
                let logs = logs.expect("dense signed log column");
                let mut recent = [5, 6, 7];
                recent.sort_unstable_by(|&a, &b| x[a].total_cmp(&x[b]));
                let mut earlier = [0, 1, 2, 3, 4];
                earlier.sort_unstable_by(|&a, &b| x[a].total_cmp(&x[b]));
                [
                    level,
                    logs[8] - logs[7],
                    logs[8] - logs[recent[1]],
                    logs[8] - logs[earlier[2]],
                    level - x[recent[1]],
                    f64::from(level == x[7] && level == x[6]),
                ]
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selection_uses_zero_share_and_ignores_extreme_outliers_in_gauges() {
        let mut values = [0.; 100];
        values[..20].fill(8.);
        assert_eq!(MetricKind::select(&values), Some(MetricKind::Sparse));
        values[20..90].fill(5.);
        assert_eq!(MetricKind::select(&values), Some(MetricKind::Intermittent));
        values[90] = 5.;
        assert_eq!(MetricKind::select(&values), Some(MetricKind::Dense));

        let mut gauge: Vec<_> = (0..100).map(|i| 2. + i as f64 / 100.).collect();
        gauge[..5].fill(100.);
        assert_eq!(MetricKind::select(&gauge), None);
        gauge[5] = 100.;
        assert_eq!(MetricKind::select(&gauge), Some(MetricKind::Variable));
        gauge[6..40].fill(2.);
        assert_eq!(MetricKind::select(&gauge), None);
    }

    #[test]
    fn short_or_incomplete_grid_does_not_choose_count_features() {
        let mut times: Vec<_> = (0..48).map(|i| i as f64 * 60.).collect();
        let mut values = [0.; 48];
        let complete = |times: &[f64], values: &[f64], window| {
            complete_window(TimeSeriesInput::new(times, values), 2880, window, 60000).is_some()
        };
        assert!(complete(&times, &values, 2880));
        assert!(!complete(&times, &values, 2820));
        values[7] = f64::NAN;
        assert!(!complete(&times, &values, 2880));
        values[7] = 0.;
        times[20] += 60.;
        assert!(!complete(&times, &values, 2880));
    }
}
