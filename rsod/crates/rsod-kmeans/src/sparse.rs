//! Optional empirical tail of sustained counts. A single large request bucket
//! cannot raise this score on its own. Keep this out of persisted model state.
use rsod_core::TimeSeriesInput;

pub(crate) struct SparseCounts {
    sorted: Vec<f64>,
}

fn count(x: f64) -> bool {
    x.is_finite() && x >= 0.0 && x.fract() == 0.0
}

impl SparseCounts {
    pub fn fit(
        history: TimeSeriesInput<'_>,
        anchor: i64,
        window: i64,
        step_ms: i64,
    ) -> Option<Self> {
        let end = history.timestamps.partition_point(|t| *t < anchor as f64);
        let start = history.timestamps[..end]
            .partition_point(|t| *t < anchor.saturating_sub(window) as f64);
        let times = &history.timestamps[start..end];
        let values = &history.values[start..end];
        let step = step_ms as f64 / 1000.;
        // Require a complete grid. Never treat missing data as zero.
        if values.len() < 48
            || values.len() != (window as f64 / step).ceil() as usize
            || !times.iter().all(|t| t.is_finite())
            || times
                .windows(2)
                .any(|w| ((w[1] - w[0]) - step).abs() > (step * 0.001).max(0.001))
            || !values.iter().copied().all(count)
            || values.iter().filter(|&&x| x == 0.).count() * 5 < values.len() * 4
        {
            return None;
        }
        let mut sorted: Vec<_> = values.windows(2).map(|w| w[0].min(w[1])).collect();
        sorted.sort_unstable_by(f64::total_cmp);
        Some(Self { sorted })
    }

    pub fn score(&self, previous: f64, current: f64) -> f64 {
        if !count(previous) || !count(current) {
            return 0.;
        }
        let level = previous.min(current);
        // Use a strict rank so ties at zero and repeated bursts do not score 100.
        let smaller = self.sorted.partition_point(|x| *x < level);
        100. * smaller as f64 / self.sorted.len() as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_fraction_cutoff_is_inclusive() {
        let times: Vec<_> = (0..50).map(|i| i as f64 * 60.).collect();
        let mut values = [0.; 50];
        let fit = |values: &[f64]| {
            SparseCounts::fit(TimeSeriesInput::new(&times, values), 3000, 3000, 60000)
        };
        values[..10].fill(1.);
        assert!(fit(&values).is_some());
        values[10] = 1.;
        assert!(fit(&values).is_none());
        assert!(!crate::V2Options::default().sparse_counts);
    }

    #[test]
    fn uses_only_complete_sparse_count_history_before_anchor() {
        let mut t: Vec<_> = (0..60).map(|i| i as f64 * 60.).collect();
        let mut v = vec![0.; 60];
        v[2..4].fill(5.);
        v[48..].fill(100.);
        let fit =
            |t: &[f64], v: &[f64]| SparseCounts::fit(TimeSeriesInput::new(t, v), 2880, 2880, 60000);
        let s = fit(&t, &v).unwrap();
        assert_eq!(s.score(0., 100.), 0.);
        assert_eq!(s.score(100., 0.), 0.);
        assert_eq!(s.score(5., 6.), 4600. / 47.);
        assert_eq!(s.score(6., 8.), 100.);
        assert_eq!(s.score(1.5, 100.), 0.);
        for invalid in [f64::NAN, -1., 0.1] {
            v[0] = invalid;
            assert!(fit(&t, &v).is_none());
        }
        v.fill(1.);
        assert!(fit(&t, &v).is_none());
        v.fill(0.);
        t[15] += 60.;
        assert!(fit(&t, &v).is_none());
    }
}
