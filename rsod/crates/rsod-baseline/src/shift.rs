//! Causal level-shift detection for the legacy batch baseline. The point
//! bounds still describe the selected day/hour or weekday/hour distribution.
//! With enough history, repeated extreme departures from the weekly trend
//! also identify a sustained change even during quieter parts of the day.
use crate::{baseline_error, BaselineOptions, TrendType, METRIC_VALUE_COL, TIMESTAMP_COL};
use polars::prelude::*;

const WEEKS: usize = 12;
const HOUR: i64 = 3_600_000;
const DAY: i64 = 24 * HOUR;

#[derive(Default, Clone, Copy)]
struct Bucket {
    index: Option<i64>,
    sum: f64,
    count: usize,
}

impl Bucket {
    fn add(&mut self, index: i64, value: f64) {
        if self.index != Some(index) {
            *self = Self {
                index: Some(index),
                sum: 0.,
                count: 0,
            };
        }
        self.sum += value;
        self.count += 1;
    }

    fn value(self, index: i64) -> Option<f64> {
        (self.index == Some(index))
            .then(|| self.sum / self.count as f64)
            .filter(|x| x.is_finite())
    }
}

/// The ring holds one quarter of matching time slots. Each observation is
/// scored before overwriting the oldest slot. Missing weeks are never filled.
pub(super) struct WeeklyShift {
    step: i64,
    week: i64,
    ring: Vec<Bucket>,
    previous: Option<i64>,
    extreme: i64,
    outside: i64,
    last_evidence: Option<i64>,
    multiplier: f64,
}

impl WeeklyShift {
    pub(super) fn from_history(
        history: &DataFrame,
        start: i64,
        options: &BaselineOptions,
    ) -> rsod_core::Result<Option<Self>> {
        let step = i64::from(options.interval_mins().min(60)) * 60_000;
        if !matches!(options.trend_type, TrendType::Daily | TrendType::Weekly) || HOUR % step != 0 {
            return Ok(None);
        }
        let week = 7 * DAY / step;
        let size = week as usize * WEEKS;
        if history.height() < size {
            return Ok(None);
        }
        let mut ring = vec![Bucket::default(); size];
        let times = history
            .column(TIMESTAMP_COL)
            .and_then(|c| c.i64())
            .map_err(baseline_error)?;
        let values = history
            .column(METRIC_VALUE_COL)
            .and_then(|c| c.f64())
            .map_err(baseline_error)?;
        let end = start.div_euclid(step);
        for (t, v) in times.into_iter().zip(values) {
            let (Some(t), Some(v)) = (t, v) else { continue };
            let index = t.div_euclid(step);
            if (end - size as i64..end).contains(&index) {
                ring[index.rem_euclid(size as i64) as usize].add(index, v);
            }
        }
        Ok(Some(Self {
            step,
            week,
            ring,
            previous: None,
            extreme: 0,
            outside: 0,
            last_evidence: None,
            multiplier: options.std_dev_multiplier(),
        }))
    }

    fn score(&self, index: i64, observed: f64) -> Option<(f64, f64)> {
        let mut values = [0.; WEEKS];
        for (i, v) in values.iter_mut().enumerate() {
            let past = index - (WEEKS - i) as i64 * self.week;
            *v = self.ring[past.rem_euclid(self.ring.len() as i64) as usize].value(past)?;
        }
        let n = WEEKS as f64;
        let mean = values.iter().sum::<f64>() / n;
        let center = (n - 1.) / 2.;
        let sxx = n * (n * n - 1.) / 12.;
        let slope = values
            .iter()
            .enumerate()
            .map(|(i, y)| (i as f64 - center) * (y - mean))
            .sum::<f64>()
            / sxx;
        let distance = n - center;
        let residuals = values
            .iter()
            .enumerate()
            .map(|(i, y)| (y - mean - (i as f64 - center) * slope).powi(2))
            .sum::<f64>();
        // One-step linear regression prediction error, including uncertainty
        // in both the fitted intercept and the slope.
        let se = (residuals / (n - 2.) * (1. + 1. / n + distance * distance / sxx)).sqrt();
        let sd = (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.)).sqrt();
        if se <= f64::EPSILON * mean.abs() || sd <= 0. {
            return None;
        }
        Some((
            (observed - mean - distance * slope) / se,
            (observed - mean) / sd,
        ))
    }

    pub(super) fn observe(&mut self, time: i64, observed: f64) -> bool {
        let index = time.div_euclid(self.step);
        let scores = observed
            .is_finite()
            .then(|| self.score(index, observed))
            .flatten();
        let size = self.ring.len() as i64;
        self.ring[index.rem_euclid(size) as usize].add(index, observed);
        if self.previous != Some(index - 1) || scores.is_none() {
            self.extreme = 0;
            self.outside = 0;
            self.last_evidence = None;
        }
        self.previous = Some(index);
        let Some((trend, level)) = scores else {
            return false;
        };
        let hour = HOUR / self.step;
        // Enter on at least three same-direction 3-sigma departures spanning
        // an hour. A higher user multiplier must not reduce that threshold.
        self.extreme = streak(self.extreme, trend, self.multiplier.max(3.));
        self.outside = streak(self.outside, level, self.multiplier);
        if self
            .last_evidence
            .is_some_and(|last| index - last >= DAY / self.step)
        {
            self.last_evidence = None;
        }
        // Require a complete quiet daily cycle to clear a confirmed shift.
        // Only a full hour of consistent deviations can renew the evidence.
        if self.extreme.abs() >= 3.max(hour + 1)
            || (self.last_evidence.is_some() && self.outside.abs() >= hour)
        {
            self.last_evidence = Some(index);
        }
        self.last_evidence.is_some()
    }
}

fn streak(previous: i64, z: f64, threshold: f64) -> i64 {
    if z > threshold {
        previous.max(0) + 1
    } else if z < -threshold {
        previous.min(0) - 1
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{baseline_detect, input_to_dataframe};
    use rsod_core::TimeSeriesInput;

    fn detector() -> WeeklyShift {
        let step = HOUR / 2;
        let times: Vec<_> = (-(WEEKS as i64) * 7 * DAY / step..0)
            .map(|i| (i * step) as f64 / 1000.)
            .collect();
        let values: Vec<_> = times
            .iter()
            .map(|&t| 100. + (t / 604800.).floor().rem_euclid(3.))
            .collect();
        let frame = input_to_dataframe(&TimeSeriesInput::new(&times, &values));
        WeeklyShift::from_history(
            &frame,
            0,
            &BaselineOptions {
                interval_mins: Some(30),
                ..Default::default()
            },
        )
        .unwrap()
        .unwrap()
    }

    #[test]
    fn requires_contiguous_evidence_and_resets_on_gap_or_missing_data() {
        for direction in [-1., 1.] {
            let mut shift = detector();
            let extreme = 101. + 30. * direction;
            let step = HOUR / 2;
            assert!(!shift.observe(0, extreme));
            assert!(!shift.observe(step, extreme));
            assert!(!shift.observe(2 * step, 101. - 30. * direction));
            assert!(!shift.observe(3 * step, extreme));
            assert!(!shift.observe(4 * step, extreme));
            assert!(shift.observe(5 * step, extreme));
            assert!(shift.observe(6 * step, 101.));
            assert!(!shift.observe(8 * step, 101.));
            assert!(!shift.observe(9 * step, extreme));
            assert!(!shift.observe(10 * step, f64::NAN));
            assert!(!shift.observe(11 * step, extreme));
        }
    }

    #[test]
    fn quiet_day_clears_shift_and_isolated_spike_does_not_renew_it() {
        let mut shift = detector();
        for i in 0..=50 {
            let value = if i < 3 || i == 27 { 130. } else { 101. };
            assert_eq!(shift.observe(i * HOUR / 2, value), (2..50).contains(&i));
        }
    }

    #[test]
    fn clean_taxi_holdout_has_no_additional_shift_flags() {
        let (ts, values, labels) =
            rsod_utils::eval::read_testdata_csv("realKnownCause/p7d_clean_hist_nyc_taxi.csv");
        assert!(labels.iter().all(|&l| l == 0));
        let split = ts.len() - 33 * 48;
        let history = TimeSeriesInput::new(&ts[..split], &values[..split]);
        let current = TimeSeriesInput::new(&ts[split..], &values[split..]);
        let opts = BaselineOptions {
            interval_mins: Some(30),
            ..Default::default()
        };
        let mut shift = WeeklyShift::from_history(
            &input_to_dataframe(&history),
            (ts[split] * 1000.) as i64,
            &opts,
        )
        .unwrap()
        .unwrap();
        for (&time, &value) in current.timestamps.iter().zip(current.values) {
            assert!(!shift.observe((time * 1000.) as i64, value));
        }
        // Maximum number of false positives from the original static
        // hourly profiles, before enabling drift or sustained shifts.
        for (trend_type, previous_fp) in [(TrendType::Daily, 52.), (TrendType::Weekly, 104.)] {
            let options = BaselineOptions {
                trend_type,
                ..opts.clone()
            };
            let result = baseline_detect(current, history, &options).unwrap();
            assert_eq!(result.timestamps.len(), 33 * 48);
            assert!(result.anomalies.iter().sum::<f64>() <= previous_fp);
            println!(
                "clean holdout {:?} FP={}",
                options.trend_type,
                result.anomalies.iter().sum::<f64>()
            );
        }
    }

    /// Four rolling 13-week evaluation periods, with the previous quarter
    /// available for warm-up. Drift is continuous across all boundaries.
    #[test]
    fn replay_four_seasons_with_weekly_pattern_and_level_changes() {
        use crate::dynamics::{dynamics_detect, BaselineConfig, Trend};
        use rsod_utils::eval::AnomalyMetrics;
        const SLOTS: usize = 48;
        const QUARTER: usize = 13 * 7 * SLOTS;
        let mut seed = 42_u64;
        let mut ts = Vec::new();
        let mut values = Vec::new();
        let mut labels = Vec::new();
        for i in 0..5 * QUARTER {
            let day = i as f64 / SLOTS as f64;
            let daily = (day * std::f64::consts::TAU).sin();
            let annual = (day * std::f64::consts::TAU / 365.25).sin();
            let weekend = if i / SLOTS % 7 >= 5 { -5. } else { 0. };
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let noise = (seed >> 32) as f64 / u32::MAX as f64 - 0.5;
            let event = i >= QUARTER && (40..42).contains(&((i % QUARTER) / SLOTS));
            let change = if event {
                if (i / QUARTER).is_multiple_of(2) {
                    -40.
                } else {
                    40.
                }
            } else {
                0.
            };
            ts.push(1_704_067_200. + day * 86400.);
            values.push(100. + 15. * daily + weekend + 3. * annual + 4. * noise + change);
            labels.push(u8::from(event));
        }
        let mut max_fp = 0;
        for quarter in 1..=4 {
            let start = quarter * QUARTER;
            let end = start + QUARTER;
            let history =
                TimeSeriesInput::new(&ts[start - QUARTER..start], &values[start - QUARTER..start]);
            let current = TimeSeriesInput::new(&ts[start..end], &values[start..end]);
            for (trend_type, trend) in [
                (TrendType::Daily, Trend::Daily),
                (TrendType::Weekly, Trend::Weekly),
            ] {
                let options = BaselineOptions {
                    trend_type,
                    interval_mins: Some(30),
                    ..Default::default()
                };
                let legacy = baseline_detect(current, history, &options).unwrap();
                let live = dynamics_detect(
                    current,
                    history,
                    &BaselineConfig {
                        trend,
                        ..Default::default()
                    },
                )
                .unwrap();
                for (name, result) in [("legacy", legacy), ("dynamics", live)] {
                    assert_eq!(result.timestamps.len(), QUARTER);
                    assert_eq!(
                        result.timestamps,
                        current
                            .timestamps
                            .iter()
                            .map(|&t| (t * 1000.) as i64)
                            .collect::<Vec<_>>()
                    );
                    let metrics = AnomalyMetrics::compute(&result.anomalies, &labels[start..end]);
                    println!(
                        "quarter={quarter} {name} {:?} TP={} FP={} FN={} F1={:.3}",
                        trend,
                        metrics.true_positives,
                        metrics.false_positives,
                        metrics.false_negatives,
                        metrics.f1
                    );
                    assert_eq!(metrics.true_positives, 2 * SLOTS);
                    max_fp = max_fp.max(metrics.false_positives);
                }
            }
        }
        assert!(max_fp < QUARTER / 10);
    }
}
