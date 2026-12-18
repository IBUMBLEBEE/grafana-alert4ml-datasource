//! Learn a reference from history and train the same booster on deviations
//! from it. No extra model fit, and no dependence on the size of a query.
use rsod_core::{types::epoch_millis, TimeSeriesInput};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(super) enum Plan {
    #[default]
    /// Original row-based lags for saved queries.
    Fixed,
    /// Time-aligned lags when the search finds no reliable reference.
    Regular,
    Median(usize),
    Mean(usize),
    Phase(usize),
}

fn median(x: &mut [f64]) -> f64 {
    x.sort_unstable_by(f64::total_cmp);
    0.5 * x[(x.len() - 1) / 2] + 0.5 * x[x.len() / 2]
}

impl Plan {
    pub fn extra(self) -> usize {
        usize::from(self.lag().is_some())
    }

    pub fn lag(self) -> Option<usize> {
        match self {
            Self::Fixed | Self::Regular => None,
            Self::Mean(k) | Self::Median(k) | Self::Phase(k) => Some(k),
        }
    }

    pub fn describe(self) -> String {
        match self {
            Self::Fixed => "fixed lags".into(),
            Self::Regular => "auto, no extra reference".into(),
            Self::Mean(k) => format!("auto, mean of {k} samples"),
            Self::Median(k) => format!("auto, median of {k} samples"),
            Self::Phase(k) => format!("auto, cycle of {k} samples"),
        }
    }

    pub fn valid(self) -> bool {
        match self {
            Self::Fixed | Self::Regular => true,
            Self::Median(k) | Self::Mean(k) => [3, 5, 12, 24].contains(&k),
            Self::Phase(k) => (2..=4096).contains(&k),
        }
    }

    pub fn select(history: TimeSeriesInput, periods: &[usize], step: Option<i64>) -> Self {
        // Bound the search on very long histories. The selected feature
        // still uses the full time grid for fitting.
        let start = history.len().saturating_sub(4096);
        let x = &history.values[start..];
        let n = x.len();
        if n < 192 {
            return Self::Regular;
        }
        let mut best = Self::Regular;
        // Require a 20% gain in each half. A later candidate must
        // improve the worse half by another 5% to replace the incumbent.
        let mut loss = 0.8;
        let mut consider = |candidate: Self, lag: usize| {
            // Both halves must beat persistence. Use the same available
            // target/previous pairs for each candidate and its comparator.
            let mut naive = [0.; 2];
            let mut err = [0.; 2];
            let mut counts = [0; 2];
            for i in lag..n {
                let j = usize::from(i >= n / 2);
                let prev = x[i - 1];
                if !prev.is_finite() || !x[i].is_finite() {
                    continue;
                }
                let y = if matches!(candidate, Self::Phase(_)) {
                    x[i - lag]
                } else {
                    candidate.local(&x[i - lag..i])
                };
                if !y.is_finite() {
                    continue;
                }
                naive[j] += (x[i] - prev).abs();
                err[j] += (x[i] - y).abs();
                counts[j] += 1;
            }
            if (0..2).any(|j| counts[j] < 48 || naive[j] <= 0.) {
                return;
            }
            let ratio = (err[0] / naive[0]).max(err[1] / naive[1]);
            if ratio < loss {
                best = candidate;
                loss = ratio * 0.95;
            }
        };
        // Avoid mistaking missing buckets for a shorter period.
        if let Some(step) = step {
            if history
                .timestamps
                .windows(2)
                .any(|w| epoch_millis(w[1]).checked_sub(epoch_millis(w[0])) != Some(step))
            {
                return Self::Regular;
            }
        }
        for lag in 2..=96.min(n / 6) {
            consider(Self::Phase(lag), lag);
        }
        for &lag in periods {
            if lag > 96 && lag <= n / 6 {
                consider(Self::Phase(lag), lag);
            }
        }
        for lag in [3, 5, 12, 24] {
            consider(Self::Median(lag), lag);
            consider(Self::Mean(lag), lag);
        }
        // A nearly constant series with a few extreme impulses can
        // reward a flat median solely by ignoring the impulses. Avoid
        // committing to this reference based on the mean error alone.
        if let Self::Mean(k) | Self::Median(k) = best {
            let mut errors: Vec<_> = (k..n)
                .map(|i| (x[i] - best.local(&x[i - k..i])).abs())
                .filter(|v| v.is_finite())
                .collect();
            let average = errors.iter().sum::<f64>() / errors.len() as f64;
            if median(&mut errors) < 0.25 * average {
                return Self::Regular;
            }
        }
        best
    }

    fn local(self, w: &[f64]) -> f64 {
        if w.iter().any(|v| !v.is_finite()) {
            return f64::NAN;
        }
        if matches!(self, Self::Mean(_)) {
            return w.iter().sum::<f64>() / w.len() as f64;
        }
        let mut buf = [0.; 24];
        buf[..w.len()].copy_from_slice(w);
        median(&mut buf[..w.len()])
    }

    pub fn build(
        self,
        history: TimeSeriesInput,
        current: TimeSeriesInput,
        periods: &[usize],
        lags: usize,
        step: Option<i64>,
    ) -> Vec<f64> {
        let mut data = super::features(history, current, periods, lags, step, self);
        let Some(lag) = self.lag() else {
            return data;
        };
        let x = [history.values, current.values].concat();
        let times = [history.timestamps, current.timestamps].concat();
        let mut offsets = Vec::with_capacity(current.len());
        let mut last = history
            .values
            .iter()
            .rev()
            .copied()
            .find(|v| v.is_finite())
            .unwrap_or(f64::NAN);
        for i in history.len()..x.len() {
            if i < lag {
                offsets.push(f64::NAN);
                continue;
            }
            let at = |lag: usize| -> Option<f64> {
                let j = i.checked_sub(lag)?;
                if let Some(dt) = step {
                    if epoch_millis(times[i]).checked_sub(epoch_millis(times[j]))?
                        != dt.checked_mul(lag as i64)?
                    {
                        return None;
                    }
                }
                x[j].is_finite().then_some(x[j])
            };
            let prev = at(1).unwrap_or(f64::NAN);
            let value = match self {
                Self::Fixed | Self::Regular => unreachable!(),
                Self::Mean(k) | Self::Median(k) if at(k).is_some() => self.local(&x[i - k..i]),
                Self::Phase(k) => {
                    let mut buf = [0.; 5];
                    let mut n = 0;
                    for j in 1..=5 {
                        if let Some(v) = at(k * j) {
                            buf[n] = v;
                            n += 1;
                        }
                    }
                    if n > 0 {
                        median(&mut buf[..n])
                    } else {
                        prev
                    }
                }
                _ => prev,
            };
            // Skip the initial training rows without a reference. Predictions
            // after a gap can fall back to the most recent finite history.
            let offset = if value.is_finite() { value } else { prev };
            offsets.push(if offset.is_finite() {
                offset
            } else if history.is_empty() {
                f64::NAN
            } else {
                last
            });
            if x[i].is_finite() {
                last = x[i];
            }
        }
        // For cyclic series express level features relative to the
        // expected phase. Calendar columns and standard deviation are
        // already independent of the level. Keep the raw offset last.
        if matches!(self, Self::Phase(_)) {
            for (column, values) in data.chunks_exact_mut(current.len()).enumerate().skip(14) {
                if column == 15 {
                    continue;
                }
                for (v, offset) in values.iter_mut().zip(&offsets) {
                    *v -= offset;
                }
            }
        }
        data.extend(offsets);
        data
    }

    pub fn predict(self, scorer: &super::Scorer, data: &[f64], n: usize) -> Vec<f64> {
        let y = scorer.predict(&perpetual::Matrix::new(data, n, data.len() / n));
        self.restore(data, y)
    }

    pub fn restore(self, data: &[f64], mut y: Vec<f64>) -> Vec<f64> {
        let n = y.len();
        if self.lag().is_some() {
            for (v, offset) in y.iter_mut().zip(&data[data.len() - n..]) {
                *v += offset;
            }
        }
        y
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn times(n: usize) -> Vec<f64> {
        (0..n).map(|i| i as f64 * 60.).collect()
    }

    #[test]
    fn discovers_unknown_period_and_requires_repeatability() {
        let mut t = times(360);
        let mut y: Vec<_> = (0..360).map(|i| (i % 9) as f64).collect();
        let choose =
            |t: &[f64], y: &[f64]| Plan::select(TimeSeriesInput::new(t, y), &[1440], Some(60_000));
        assert_eq!(choose(&t, &y), Plan::Phase(9));
        assert_eq!(choose(&t[..120], &y[..120]), Plan::Regular);
        assert_eq!(choose(&t, &[1.; 360]), Plan::Regular);
        t[47] += 1.;
        assert_eq!(choose(&t, &y), Plan::Regular);
        t[47] -= 1.;
        for (i, x) in y[180..].iter_mut().enumerate() {
            *x = i as f64;
        }
        assert_eq!(choose(&t, &y), Plan::Regular);
    }

    #[test]
    fn rolling_references_use_the_past_and_preserve_prefixes() {
        let t = times(60);
        let x: Vec<_> = (0..60).map(|i| (i % 11) as f64).collect();
        let past = TimeSeriesInput::new(&t[..56], &x[..56]);
        for plan in [Plan::Mean(5), Plan::Median(12), Plan::Phase(11)] {
            let build = |v: &[f64]| {
                plan.build(
                    past,
                    TimeSeriesInput::new(&t[56..56 + v.len()], v),
                    &[11],
                    3,
                    Some(60000),
                )
            };
            let a = build(&x[56..]);
            let b = build(&[x[56], 9999.]);
            for (a, b) in a.chunks_exact(4).zip(b.chunks_exact(2)) {
                assert_eq!(&a[..2], b);
            }
            let expected = match plan {
                Plan::Mean(_) => (7. + 8. + 9. + 10. + 0.) / 5.,
                Plan::Median(_) => 4.5,
                Plan::Phase(_) => 1.,
                _ => unreachable!(),
            };
            assert_eq!(a[a.len() - 4], expected);
        }
    }

    #[test]
    fn gaps_clear_rolling_state_and_preserve_exact_lags() {
        let h = TimeSeriesInput::new(&[0., 60., 120.], &[1., 2., 3.]);
        let v = TimeSeriesInput::new(&[240., 300.], &[4., 5.]);
        let build = |plan: Plan| plan.build(h, v, &[], 3, Some(60_000));
        let auto = build(Plan::Regular);
        assert!(auto[14 * 2].is_nan() && auto[19 * 2].is_nan());
        assert_eq!(auto[20 * 2], 3.);
        assert_eq!(auto[18 * 2 + 1], 4.);
        assert!(auto[20 * 2 + 1].is_nan());
        assert_eq!(auto[21 * 2 + 1], 3.);
        assert_eq!(build(Plan::Fixed)[19 * 2], 3.);
    }

    #[test]
    fn sparse_pulse_variance_excludes_quiet_buckets() {
        let mut offsets = [0.; 100];
        let errors = [0., 1., -1., 0.].repeat(25);
        assert!(super::super::intervals::pulse_sigma(&offsets, &errors).is_none());
        offsets[76..].fill(10.);
        let pulse = super::super::intervals::pulse_sigma(&offsets, &errors).unwrap();
        assert_eq!(
            pulse,
            super::super::intervals::residual_sigma(&errors[76..]).unwrap()
        );
        offsets.fill(10.);
        assert!(super::super::intervals::pulse_sigma(&offsets, &errors).is_none());
    }
}
