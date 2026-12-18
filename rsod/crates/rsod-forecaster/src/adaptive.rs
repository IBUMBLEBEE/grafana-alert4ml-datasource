//! Count-specific Forecast decisions. Reconstruct state from the supplied
//! observations at each anchor so a refresh or zoom cannot advance it twice.
use rsod_core::types::epoch_millis;
use rsod_core::{DetectionResult, TimeSeriesInput};

pub(super) const MIN_HISTORY: usize = 21;
pub(super) const MIN_LEVEL: f64 = 20.;

pub(super) fn dense(history: &[f64], usable: usize) -> bool {
    history
        .iter()
        .filter(|&&x| x.is_finite() && x >= MIN_LEVEL)
        .count()
        * 5
        >= usable * 4
}

fn adjacent(a: f64, b: f64, step: i64) -> bool {
    epoch_millis(b).checked_sub(epoch_millis(a)) == Some(step)
}

/// With too little history for a second fit, evaluate persistence on the
/// most recent uninterrupted run. Never estimate its width on current data.
pub(super) fn persistence(
    history: TimeSeriesInput<'_>,
    current: TimeSeriesInput<'_>,
    step: i64,
) -> rsod_core::Result<DetectionResult> {
    let mut changes = Vec::new();
    for i in (1..history.len()).rev().take(100) {
        let (a, b) = (history.values[i - 1], history.values[i]);
        if !adjacent(history.timestamps[i - 1], history.timestamps[i], step)
            || !a.is_finite()
            || !b.is_finite()
            || a < MIN_LEVEL
            || b < MIN_LEVEL
        {
            break;
        }
        changes.push((b - a) / a);
    }
    let mut absolute: Vec<_> = changes.iter().map(|x| x.abs()).collect();
    absolute.sort_unstable_by(f64::total_cmp);
    let n = changes.len();
    if n < MIN_HISTORY - 1 || absolute[n / 2] > 0.15 || absolute[9 * n / 10] > 0.30 {
        return DetectionResult::warming_up(current,
            "Short history needs 20 consecutive, stable count changes for a previous-value forecast");
    }
    changes.sort_unstable_by(f64::total_cmp);
    let down = (-changes[n / 20]).clamp(0.20, 0.50);
    let up = changes[n - 1 - n / 20].clamp(0.25, 0.60);
    let mut previous = (
        history.timestamps[history.len() - 1],
        history.values[history.len() - 1],
    );
    let mut pred = Vec::with_capacity(current.len());
    let mut lower = Vec::with_capacity(current.len());
    let mut upper = Vec::with_capacity(current.len());
    for (&time, &value) in current.timestamps.iter().zip(current.values) {
        let (last, x) = previous;
        let p = if adjacent(last, time, step) && x.is_finite() && x >= 0. {
            x
        } else {
            f64::NAN
        };
        pred.push(p);
        lower.push((p - (p * down).max(1.)).max(0.));
        upper.push(p + (p * up).max(1.));
        previous = (time, value);
    }
    DetectionResult::from_bounds(
        current
            .timestamps
            .iter()
            .copied()
            .map(epoch_millis)
            .collect(),
        current.values.to_vec(),
        pred,
        lower,
        upper,
        "Missing previous count at the detection interval",
    )
}

#[derive(Clone, Copy, Default)]
pub(super) struct PatternOptions {
    pub shifts: bool,
    pub freezes: bool,
}

/// Exact phase matches from before the model anchor, longest period first.
/// Do not let the current block supply its own reference, even for long queries.
pub(super) fn seasonal_levels(
    history: TimeSeriesInput<'_>,
    times: &[f64],
    step: i64,
    periods: &[usize],
) -> Vec<Option<f64>> {
    phase_medians(history, times, step, periods, MIN_LEVEL)
}

pub(super) fn phase_medians(
    history: TimeSeriesInput<'_>,
    times: &[f64],
    step: i64,
    periods: &[usize],
    minimum: f64,
) -> Vec<Option<f64>> {
    let Some(&last) = history.timestamps.last() else {
        return vec![None; times.len()];
    };
    let last = epoch_millis(last);
    let mut periods: Vec<_> = periods
        .iter()
        .filter_map(|&lag| step.checked_mul(i64::try_from(lag).ok()?))
        .filter(|&period| period > 0)
        .collect();
    periods.sort_unstable_by(|a, b| b.cmp(a));
    periods.dedup();
    times
        .iter()
        .map(|&time| {
            let time = epoch_millis(time);
            periods.iter().find_map(|&period| {
                let offset = time.checked_sub(last)?.rem_euclid(period);
                let mut target = if offset == 0 {
                    last
                } else {
                    last.checked_sub(period - offset)?
                };
                let mut samples = [0.; 7];
                let mut n = 0;
                for _ in 0..samples.len() {
                    if target < epoch_millis(history.timestamps[0]) {
                        break;
                    }
                    if let Ok(i) = history
                        .timestamps
                        .binary_search_by_key(&target, |&t| epoch_millis(t))
                    {
                        let x = history.values[i];
                        if x.is_finite() && x >= 0. {
                            samples[n] = x;
                            n += 1;
                        }
                    }
                    let Some(earlier) = target.checked_sub(period) else {
                        break;
                    };
                    target = earlier;
                }
                if n < 3 {
                    return None;
                }
                samples[..n].sort_unstable_by(f64::total_cmp);
                let median = samples[(n - 1) / 2] * 0.5 + samples[n / 2] * 0.5;
                (median >= minimum).then_some(median)
            })
        })
        .collect()
}

#[derive(Debug, PartialEq, Eq)]
enum Pattern {
    Decline,
    Increase,
    Freeze,
}

#[derive(Default)]
struct Patterns {
    last: Option<i64>,
    recent: Vec<f64>,
    repeats: usize,
    frozen: bool,
}

impl Patterns {
    fn push(&mut self, time: i64, x: f64, step: i64, options: PatternOptions) -> Option<Pattern> {
        if self.last.and_then(|t| time.checked_sub(t)) != Some(step) || !x.is_finite() || x < 0. {
            self.recent.clear();
            self.repeats = 0;
            self.frozen = false;
        }
        self.last = Some(time);
        if !x.is_finite() || x < 0. {
            return None;
        }
        if self.recent.last() == Some(&x) {
            self.repeats += 1;
        } else {
            self.repeats = 1;
            self.frozen = false;
        }
        if self.recent.len() == 16 {
            self.recent.remove(0);
        }
        self.recent.push(x);
        let n = self.recent.len();
        // Require a variable pre-run window. Never label a long quiet run
        // just because a query begins partway through it.
        if options.freezes && self.repeats == 4 && n == 16 && x >= MIN_LEVEL {
            let prior = &self.recent[..12];
            let distinct = prior
                .iter()
                .enumerate()
                .filter(|(i, v)| !prior[..*i].contains(v))
                .count();
            self.frozen = distinct >= 7;
        }
        if self.frozen {
            return Some(Pattern::Freeze);
        }
        if !options.shifts || n < 9 {
            return None;
        }
        // Anchor the comparison before the three confirmation points. This
        // captures persistent level shifts and ramps even if the fit follows.
        let mut earlier = [0.; 6];
        earlier.copy_from_slice(&self.recent[n - 9..n - 3]);
        earlier.sort_unstable_by(f64::total_cmp);
        let level = (earlier[2] + earlier[3]) / 2.;
        if level < MIN_LEVEL {
            return None;
        }
        let latest = &self.recent[n - 3..];
        let mean = latest.iter().sum::<f64>() / 3.;
        if mean < 0.70 * level && latest.iter().all(|v| *v < 0.80 * level) {
            Some(Pattern::Decline)
        } else if mean > 1.30 * level && latest.iter().all(|v| *v > 1.20 * level) {
            Some(Pattern::Increase)
        } else {
            None
        }
    }
}

/// Confirm the raw transition with two consecutive same-side residuals.
/// The fitted model must also have missed at least one point by a wider
/// margin. A previous-value forecast follows each new observation directly.
pub(super) fn apply_patterns(
    history: TimeSeriesInput<'_>,
    result: &mut DetectionResult,
    step: i64,
    options: PatternOptions,
    seasonal: Option<&[Option<f64>]>,
) -> Option<String> {
    let mut state = Patterns::default();
    // Only the last 16 observations affect the next decision, except for
    // an ongoing freeze. Replay its start and the 12 preceding values too.
    let mut start = history.len().saturating_sub(16);
    if options.freezes {
        let mut run = history.len().saturating_sub(1);
        while run > 0
            && history.values[run - 1] == history.values[run]
            && adjacent(history.timestamps[run - 1], history.timestamps[run], step)
        {
            run -= 1;
        }
        start = start.min(run.saturating_sub(12));
    }
    for (&time, &x) in history.timestamps[start..]
        .iter()
        .zip(&history.values[start..])
    {
        state.push(
            epoch_millis(time),
            x,
            step,
            PatternOptions {
                shifts: false,
                ..options
            },
        );
    }
    let valid = result.validity.as_ref()?;
    let lower = result.lower_bound.as_ref()?;
    let upper = result.upper_bound.as_ref()?;
    let mut latest = None;
    let mut evidence = [0.; 3];
    for (i, &time) in result.timestamps.iter().enumerate() {
        let x = result.observed_values[i];
        if !valid[i] || x < 0. || state.last.and_then(|t| time.checked_sub(t)) != Some(step) {
            evidence.fill(0.);
        }
        let p = result.values[i];
        let width = if x > p { upper[i] - p } else { p - lower[i] };
        evidence.rotate_left(1);
        evidence[2] = if valid[i] && x >= 0. && width > 0. {
            (x - p) / width
        } else {
            0.
        };
        latest = state.push(time, x, step, options).filter(|pattern| {
            if !valid[i] {
                return false;
            }
            let side = match pattern {
                Pattern::Freeze => return true,
                Pattern::Increase => 1.,
                Pattern::Decline => -1.,
            };
            if let Some(level) = seasonal.and_then(|levels| levels[i]) {
                if side * (x - level) <= 0.20 * level {
                    return false;
                }
            }
            evidence[1..].iter().all(|v| side * v > 0.20)
                && (seasonal.is_none() || evidence.iter().any(|v| side * v > 0.60))
        });
        if latest.is_some() {
            result.anomalies[i] = 1.;
        }
    }
    latest.map(|pattern| {
        match pattern {
            Pattern::Freeze => "freeze",
            Pattern::Decline => "sustained decline",
            Pattern::Increase => "sustained increase",
        }
        .to_owned()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{forecast_impl, ForecasterOptions, IntervalMode};
    const STEP: i64 = 300_000;
    const BOTH: PatternOptions = PatternOptions {
        shifts: true,
        freezes: true,
    };

    fn short(hist: &[f64], current: &[f64], patterns: bool) -> DetectionResult {
        let times: Vec<_> = (0..hist.len() + current.len())
            .map(|i| i as f64 * 300.)
            .collect();
        forecast_impl(
            TimeSeriesInput::new(&times[hist.len()..], current),
            TimeSeriesInput::new(&times[..hist.len()], hist),
            &ForecasterOptions::default(),
            None,
            crate::Policy {
                mode: IntervalMode::Adaptive,
                patterns: if patterns {
                    BOTH
                } else {
                    PatternOptions::default()
                },
                step_ms: Some(STEP),
                ..Default::default()
            },
        )
        .unwrap()
    }

    #[test]
    fn short_forecast_requires_stable_recent_history_and_is_causal() {
        for h in [vec![100.; 20], [100., 200.].repeat(12)] {
            assert_eq!(short(&h, &[100.], true).validity.unwrap(), [false]);
        }
        let a = short(&[100.; 21], &[110., 115., f64::NAN, 100., 100.], true);
        let b = short(&[100.; 21], &[300., 100.], true);
        assert_eq!(a.values[..2], [100., 110.]);
        assert_eq!(a.upper_bound.unwrap()[0], b.upper_bound.unwrap()[0]);
        assert_eq!(a.validity.unwrap(), [true, true, false, false, true]);
        assert_eq!(b.anomalies[0], 1.);
    }

    #[test]
    fn continuous_shift_switch_preserves_forecasts_and_bounds() {
        let history = [1.02, 1.04, 1.05, 1.08, 1.06].repeat(24);
        let current = [1.8; 12];
        let enabled = short(&history, &current, true);
        let disabled = short(&history, &current, false);
        assert_eq!(enabled.values, disabled.values);
        assert_eq!(enabled.lower_bound, disabled.lower_bound);
        assert_eq!(enabled.upper_bound, disabled.upper_bound);
        let on = enabled.diagnostics.unwrap().forecast.unwrap();
        let off = disabled.diagnostics.unwrap().forecast.unwrap();
        assert!(on.shifts_enabled && !on.freezes_enabled);
        assert_eq!(on.latest_pattern.as_deref(), Some("sustained increase"));
        assert!(!off.patterns_enabled && off.latest_pattern.is_none());
        let sparse = short(&[1., 0., 2., 3.].repeat(30), &current, true);
        assert!(
            !sparse
                .diagnostics
                .unwrap()
                .forecast
                .unwrap()
                .patterns_enabled
        );
    }

    #[test]
    fn freeze_needs_a_variable_prefix_and_can_be_disabled() {
        let hist: Vec<_> = (100..124).map(f64::from).collect();
        let x = [123., 123., 123., 123., 123., 124.];
        assert_eq!(short(&hist, &x, true).anomalies, [0., 0., 1., 1., 1., 0.]);
        assert_eq!(short(&hist, &x, false).anomalies, [0.; 6]);
        assert_eq!(short(&[123.; 24], &[123.; 16], true).anomalies, [0.; 16]);
        let mut frozen = hist;
        frozen.extend([123.; 60]);
        assert_eq!(short(&frozen, &[123., 124.], true).anomalies, [1., 0.]);
        assert!(!dense(&[0.; 100], 100));
        assert!(!dense(&[1.; 100], 100));
    }

    #[test]
    fn gap_or_invalid_value_interrupts_a_run() {
        let mut state = Patterns::default();
        for i in 0..13 {
            state.push(i * STEP, 100. + i as f64, STEP, BOTH);
        }
        for i in [13, 14, 16, 17, 18] {
            assert_eq!(state.push(i * STEP, 112., STEP, BOTH), None);
        }
        state.push(19 * STEP, f64::NAN, STEP, BOTH);
        assert_eq!(state.push(20 * STEP, 112., STEP, BOTH), None);
    }

    #[test]
    fn phase_lookup_uses_only_exact_historical_matches() {
        // Slots 0, 4 and 8 define the longer period. Missing slot 6
        // must not cause the value in slot 7 to shift into its place.
        let times = [0., 1., 2., 3., 4., 5., 7., 8., 9.];
        let values = [100., 40., 30., 40., 110., 40., 999., 120., 40.];
        let h = TimeSeriesInput::new(&times, &values);
        let levels = seasonal_levels(h, &[10., 12., 20.], 1000, &[2, 4]);
        assert_eq!(levels, [Some(105.), Some(110.), Some(110.)]);
        assert_eq!(seasonal_levels(h, &[10.], 1000, &[4]), [None]);
        assert_eq!(seasonal_levels(h, &[12.5], 1000, &[4, 2]), [None]);
    }

    #[test]
    fn shifts_need_recent_errors_and_deviation_from_the_seasonal_level() {
        let h = TimeSeriesInput::new(&[0., 300., 600., 900., 1200., 1500.], &[100.; 6]);
        for (pred, level, enabled, expected) in [
            ([100., 100., 100.], 140., true, 0.),
            ([100., 139., 100.], 100., true, 0.),
            ([100., 100., 100.], 100., false, 0.),
            ([100., 100., 100.], 100., true, 1.),
        ] {
            let mut r = DetectionResult::from_bounds(
                vec![6 * STEP, 7 * STEP, 8 * STEP],
                vec![140.; 3],
                pred.to_vec(),
                pred.map(|p| p - 50.).to_vec(),
                pred.map(|p| p + 50.).to_vec(),
                "missing",
            )
            .unwrap();
            let options = PatternOptions {
                shifts: enabled,
                freezes: false,
            };
            apply_patterns(h, &mut r, STEP, options, Some(&[Some(level); 3]));
            assert_eq!(r.anomalies, [0., 0., expected]);
        }
    }

    #[test]
    fn freeze_toggle_is_independent_of_shifts() {
        for enabled in [false, true] {
            let mut state = Patterns::default();
            let options = PatternOptions {
                shifts: !enabled,
                freezes: enabled,
            };
            let mut latest = None;
            for i in 0..16 {
                latest = state.push(i * STEP, 100. + i.min(12) as f64, STEP, options);
            }
            assert_eq!(latest, enabled.then_some(Pattern::Freeze));
        }
    }

    #[test]
    fn decline_shift_and_anticipated_growth() {
        let mut state = Patterns::default();
        for (i, x) in [100., 101., 99., 100., 101., 99., 90., 80., 70., 60., 50.]
            .into_iter()
            .enumerate()
        {
            let signal = state.push(i as i64 * STEP, x, STEP, BOTH);
            if i == 10 {
                assert_eq!(signal, Some(Pattern::Decline));
            }
        }
        let history = TimeSeriesInput::new(&[0., 300., 600., 900., 1200., 1500.], &[100.; 6]);
        for (prediction, expected) in [(100., 1.), (140., 0.)] {
            let mut r = DetectionResult::from_bounds(
                vec![6 * STEP, 7 * STEP, 8 * STEP],
                vec![140.; 3],
                vec![prediction; 3],
                vec![prediction - 50.; 3],
                vec![prediction + 50.; 3],
                "missing",
            )
            .unwrap();
            apply_patterns(history, &mut r, STEP, BOTH, Some(&[None; 3]));
            assert_eq!(r.anomalies, [0., 0., expected]);
        }
    }
}
