//! Count-specific Forecast decisions. Reconstruct state from the supplied
//! observations at each anchor so a refresh or zoom cannot advance it twice.
use rsod_core::types::epoch_millis;
use rsod_core::{DetectionResult, TimeSeriesInput};

pub(super) const MIN_HISTORY: usize = 21;
const MIN_LEVEL: f64 = 20.;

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
    fn push(&mut self, time: i64, x: f64, step: i64) -> Option<Pattern> {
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
        if self.repeats == 4 && n == 16 && x >= MIN_LEVEL {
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
        if n < 9 {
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

/// When a fitted forecast already anticipates a level transition, avoid
/// firing on the raw change alone. Persistence follows its last observation
/// immediately, so only use this check with a trained model.
pub(super) fn apply_patterns(
    history: TimeSeriesInput<'_>,
    result: &mut DetectionResult,
    step: i64,
    trained: bool,
) -> Option<String> {
    let mut state = Patterns::default();
    for (&time, &x) in history.timestamps.iter().zip(history.values) {
        state.push(epoch_millis(time), x, step);
    }
    let valid = result.validity.as_ref()?;
    let lower = result.lower_bound.as_ref()?;
    let upper = result.upper_bound.as_ref()?;
    let mut latest = None;
    let mut evidence = [0i8; 3];
    for (i, &time) in result.timestamps.iter().enumerate() {
        let x = result.observed_values[i];
        if !valid[i] || state.last.and_then(|t| time.checked_sub(t)) != Some(step) {
            evidence.fill(0);
        }
        let p = result.values[i];
        evidence[i % 3] = if !valid[i] {
            0
        } else if x - p > 0.6 * (upper[i] - p) {
            1
        } else if p - x > 0.6 * (p - lower[i]) {
            -1
        } else {
            0
        };
        latest = state.push(time, x, step).filter(|pattern| {
            valid[i]
                && (!trained
                    || match pattern {
                        Pattern::Decline => evidence.contains(&-1),
                        Pattern::Increase => evidence.contains(&1),
                        Pattern::Freeze => true,
                    })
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

    fn short(hist: &[f64], current: &[f64], patterns: bool) -> DetectionResult {
        let times: Vec<_> = (0..hist.len() + current.len())
            .map(|i| i as f64 * 300.)
            .collect();
        forecast_impl(
            TimeSeriesInput::new(&times[hist.len()..], current),
            TimeSeriesInput::new(&times[..hist.len()], hist),
            &ForecasterOptions::default(),
            None,
            IntervalMode::Adaptive,
            patterns,
            Some(STEP),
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
    fn freeze_needs_a_variable_prefix_and_can_be_disabled() {
        let hist: Vec<_> = (100..124).map(f64::from).collect();
        let x = [123., 123., 123., 123., 123., 124.];
        assert_eq!(short(&hist, &x, true).anomalies, [0., 0., 1., 1., 1., 0.]);
        assert_eq!(short(&hist, &x, false).anomalies, [0.; 6]);
        assert_eq!(short(&[123.; 24], &[123.; 16], true).anomalies, [0.; 16]);
        assert!(!dense(&[0.; 100], 100));
        assert!(!dense(&[1.; 100], 100));
    }

    #[test]
    fn gap_or_invalid_value_interrupts_a_run() {
        let mut state = Patterns::default();
        for i in 0..13 {
            state.push(i * STEP, 100. + i as f64, STEP);
        }
        for i in [13, 14, 16, 17, 18] {
            assert_eq!(state.push(i * STEP, 112., STEP), None);
        }
        state.push(19 * STEP, f64::NAN, STEP);
        assert_eq!(state.push(20 * STEP, 112., STEP), None);
    }

    #[test]
    fn decline_shift_and_anticipated_growth() {
        let mut state = Patterns::default();
        for (i, x) in [100., 101., 99., 100., 101., 99., 90., 80., 70., 60., 50.]
            .into_iter()
            .enumerate()
        {
            let signal = state.push(i as i64 * STEP, x, STEP);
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
            apply_patterns(history, &mut r, STEP, true);
            assert_eq!(r.anomalies, [0., 0., expected]);
        }
    }
}
