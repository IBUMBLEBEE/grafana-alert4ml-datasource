//! Robust context for adaptive intervals. Reconstruct from this request so a
//! refresh never counts the same value twice. A sample can affect its own
//! alarm, but only later samples' bounds.
use super::adaptive::{phase_medians, MIN_LEVEL};
use rsod_core::{types::epoch_millis, TimeSeriesInput};

fn median(values: &mut [f64]) -> f64 {
    let n = values.len();
    let (left, mid, _) = values.select_nth_unstable_by(n / 2, f64::total_cmp);
    if n.is_multiple_of(2) {
        0.5 * *mid + 0.5 * left.iter().copied().fold(f64::NEG_INFINITY, f64::max)
    } else {
        *mid
    }
}

// Low-valued measurements such as durations can be dense too. Preserve
// dynamic intervals for small integer counts and zero-heavy series.
pub(super) fn continuous(history: &[f64], usable: usize) -> bool {
    usable >= 48
        && history
            .iter()
            .filter(|&&x| x.is_finite() && x > 0. && x.fract() != 0.)
            .count()
            * 2
            >= usable
        && history.iter().filter(|&&x| x > 0. && x.is_finite()).count() * 10 >= 9 * usable
}

// When the centre is quiet but the tails are heavy (e.g. recurring load
// bursts), a smaller change in the centre can be hidden by a wide interval.
// Winsorize before averaging so that one extreme value has bounded influence.
struct Drift {
    width: usize,
    center: f64,
    scale: f64,
}
impl Drift {
    fn fit(clipped: &[f64], width: usize, level: f64) -> Self {
        let mut sum: f64 = clipped[..width].iter().sum();
        let mut sums = Vec::with_capacity(clipped.len() - width + 1);
        sums.push(sum);
        for i in width..clipped.len() {
            sum += clipped[i] - clipped[i - width];
            sums.push(sum);
        }
        let center = median(&mut sums);
        for v in &mut sums {
            *v = (*v - center).abs();
        }
        let scale = median(&mut sums).max(width as f64 * 0.002 * level);
        Self {
            width,
            center,
            scale,
        }
    }
}

// Scores are in historical MADs. Require two confirmations to enter,
// then four quiet samples to clear a slowly drifting baseline.
#[derive(Default)]
struct Recovery {
    pending: i8,
    side: i8,
    quiet: usize,
}

impl Recovery {
    fn update(&mut self, score: f64) -> i8 {
        let side = if score.abs() < 6.5 {
            0
        } else if score > 0. {
            1
        } else {
            -1
        };
        if side != 0 && self.pending == side {
            self.side = side;
        }
        self.pending = side;
        if score.abs() < 3. {
            self.quiet += 1;
            if self.quiet >= 4 {
                self.side = 0;
            }
        } else {
            self.quiet = 0;
        }
        self.side
    }
}

// Shifts use -1 for declines, +1 for increases and 0 for no evidence.
#[derive(Default)]
struct Trend {
    previous: f64,
    side: i8,
}

impl Trend {
    fn update(&mut self, run: &[f64], value: f64, z: f64, noisy: bool) -> i8 {
        let n = run.len();
        if n < 2 || noisy || z * f64::from(self.side) < 0.5 {
            self.side = 0;
        }
        // On noisy counts only promote a near miss on a continuing ramp.
        if n >= 2
            && z.abs() > 0.75
            && self.previous.abs() > 0.75
            && z * self.previous > 0.
            && (!noisy || ((value - run[n - 1]) * z > 0. && (run[n - 1] - run[n - 2]) * z > 0.))
        {
            self.side = if z > 0. { 1 } else { -1 };
        }
        self.previous = z;
        self.side
    }
}

struct Level {
    center: f64,
    threshold: f64,
    stable: bool,
    drift: Option<[Drift; 2]>,
    cap: f64,
}

impl Level {
    // Protect the reference from recent contamination. Only a concentrated
    // baseline supports level tests independent of the point prediction.
    fn fit(input: TimeSeriesInput, step: i64) -> Option<Self> {
        let prior = &input.values[..input.len() / 2];
        let mut early: Vec<_> = prior.iter().copied().filter(|v| v.is_finite()).collect();
        if early.len() < 48 {
            return None;
        }
        let center = median(&mut early);
        for v in &mut early {
            *v = (*v - center).abs();
        }
        let mad = median(&mut early);
        if center <= 0. || mad >= center * 0.08 {
            return None;
        }
        let stable = early.iter().filter(|&&d| d < 0.20 * center).count() * 10 >= 9 * early.len();
        let cap = 5. * mad;
        let threshold = cap.max(0.12 * center);
        // A repeated high plateau is a normal part of some seasonal series.
        let runs = prior
            .windows(12)
            .filter(|w| {
                w.iter()
                    .filter(|&&x| (x - center).abs() > threshold)
                    .count()
                    >= 7
            })
            .count();
        if runs * 20 > prior.len() {
            return None;
        }
        let drift = if !stable
            && cap > 0.
            && prior.len() >= 384
            && early.len() == prior.len()
            && input.timestamps[..prior.len()]
                .windows(2)
                .all(|t| epoch_millis(t[1]).checked_sub(epoch_millis(t[0])) == Some(step))
        {
            let clipped: Vec<_> = prior
                .iter()
                .map(|v| (v - center).clamp(-cap, cap))
                .collect();
            Some([24, 96].map(|width| Drift::fit(&clipped, width, center)))
        } else {
            None
        };
        Some(Self {
            center,
            threshold,
            stable,
            drift,
            cap,
        })
    }

    fn observe(&self, run: &[f64], recovery: &mut Recovery) -> i8 {
        if run.len() < 12 {
            return 0;
        }
        let mut score = 0f64;
        for band in self.drift.iter().flatten() {
            if run.len() >= band.width {
                let sum: f64 = run[run.len() - band.width..]
                    .iter()
                    .map(|v| (v - self.center).clamp(-self.cap, self.cap))
                    .sum();
                let z = (sum - band.center) / band.scale;
                if z.abs() > score.abs() {
                    score = z;
                }
            }
        }
        let slow = recovery.update(score);
        let window = &run[run.len() - 12..];
        for side in [-1, 1] {
            if window
                .iter()
                .filter(|&&v| f64::from(side) * (v - self.center) > self.threshold)
                .count()
                >= 7
            {
                return side;
            }
        }
        slow
    }

    // Allow a new baseline only after a long, quiet, non-flat plateau.
    // Recurring peaks, missing data and outages must not pass this test.
    fn settled(&self, previous: &[f64]) -> Option<f64> {
        if !self.stable
            || !previous
                .iter()
                .any(|&v| (v - self.center).abs() >= self.center * 0.12)
        {
            return None;
        }
        let mut buf = [0.; 128];
        let values = &mut buf[..previous.len()];
        values.copy_from_slice(previous);
        let new = median(values);
        if new < self.center * 0.5 || (new - self.center).abs() < self.center * 0.12 {
            return None;
        }
        let count = previous
            .iter()
            .filter(|&&x| (x - new).abs() < new * 0.15)
            .count();
        (count * 100 >= 94 * previous.len()
            && previous.iter().filter(|&&x| x != new).count() * 4 >= previous.len())
        .then_some(new)
    }
}

// On slowly changing counts, a recent incident can distort the lag
// features. Require agreement from at least two thirds of the previous
// samples before using this fallback when no reliable phase is available.
pub(super) fn local_level(previous: &[f64]) -> Option<f64> {
    let mut buf = [0.; 36];
    buf.copy_from_slice(previous);
    let level = median(&mut buf);
    (level > 0.
        && previous
            .iter()
            .filter(|&&v| (v - level).abs() <= 0.10 * level)
            .count()
            >= 24)
        .then_some(level)
}

pub(super) struct Context {
    level: Option<Level>,
    floor: f64,
    reliable_periods: Vec<usize>,
    smooth: bool,
    small: bool,
    step: i64,
    settle: usize,
}

impl Context {
    pub(super) fn new(
        history: TimeSeriesInput<'_>,
        step: i64,
        periods: &[usize],
        sigma: f64,
        small: bool,
    ) -> Self {
        let x = history.values;
        let level = Level::fit(history, step);
        let mut deltas: Vec<_> = x
            .windows(2)
            .zip(history.timestamps.windows(2))
            .filter(|(_, t)| epoch_millis(t[1]).checked_sub(epoch_millis(t[0])) == Some(step))
            .map(|(v, _)| (v[1] - v[0]).abs())
            .filter(|d| d.is_finite())
            .collect();
        let delta = if deltas.len() < 24 {
            0.
        } else {
            median(&mut deltas)
        };
        // Smooth series can have very small training residuals even when
        // next-step noise is material, especially with only one full cycle.
        let smooth = !small
            && delta > 0.
            && x.iter()
                .filter(|&&v| v.is_finite() && v >= 25. * delta)
                .count()
                * 2
                >= x.len();
        let floor = if small {
            (4. * sigma).max(1.8 * delta)
        } else if smooth {
            4.5 * delta
        } else {
            0.
        };
        let reliable_periods = periods
            .iter()
            .copied()
            .filter(|&lag| {
                let mut pairs = 0;
                let mut close = 0;
                for (i, j) in super::lag_pairs(history.timestamps, lag, Some(step)) {
                    if x[i].is_finite() && x[j].is_finite() && x[j] > 0. {
                        pairs += 1;
                        if (x[i] - x[j]).abs() <= 0.10 * x[j] {
                            close += 1;
                        }
                    }
                }
                pairs >= 48
                    && if small {
                        level.is_none() && close * 5 >= pairs * 4
                    } else {
                        close * 2 >= pairs
                    }
            })
            .collect();
        let settle = (28_800_000 / step).clamp(24, 128) as usize;
        Self {
            level,
            floor,
            reliable_periods,
            smooth,
            small,
            step,
            settle,
        }
    }

    pub(super) fn adjust(
        &self,
        history: TimeSeriesInput<'_>,
        current: TimeSeriesInput<'_>,
        pred: &[f64],
        lower: &mut [f64],
        upper: &mut [f64],
    ) -> Vec<i8> {
        let seasonal = !self.reliable_periods.is_empty();
        let levels = seasonal.then(|| {
            phase_medians(
                history,
                current.timestamps,
                self.step,
                &self.reliable_periods,
                if self.small {
                    f64::MIN_POSITIVE
                } else {
                    MIN_LEVEL
                },
            )
        });
        let mut shifts = vec![0; current.len()];
        let mut recovery = Recovery::default();
        // Seed at most two long drift windows across a model boundary.
        let tail = history.len().saturating_sub(192);
        let mut last = None;
        let mut run = Vec::with_capacity(history.len() - tail + current.len());
        for (&t, &v) in history.timestamps[tail..]
            .iter()
            .zip(&history.values[tail..])
        {
            let t = epoch_millis(t);
            if last != t.checked_sub(self.step) || !v.is_finite() || v < 0. {
                run.clear();
            }
            if v.is_finite() && v >= 0. {
                run.push(v);
            }
            last = Some(t);
        }
        if let Some(level) = self.level.as_ref().filter(|l| l.drift.is_some()) {
            for i in 24..=run.len() {
                level.observe(&run[..i], &mut recovery);
            }
        }
        let mut trend = Trend::default();
        let noisy = !self.small && !seasonal;
        for i in 0..current.len() {
            let t = epoch_millis(current.timestamps[i]);
            let v = current.values[i];
            if last != t.checked_sub(self.step) {
                run.clear();
                recovery = Recovery::default();
            }
            last = Some(t);
            if !lower[i].is_finite() || !upper[i].is_finite() || lower[i] > upper[i] {
                run.clear();
                recovery = Recovery::default();
                continue;
            }
            let mut cover = |center: f64, radius: f64| {
                lower[i] = lower[i].min((center - radius).max(0.));
                upper[i] = upper[i].max(center + radius);
            };
            if self.floor > 0. {
                cover(pred[i], self.floor);
            }
            let phase = levels.as_ref().and_then(|a| a[i]);
            let local = if self.smooth && !seasonal && run.len() >= 36 {
                local_level(&run[run.len() - 36..]).filter(|&v| {
                    self.level
                        .as_ref()
                        .is_none_or(|l| (v - l.center).abs() <= l.threshold)
                })
            } else {
                None
            };
            if let Some(center) = phase.or(local) {
                cover(center, 0.15 * center);
            }
            let mut settled = false;
            if let Some(level) = &self.level {
                if run.len() >= self.settle {
                    if let Some(center) = level.settled(&run[run.len() - self.settle..]) {
                        cover(center, 0.20 * center);
                        settled = true;
                    }
                }
            }
            let up = upper[i] - pred[i];
            if noisy {
                upper[i] += 0.05 * up.max(0.);
            }
            if !v.is_finite() || v < 0. {
                run.clear();
                recovery = Recovery::default();
                continue;
            }
            let recovered = local.is_some_and(|c| (v - c).abs() <= 0.12 * c);
            if settled || recovered {
                trend = Trend::default();
                recovery = Recovery::default();
                run.push(v);
                continue;
            }
            let error = v - pred[i];
            let width = if error >= 0. { up } else { pred[i] - lower[i] };
            let z = if width > 0. { error / width } else { 0. };
            // A predictable trough may sit near the edge of the interval.
            // Do not accumulate residual evidence inside its phase band.
            if phase.is_some_and(|c| (v - c).abs() <= 0.15 * c) {
                trend = Trend::default();
            } else {
                shifts[i] = trend.update(&run, v, z, noisy);
            }
            run.push(v);
            if let Some(level) = &self.level {
                let side = level.observe(&run, &mut recovery);
                if side != 0 {
                    shifts[i] = side;
                }
            }
        }
        shifts
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn continuous_requires_dense_fractional_history() {
        assert!(continuous(&[0.125; 48], 48));
        assert!(!continuous(&[0.125; 47], 47));
        assert!(!continuous(&[3.; 48], 48));
        assert!(!continuous(&[0., 0.125].repeat(24), 48));
    }

    #[test]
    fn slow_drift_needs_confirmation_and_consecutive_recovery() {
        let mut r = Recovery::default();
        for score in [9., 0., -8., 7.] {
            assert_eq!(r.update(score), 0);
        }
        assert_eq!(r.update(7.), 1);
        for score in [0., 0., 4., 0., 0., 0.] {
            assert_eq!(r.update(score), 1);
        }
        assert_eq!(r.update(0.), 0);
    }

    #[test]
    fn repeated_high_plateaus_do_not_define_a_shift() {
        let mut x = vec![100.; 1000];
        for i in (0..1000).step_by(100) {
            x[i..i + 12].fill(180.);
        }
        let t: Vec<_> = (0..1000).map(f64::from).collect();
        assert!(Level::fit(TimeSeriesInput::new(&t, &x), 1000).is_none());
    }

    #[test]
    fn settlement_excludes_outages_and_freezes() {
        let t: Vec<_> = (0..100).map(f64::from).collect();
        let level = Level::fit(TimeSeriesInput::new(&t, &[100.; 100]), 1000).unwrap();
        assert!(level.settled(&[0.; 96]).is_none());
        assert!(level.settled(&[150.; 96]).is_none());
        assert!(level.settled(&[20., 21.].repeat(48)).is_none());
        assert!(level.settled(&[150., 151.].repeat(48)).is_some());
    }

    fn evaluate(t: &[f64], x: &[f64]) -> (Vec<i8>, Vec<f64>, Vec<f64>) {
        let times: Vec<_> = (0..200).map(f64::from).collect();
        let history = TimeSeriesInput::new(&times, &[100.; 200]);
        let context = Context::new(history, 1000, &[], 2., false);
        let mut lo = vec![50.; x.len()];
        let mut hi = vec![150.; x.len()];
        let shifts = context.adjust(
            history,
            TimeSeriesInput::new(t, x),
            &vec![100.; x.len()],
            &mut lo,
            &mut hi,
        );
        (shifts, lo, hi)
    }

    #[test]
    fn gap_or_invalid_point_breaks_a_persistent_shift() {
        let mut times: Vec<_> = (200..219).map(f64::from).collect();
        let mut x = [125.; 19];
        assert_eq!(evaluate(&times, &x).0[5..8], [0, 1, 1]);
        x[6] = f64::NAN;
        // A new run must contain a full window of twelve observations.
        let interrupted = evaluate(&times, &x).0;
        assert_eq!(interrupted[..18], [0; 18]);
        assert_eq!(interrupted[18], 1);
        for t in &mut times[6..] {
            *t += 1.;
        }
        let after_gap = evaluate(&times, &[125.; 19]).0;
        assert_eq!(after_gap[..17], [0; 17]);
        assert_eq!(after_gap[17..], [1, 1]);
    }

    #[test]
    fn changing_or_removing_the_latest_value_cannot_change_its_interval() {
        let t: Vec<_> = (200..335).map(f64::from).collect();
        let mut x = [170., 171.].repeat(67);
        let (prefix, _, _) = evaluate(&t[..134], &x);
        x.push(169.);
        let (s, l, h) = evaluate(&t, &x);
        assert_eq!(prefix, s[..134]);
        // 121 of the previous 128 values meet the 94% agreement test.
        assert_eq!(s[120], 1);
        assert_eq!(s[121], 0);
        assert!(h[121] > h[120]);
        for v in [f64::NAN, -1., 0., 500.] {
            x[134] = v;
            let (_, lo, hi) = evaluate(&t, &x);
            assert_eq!(l, lo);
            assert_eq!(h, hi);
        }
    }

    #[test]
    fn a_return_to_normal_stops_the_fast_signal_immediately() {
        let mut trend = Trend::default();
        assert_eq!(trend.update(&[1., 1.], 1.8, 0.8, false), 0);
        assert_eq!(trend.update(&[1., 1.8], 1.9, 0.9, false), 1);
        assert_eq!(trend.update(&[1.8, 1.9], 1.1, 0.1, false), 0);
    }
}
