//! Optional event bands for series where a stable increase may be accepted.
//! All evidence for a point comes from strictly earlier observations.
use super::TimeStack;
use std::collections::VecDeque;

const HORIZON: i64 = 6 * 3_600_000;
const BIAS_RUN: usize = 10;
const EVIDENCE: i64 = 4 * 3_600_000;

fn points(duration: i64, step: i64) -> usize {
    ((duration - 1) / step + 1) as usize
}

#[derive(Debug)]
pub(super) struct Events {
    step: i64,
    previous: Option<i64>,
    votes: VecDeque<f64>,
    window: usize,
    variable: bool,
    confirm_bias: bool,
    level: Level,
    breakout: Option<Breakout>,
}

impl Events {
    fn new(step: i64, variable: bool, early_breakout: bool) -> Self {
        Self {
            step,
            previous: None,
            votes: VecDeque::new(),
            window: points(EVIDENCE, step).min(72),
            variable,
            confirm_bias: false,
            level: Level::default(),
            breakout: (variable && early_breakout).then(Breakout::default),
        }
    }

    // Replay the raw tail for the rolling level. Bootstrap votes with the
    // symmetric scale at the UTC anchor so no prior model state is needed.
    pub(super) fn warm(
        &mut self,
        stack: &TimeStack,
        times: &[i64],
        values: &[f64],
        unit: i64,
        noise: f64,
        multiplier: f64,
    ) {
        let mut samples = Vec::new();
        let tail = if self.breakout.is_some() {
            self.window.max(4 + confirmation(self.step) as usize)
        } else {
            self.window
        };
        let count = points(HORIZON, self.step).max(tail);
        for i in times.len().saturating_sub(count)..times.len() {
            let t = times[i];
            self.check_gap(t);
            let x = values[i];
            if !stack.trusted(x) {
                self.reset();
                continue;
            }
            if times.len() - i <= tail {
                stack.collect(&mut samples, |k| {
                    let target = t.checked_sub(i64::from(k) * unit)?;
                    times[..i].binary_search(&target).ok().map(|j| values[j])
                });
                if let Some(center) = stack.center(&mut samples).filter(|_| samples.len() >= 2) {
                    let width = stack.width(&samples, center, noise, multiplier);
                    self.vote(x, center, center - width, center + width, &samples);
                } else {
                    self.clear_evidence();
                }
            }
            if self.variable {
                self.level.add(x, self.step);
            }
        }
    }

    fn clear_evidence(&mut self) {
        self.votes.clear();
        if let Some(b) = &mut self.breakout {
            *b = Breakout::default();
        }
    }

    fn reset(&mut self) {
        self.clear_evidence();
        self.level = Level::default();
    }

    fn check_gap(&mut self, t: i64) {
        if self
            .previous
            .is_some_and(|last| last.checked_add(self.step) != Some(t))
        {
            self.reset();
        }
        self.previous = Some(t);
    }

    fn vote(&mut self, x: f64, center: f64, lo: f64, hi: f64, samples: &[f64]) {
        let radius = if x > center { hi - center } else { center - lo };
        if self.votes.len() == self.window {
            self.votes.pop_front();
        }
        let z = if x == center {
            0.
        } else {
            (x - center) / radius
        };
        self.votes.push_back(z);
        if let Some(b) = &mut self.breakout {
            b.observe(z, x, center, samples);
        }
    }

    // Only restore the pointwise band after a run of same-side, in-band
    // observations. A single near-center sample can interrupt a real shift.
    fn confirmed(&self, direction: f64) -> bool {
        if !self.confirm_bias || !self.variable || self.votes.len() < BIAS_RUN {
            return false;
        }
        // Require two strong points in the last three. Once a shift is
        // recovering, older evidence alone can revive an isolated false alert.
        let mut strong = 0;
        for (age, &z) in self.votes.iter().rev().take(BIAS_RUN).enumerate() {
            let deviation = z * direction;
            if !(deviation > 0. && deviation < 1.) {
                return false;
            }
            strong += usize::from(deviation > 0.5);
            if age == 2 && strong < 2 {
                return false;
            }
        }
        strong > BIAS_RUN / 2
    }

    fn factor(&self, direction: f64) -> f64 {
        // Require both recent and sustained evidence in the same direction.
        // A short run of correlated errors alone is insufficient.
        let mut support = self.votes.iter().rev().map(|v| v * direction);
        if self.variable
            && self.window >= 5
            && support.clone().take(5).filter(|&v| v > 0.25).count() >= 3
            && support.clone().filter(|&v| v > 1.).count() >= self.window.div_ceil(10).max(4)
            && support.clone().filter(|&v| v > 0.25).count() >= self.window.div_ceil(2)
        {
            0.25
        } else if support.next().is_some_and(|v| v > 0.25) || self.confirmed(direction) {
            1.
        } else {
            1.25
        }
    }

    pub(super) fn bounds(
        &mut self,
        t: i64,
        x: f64,
        center: f64,
        lo: f64,
        hi: f64,
        samples: &[f64],
    ) -> (f64, f64) {
        self.check_gap(t);
        if !center.is_finite() || !lo.is_finite() || !hi.is_finite() {
            self.reset();
            return (lo, hi);
        }
        let mut lower = center - self.factor(-1.) * (center - lo);
        let mut upper = center + self.factor(1.) * (hi - center);
        if let Some(b) = &self.breakout {
            // Small correlated deviations can repeatedly set new records.
            // Only add alerts for material changes on positive baselines.
            if center > 0. && samples.len() >= MIN_SHIFTS && b.stable() {
                let required = confirmation(self.step);
                let minimum = center * 0.20;
                if b.run >= required {
                    let max = samples.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    upper = upper.min(max.max(center + minimum.max(0.25 * (hi - center))));
                } else if b.run <= -required {
                    let min = samples.iter().copied().fold(f64::INFINITY, f64::min);
                    lower = lower.max(min.min(center - minimum.max(0.25 * (center - lo))));
                }
            }
        }
        if self.variable {
            if let Some(limit) = self.level.stable_limit(center, self.step) {
                upper = upper.max(limit);
            }
        }
        // Never use the adjusted band as evidence for its own continuation.
        if x.is_finite() {
            self.vote(x, center, lo, hi, samples);
            if self.variable {
                self.level.add(x, self.step);
            }
        } else {
            self.reset();
        }
        (lower, upper)
    }
}

// Use the same four-hour evidence horizon, with a minimum number of
// observations on sparse series and bounded warm-up on dense series.
fn confirmation(step: i64) -> i64 {
    points(EVIDENCE, step).clamp(4, 72) as i64
}

// Consecutive extremes need at least six same-phase references each.
// A directional reversal distinguishes an abrupt change from ongoing drift.
const MIN_SHIFTS: usize = 6;

#[derive(Debug, Default)]
struct Breakout {
    previous: [f64; 4],
    sum: f64,
    squared: f64,
    filled: usize,
    run: i64,
}

impl Breakout {
    // A persistent proportional change should be large compared to its
    // within-run scatter. Test only observations preceding the scored point.
    fn stable(&self) -> bool {
        let n = self.run.unsigned_abs() as f64;
        self.sum.is_finite()
            && self.sum > 0.
            && n * self.squared <= (1. + 0.25_f64.powi(2)) * self.sum * self.sum
    }

    fn observe(&mut self, z: f64, x: f64, center: f64, samples: &[f64]) {
        let side = if z > 0. {
            1
        } else if z < 0. {
            -1
        } else {
            0
        };
        let extreme = center > 0.
            && z.abs() > 0.25
            && samples.len() >= MIN_SHIFTS
            && samples
                .iter()
                .all(|&v| if side > 0 { x > v } else { x < v });
        let reversed = self.filled == 4
            && self.previous.iter().all(|x| x.abs() <= 0.25)
            && self.previous.iter().filter(|&&s| s * z < 0.).count() >= 3;
        self.run = if !extreme {
            0
        } else if self.run.signum() == side {
            self.run + side
        } else if reversed {
            side
        } else {
            0
        };
        if self.run.abs() <= 1 {
            self.sum = 0.;
            self.squared = 0.;
        }
        if self.run != 0 {
            let change = (x - center).abs() / center;
            self.sum += change;
            self.squared += change * change;
        }
        self.previous.rotate_left(1);
        self.previous[3] = z;
        self.filled = (self.filled + 1).min(4);
    }
}

// Rolling mean and centered sum of squares, including removal of the oldest
// sample. No rescan of the full six-hour window for each output point.
#[derive(Default, Debug)]
struct Level {
    values: VecDeque<f64>,
    minima: VecDeque<f64>,
    mean: f64,
    m2: f64,
    identical: usize,
    adapted: bool,
}

impl Level {
    fn add(&mut self, x: f64, step: i64) {
        let n = points(HORIZON, step);
        if n < 12 {
            return;
        }
        self.identical = if self.values.back() == Some(&x) {
            (self.identical + 1).min(n)
        } else {
            1
        };
        if self.values.len() == n {
            let old = self.values.pop_front().unwrap();
            if self.minima.front() == Some(&old) {
                self.minima.pop_front();
            }
            let delta = old - self.mean;
            self.mean -= delta / (n - 1) as f64;
            self.m2 = (self.m2 - delta * (old - self.mean)).max(0.);
        }
        // Preserve equal minima so each observation expires independently.
        while self.minima.back().is_some_and(|&value| value > x) {
            self.minima.pop_back();
        }
        self.minima.push_back(x);
        self.values.push_back(x);
        let delta = x - self.mean;
        self.mean += delta / self.values.len() as f64;
        self.m2 += delta * (x - self.mean);
    }

    fn stable_limit(&mut self, center: f64, step: i64) -> Option<f64> {
        // Hysteresis prevents small fluctuations in the seasonal center
        // from repeatedly opening and closing the same incident.
        let threshold = if self.adapted { 4. } else { 5. };
        self.adapted = false;
        let n = self.values.len();
        if n < 12 || n != points(HORIZON, step) || self.identical == n || center < 0. {
            return None;
        }
        let sd = (self.m2 / n as f64).sqrt();
        // Constant observations could mean a sensor freeze.
        // A few pre-change points can be hidden by the mean, especially
        // at high sampling rates. Require the whole window to be elevated.
        self.adapted =
            sd > 0. && self.mean - center > threshold * sd && self.minima[0] > center + sd;
        self.adapted.then_some(self.mean + 3. * sd)
    }
}

#[derive(Default)]
pub(super) struct Roughness {
    last: Option<(i64, f64)>,
    magnitude: Vec<f64>,
    changes: Vec<f64>,
    mean: f64,
    total_ss: f64,
    error_ss: f64,
}

impl Roughness {
    pub(super) fn add(&mut self, t: i64, x: f64, err: f64, step: i64) {
        self.magnitude.push(err.abs());
        let delta = x - self.mean;
        self.mean += delta / self.magnitude.len() as f64;
        self.total_ss += delta * (x - self.mean);
        self.error_ss += err * err;
        if let Some((last, prev)) = self.last {
            if last.checked_add(step) == Some(t) {
                self.changes.push((err - prev).abs());
            }
        }
        self.last = Some((t, err));
    }

    // An extreme relative to a weak seasonal reference is poor evidence.
    // Require the previous cycle to reduce squared error by at least a third
    // compared with a constant mean over exactly the same matched points.
    fn has_seasonal_signal(&self) -> bool {
        self.total_ss.is_finite()
            && self.total_ss > 0.
            && self.error_ss <= self.total_ss * (2. / 3.)
    }

    pub(super) fn detector(mut self, step: i64, stack: &TimeStack) -> Events {
        fn median(v: &mut [f64]) -> f64 {
            let mid = v.len() / 2;
            let even = v.len() % 2 == 0;
            let (low, x, _) = v.select_nth_unstable_by(mid, f64::total_cmp);
            if even {
                x.midpoint(low.iter().copied().fold(f64::NEG_INFINITY, f64::max))
            } else {
                *x
            }
        }
        if self.changes.len() < 20 {
            return Events::new(step, false, false);
        }
        let change = median(&mut self.changes);
        let magnitude = median(&mut self.magnitude);
        // Early detection relies on evidence below the usual interval.
        // Require more variation between adjacent errors than in event mode.
        let breakout = stack.early_breakout
            && self.has_seasonal_signal()
            && change > std::f64::consts::FRAC_1_SQRT_2 * magnitude;
        let mut events = Events::new(step, change > 0.5 * magnitude, breakout);
        if stack.confirm_bias && events.variable {
            events.confirm_bias = true;
            events.window = events.window.max(BIAS_RUN);
        }
        events
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const STEP: i64 = 300_000;
    fn next(events: &mut Events, i: i64, x: f64) -> (f64, f64) {
        events.bounds(i * STEP, x, 10., 6., 14., &[])
    }

    #[test]
    fn bias_only_restores_the_pointwise_side_and_cannot_use_the_current_point() {
        for direction in [-1., 1.] {
            let mut e = Events::new(STEP, true, false);
            e.confirm_bias = true;
            for i in 0..10 {
                next(
                    &mut e,
                    i,
                    10. + direction * if (3..9).contains(&i) { 3. } else { 0.5 },
                );
            }
            let (lo, hi) = next(&mut e, 10, 10. + direction * 4.5);
            assert_eq!((lo, hi), if direction > 0. { (5., 14.) } else { (6., 15.) });
            // The previous breach prevents a second confirmation.
            assert!(!e.confirmed(direction));
        }
    }

    #[test]
    fn bias_requires_contiguous_in_band_evidence_and_a_strict_majority() {
        for (strong, skip, interruption) in [
            (5, 0, 10.5),
            (6, 1, 10.5),
            (6, 0, 10.),
            (6, 0, 9.),
            (6, 0, 14.),
            (6, 0, f64::NAN),
        ] {
            let mut e = Events::new(STEP, true, false);
            e.confirm_bias = true;
            for i in 0..10 {
                let x = if i == 6 {
                    interruption
                } else if i < strong - 2 || i == 7 || i == 8 {
                    13.
                } else {
                    10.5
                };
                next(&mut e, i, x);
            }
            assert_eq!(next(&mut e, 10 + skip, 14.5), (5., 15.));
        }
    }

    #[test]
    fn recovering_signal_cannot_reuse_stale_evidence() {
        let mut e = Events::new(STEP, true, false);
        e.confirm_bias = true;
        for i in 0..10 {
            next(&mut e, i, if i < 8 { 13. } else { 10.5 });
        }
        assert_eq!(next(&mut e, 10, 14.5), (5., 15.));
    }

    #[test]
    fn slow_samples_keep_enough_votes_and_smooth_history_disables_bias() {
        for noisy in [false, true] {
            let mut stats = Roughness::default();
            for i in 0..60 {
                stats.add(
                    i * HOUR,
                    10.,
                    if noisy { (i % 2) as f64 } else { i as f64 },
                    HOUR,
                );
            }
            let stack = TimeStack {
                residual_coverage: Some(0.98),
                adapt_high_level: true,
                reduce_only: true,
                confirm_bias: true,
                ..Default::default()
            };
            let mut e = stats.detector(HOUR, &stack);
            for i in 0..10 {
                e.bounds(
                    i * HOUR,
                    if (3..9).contains(&i) { 13. } else { 10.5 },
                    10.,
                    6.,
                    14.,
                    &[],
                );
            }
            assert_eq!(e.confirmed(1.), noisy);
        }
    }

    #[test]
    fn isolated_deviation_needs_more_evidence_and_cannot_change_its_own_band() {
        let mut events = Events::new(STEP, true, false);
        assert_eq!(next(&mut events, 0, 14.5), (5., 15.));
        assert_eq!(next(&mut events, 1, 14.5), (5., 14.));
        assert_eq!(next(&mut events, 2, -100.), (5., 14.));
        assert_eq!(next(&mut events, 3, 10.), (6., 15.));
        assert_eq!(events.bounds(4 * STEP, 11., 10., 10., 10., &[]), (10., 10.));
    }

    #[test]
    fn sensitivity_needs_real_breaches_recent_support_and_variable_history() {
        for (variable, x, upper) in [(true, 15., 11.), (true, 13., 14.), (false, 15., 14.)] {
            let mut events = Events::new(STEP, variable, false);
            for i in 0..24 {
                assert!(next(&mut events, i, x).1 >= 14.);
            }
            assert_eq!(next(&mut events, 24, 12.), (5., upper));
            for i in 25..28 {
                next(&mut events, i, 10.);
            }
            assert_eq!(next(&mut events, 28, 12.), (5., 15.));
        }
    }

    #[test]
    fn plateau_requires_six_contiguous_hours_and_keeps_spikes_and_drops_visible() {
        for x in [20., 35., 0.] {
            let mut events = Events::new(STEP, true, false);
            for i in 0..72 {
                let high = 19. + 2. * (i % 2) as f64;
                assert!(next(&mut events, i, high).1 < high);
            }
            let (lo, hi) = next(&mut events, 72, x);
            assert_eq!((lo, hi), (5., 23.));
            assert_eq!(x < lo || x > hi, x != 20.);
            next(&mut events, 73, f64::NAN);
            assert_eq!(next(&mut events, 74, 20.), (5., 15.));
            assert_eq!(next(&mut events, 76, 20.), (5., 15.));
        }
    }

    #[test]
    fn old_normal_samples_cannot_make_a_new_freeze_look_like_a_noisy_plateau() {
        let mut events = Events::new(STEP, true, false);
        for i in 0..72 {
            next(&mut events, i, 10.1);
        }
        for i in 72..220 {
            assert!(next(&mut events, i, 20.).1 < 20.);
        }
    }

    #[test]
    fn stable_level_has_hysteresis_but_never_accepts_a_freeze_or_a_drop() {
        let mut level = Level::default();
        for i in 0..72 {
            level.add(19. + 2. * (i % 2) as f64, STEP);
        }
        assert_eq!(level.stable_limit(15.5, STEP), None);
        assert_eq!(level.stable_limit(14., STEP), Some(23.));
        assert_eq!(level.stable_limit(15.5, STEP), Some(23.));
        assert_eq!(level.stable_limit(16.5, STEP), None);
        assert_eq!(level.stable_limit(32., STEP), None);
        assert_eq!(level.stable_limit(-1., STEP), None);
        for _ in 0..72 {
            level.add(20.1, STEP);
        }
        assert_eq!(level.stable_limit(10., STEP), None);
    }

    const HOUR: i64 = 3_600_000;
    const HISTORY: [f64; 6] = [9., 10., 10., 10., 10., 11.];

    fn reversal(events: &mut Events, sign: f64, count: i64) {
        for i in 0..4 + count {
            let x = if i < 4 {
                10. - sign * 0.5
            } else {
                10. + sign * 2.
            };
            let (lo, hi) = events.bounds(i * events.step, x, 10., 6., 14., &HISTORY);
            assert!(lo <= x && x <= hi);
        }
    }

    #[test]
    fn breakout_is_directional_and_needs_another_extreme_after_confirmation() {
        for sign in [-1., 1.] {
            for (step, count) in [(HOUR, 4), (HOUR / 4, 16), (STEP, 48)] {
                for x in [10., 10. + 3. * sign] {
                    let mut e = Events::new(step, true, true);
                    reversal(&mut e, sign, count);
                    let t = (4 + count) * step;
                    let bounds = e.bounds(t, x, 10., 6., 14., &HISTORY);
                    assert_eq!(bounds, if sign > 0. { (5., 12.) } else { (8., 15.) });
                    let (lo, hi) = e.bounds(t + step, 10., 10., 6., 14., &HISTORY);
                    assert_eq!(lo > 7. || hi < 13., x != 10.);
                }
            }
        }
    }

    #[test]
    fn breakout_respects_range_gaps_and_missing_history() {
        for (variable, enabled) in [(false, true), (true, false)] {
            let mut e = Events::new(HOUR, variable, enabled);
            reversal(&mut e, 1., 4);
            assert_eq!(e.bounds(8 * HOUR, 12., 10., 6., 14., &HISTORY).1, 14.);
        }
        for (t, history, expected) in [
            (9 * HOUR, &HISTORY[..], 15.),
            (8 * HOUR, &HISTORY[..5], 14.),
            (8 * HOUR, &[7., 9., 10., 10., 11., 13.][..], 13.),
        ] {
            let mut e = Events::new(HOUR, true, true);
            reversal(&mut e, 1., 4);
            assert_eq!(e.bounds(t, 12., 10., 6., 14., history).1, expected);
            assert_eq!(e.bounds(t + HOUR, 12., 10., 6., 14., &HISTORY).1, 14.);
        }
    }

    #[test]
    fn small_correlated_records_and_nonpositive_baselines_do_not_get_early_alerts() {
        for center in [100., 0., -10.] {
            let mut e = Events::new(HOUR, true, true);
            for i in 0..12 {
                let x = center + if i < 4 { -0.5 } else { 2. };
                let history = [center; 7];
                let (_, hi) = e.bounds(i * HOUR, x, center, center - 4., center + 4., &history);
                assert!(hi >= center + 4.);
            }
        }
    }

    #[test]
    fn drift_without_reversal_cannot_start_a_breakout() {
        let mut e = Events::new(HOUR, true, true);
        for i in 0..20 {
            let x = 10. + i as f64 * 0.15;
            assert!(e.bounds(i * HOUR, x, 10., 6., 14., &HISTORY).1 >= 14.);
        }
    }

    #[test]
    fn warm_start_reconstructs_a_reversal_across_midnight() {
        let mut e = Events::new(HOUR, true, true);
        let times: Vec<_> = (-168..0).map(|i| i * HOUR).collect();
        let mut values = vec![10.; 168];
        values[161..165].fill(10.5);
        values[165..].fill(8.);
        e.warm(&TimeStack::default(), &times, &values, 24 * HOUR, 2., 2.);
        assert_eq!(e.bounds(0, 8., 10., 6., 14., &HISTORY).0, 6.);
        assert_eq!(e.bounds(HOUR, 7., 10., 6., 14., &HISTORY).0, 8.);
    }

    #[test]
    fn early_signals_need_less_correlated_errors_than_event_mode() {
        let mut stats = Roughness::default();
        for i in 0..60 {
            let sign = if i % 2 == 0 { 1. } else { -1. };
            stats.add(i * STEP, 100. + sign * 10., 1. + sign * 0.3, STEP);
        }
        let events = stats.detector(
            STEP,
            &TimeStack {
                early_breakout: true,
                ..Default::default()
            },
        );
        assert!(events.variable && events.breakout.is_none());
    }

    #[test]
    fn scattered_relative_changes_never_confirm_a_stable_breakout() {
        let mut e = Events::new(HOUR, true, true);
        for (i, x) in [9.5, 9.5, 9.5, 9.5, 11.2, 13.9, 11.2, 13.9, 13.]
            .into_iter()
            .enumerate()
        {
            assert!(e.bounds(i as i64 * HOUR, x, 10., 6., 14., &HISTORY).1 >= 14.);
        }
    }

    #[test]
    fn seasonal_gate_rejects_constant_and_unpredictable_history() {
        for (amplitude, error, expected) in [(0., 0., false), (1., 1., false), (2., 1., true)] {
            let mut stats = Roughness::default();
            for i in 0..60 {
                let sign = if i % 2 == 0 { 1. } else { -1. };
                stats.add(i * STEP, 100. + sign * amplitude, sign * error, STEP);
            }
            assert_eq!(stats.has_seasonal_signal(), expected);
        }
    }

    #[test]
    fn roughness_ignores_gaps_and_rejects_smooth_errors() {
        for (stride, noisy, expected) in [(1, true, true), (2, true, false), (1, false, false)] {
            let mut r = Roughness::default();
            for i in 0..40 {
                r.add(
                    i * stride * STEP,
                    10.,
                    if noisy { (i % 2) as f64 } else { i as f64 },
                    STEP,
                );
            }
            assert_eq!(r.detector(STEP, &TimeStack::default()).variable, expected);
        }
    }
}
