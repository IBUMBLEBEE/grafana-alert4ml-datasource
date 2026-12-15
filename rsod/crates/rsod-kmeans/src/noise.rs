//! Causal corroboration for level-based profiles. The model remains immutable.
//! Compare against a full day ending six hours before the observation so a
//! fresh shift cannot immediately explain itself away.
use crate::KmeansModel;

const DAY: f64 = 86_400.;
const LAG: f64 = DAY / 4.;
pub const LOOKBACK: f64 = DAY + LAG;
// A repeated edge needs three preceding matches. A new edge protects the
// next feature window, so prime both counters for single-point queries.
pub const PRIME: usize = crate::FEATURE_CONTEXT_POINTS + 3;
const STRONG: f64 = 3.5;

#[derive(Default, Clone, Copy)]
struct Moments {
    count: usize,
    mean: f64,
    m2: f64,
}
impl Moments {
    fn update(&mut self, x: f64, add: bool) {
        if !x.is_finite() {
            return;
        }
        if !add && self.count <= 1 {
            *self = Self::default();
            return;
        }
        let d = x - self.mean;
        let sign = if add {
            self.count += 1;
            1.
        } else {
            self.count -= 1;
            -1.
        };
        self.mean += sign * d / self.count as f64;
        self.m2 = (self.m2 + sign * d * (x - self.mean)).max(0.);
    }

    fn sd(self) -> f64 {
        (self.m2 / self.count as f64).sqrt()
    }
}

/// Rolling moments use time-based cursors, not row offsets. Missing slots
/// cannot shift the reference by a sample or create a synthetic derivative.
pub struct NoiseFilter<'a> {
    times: &'a [f64],
    values: &'a [f64],
    step: f64,
    left: usize,
    right: usize,
    yesterday: usize,
    level: Moments,
    change: Moments,
    training_mean: f64,
    training_sd: f64,
    repeats: usize,
    strong_until: Option<usize>,
}

impl<'a> NoiseFilter<'a> {
    pub fn new(
        times: &'a [f64],
        values: &'a [f64],
        step_ms: i64,
        models: &[KmeansModel],
    ) -> Option<Self> {
        if models.is_empty() || !(1..=3_600_000).contains(&step_ms) {
            return None;
        }
        // Pooled variance includes the variation between staggered windows.
        let mut means = Moments::default();
        let mut within = 0.;
        for model in models {
            let (mean, scale) = model.calibration.as_ref()?.level();
            means.update(mean, true);
            within += scale * scale;
        }
        let training_mean = means.mean;
        let variance = (means.m2 + within) / models.len() as f64;
        Some(Self {
            times,
            values,
            step: step_ms as f64 / 1000.,
            left: 0,
            right: 0,
            yesterday: 0,
            level: Moments::default(),
            change: Moments::default(),
            training_mean,
            training_sd: variance.sqrt(),
            repeats: 0,
            strong_until: None,
        })
    }

    pub fn gap(&mut self) {
        self.repeats = 0;
        self.strong_until = None;
    }

    fn update(&mut self, j: usize, add: bool) {
        if !self.times[j].is_finite() {
            return;
        }
        self.level.update(self.values[j], add);
        if j > 0 && (self.times[j] - self.times[j - 1] - self.step).abs() <= self.step * 0.001 {
            self.change.update(self.values[j] - self.values[j - 1], add);
        }
    }

    pub fn prime(&mut self, end: usize) {
        for i in end.saturating_sub(PRIME).max(2)..end {
            if self.values[i - 2..=i].iter().all(|x| x.is_finite())
                && (self.times[i] - self.times[i - 1] - self.step).abs() <= self.step * 0.001
            {
                self.permits(i);
            } else {
                self.gap();
            }
        }
    }

    pub fn permits(&mut self, i: usize) -> bool {
        let now = self.times[i];
        while self.right < i
            && (!self.times[self.right].is_finite() || self.times[self.right] < now - LAG)
        {
            self.update(self.right, true);
            self.right += 1;
        }
        while self.left < self.right
            && (!self.times[self.left].is_finite() || self.times[self.left] < now - LAG - DAY)
        {
            self.update(self.left, false);
            self.left += 1;
        }
        if self.level.count.min(self.change.count) as f64 * self.step < DAY * 0.9 {
            self.gap();
            return true;
        }
        let level = self.values[i];
        let delta = level - self.values[i - 1];
        let sd = self.level.sd();
        let ds = self.change.sd();
        if !sd.is_finite() || !ds.is_finite() || sd == 0. {
            self.gap();
            return true;
        }
        let unusual = (level - self.level.mean).abs();
        let jump = (delta - self.change.mean).abs();
        while self.yesterday < i
            && (!self.times[self.yesterday].is_finite()
                || self.times[self.yesterday] < now - DAY - 0.0005)
        {
            self.yesterday += 1;
        }
        let j = self.yesterday;
        let same = j >= 2
            && (self.times[j] - (now - DAY)).abs() <= 0.0005
            && (self.times[j] - self.times[j - 1] - self.step).abs() <= self.step * 0.001
            && (level - self.values[j]).abs() < 0.25 * sd
            && (delta - (self.values[j] - self.values[j - 1])).abs() <= ds;
        self.repeats = if same { self.repeats + 1 } else { 0 };
        let familiar = self.repeats >= 4 && unusual < 2. * sd;
        if unusual >= STRONG * sd || (!familiar && jump > STRONG * ds) {
            self.strong_until = Some(i + crate::FEATURE_CONTEXT_POINTS);
        }
        if self.strong_until.is_some_and(|end| i <= end)
            || (self.values[i - 2..=i].iter().all(|v| *v == level)
                && !(familiar && self.values[j - 2..=j].iter().all(|v| *v == level)))
        {
            return true;
        }
        let shift = (self.level.mean - self.training_mean).abs();
        let shifted = shift > 4. * self.training_sd && shift > 2. * sd;
        !familiar && !shifted
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Calibration, Profile, V2Options};

    fn permits(values: &[f64], end: usize, offset: f64) -> bool {
        let times: Vec<_> = (0..values.len()).map(|i| i as f64 * 3600.).collect();
        let mut vectors = [[offset - 1.; 6], [offset + 1.; 6]];
        let calibration = Calibration::normalize(&mut vectors, 1., Profile::Balanced);
        let mut model = KmeansModel::train(&vectors, 0, 1, 42, 10).unwrap();
        model.calibration = Some(Box::new(calibration));
        let mut filter = NoiseFilter::new(&times, values, 3600000, &[model]).unwrap();
        filter.prime(end);
        filter.permits(end)
    }

    #[test]
    fn daily_pattern_is_suppressed_but_not_novel_spikes_or_gaps() {
        let mut values: Vec<_> = (0..64).map(|i| (i % 24) as f64).collect();
        assert!(
            !serde_json::from_str::<V2Options>("{}")
                .unwrap()
                .noise_filter
        );
        assert!(permits(&values, 12, 12.));
        assert!(!permits(&values, 48, 12.));
        values[49] = 100.;
        assert!(!permits(&values, 48, 12.));
        assert!(permits(&values, 49, 12.));
        assert!(permits(&values, 55, 12.));
        values[20..26].fill(f64::NAN);
        assert!(permits(&values, 48, 12.));
    }

    #[test]
    fn shifted_reference_preserves_flatlines_and_new_extremes() {
        let mut values: Vec<_> = (0..64).map(|i| 100. + (i % 5) as f64).collect();
        assert!(permits(&values, 50, 102.));
        assert!(!permits(&values, 50, 0.));
        values[48..=50].fill(102.);
        assert!(permits(&values, 50, 0.));
        values[50] = 0.;
        assert!(permits(&values, 50, 0.));
    }
}
