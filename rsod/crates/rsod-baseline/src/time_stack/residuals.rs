//! Signed, out-of-sample errors. Fit once per UTC anchor and only update
//! coverage feedback after the current observation has been scored.
use super::TimeStack;
use rsod_core::{DetectRequest, Result, RsodError};
use std::{collections::HashMap, ops::Range};

const HOUR: i64 = 3_600_000;
const PRIOR: f64 = 60.;
const LIMIT: f64 = 0.25;
const GAIN: f64 = 0.05;

#[derive(Debug)]
pub(super) struct Calibration {
    unit: i64,
    tail: f64,
    global: [f64; 2],
    phases: HashMap<i64, [f64; 2]>,
    adjustment: [f64; 2],
}

fn phase(t: i64, unit: i64) -> i64 {
    t.rem_euclid(unit) / HOUR
}

// Invert the mixture CDF, not a weighted average of independently estimated
// quantiles. The global sorted array contains every possible local value.
fn quantile(global: &[f64], local: &[f64], p: f64) -> f64 {
    let target = (local.len() as f64 + PRIOR) * p;
    let index = global.partition_point(|&x| {
        let nearby = local.partition_point(|&y| y <= x);
        let total = global.partition_point(|&y| y <= x);
        nearby as f64 + PRIOR * total as f64 / (global.len() as f64) < target
    });
    global[index.min(global.len() - 1)]
}

impl Calibration {
    pub(super) fn fit(
        stack: &TimeStack,
        req: &DetectRequest<'_>,
        history: &[i64],
        values: &[f64],
        range: Range<usize>,
        unit: i64,
        coverage: f64,
    ) -> Result<Option<Self>> {
        let tail = (1. - coverage) / 2.;
        // Require at least one empirical observation per requested tail.
        let minimum = (1. / tail - 1e-9).ceil() as usize;
        if range.len() < minimum || stack.time_shift_end - stack.time_shift_start < 2 {
            return Ok(None);
        }
        let mut global = Vec::with_capacity(range.len());
        let mut groups: HashMap<i64, Vec<f64>> = HashMap::new();
        let mut samples =
            Vec::with_capacity((stack.time_shift_end - stack.time_shift_start) as usize);
        for i in range {
            if i % 256 == 0 && req.is_cancelled() {
                return Err(RsodError::Cancelled);
            }
            if !stack.trusted(values[i]) {
                continue;
            }
            let t = history[i];
            stack.collect(&mut samples, |k| {
                let lag = i64::from(k) * unit;
                let target = t.checked_sub(lag)?;
                if target < history[0] {
                    return None;
                }
                // Fast path on a dense grid. Always verify the timestamp so
                // missing rows cannot silently turn into a different lag.
                let step = (lag / req.interval_ms) as usize;
                let index = i
                    .checked_sub(step)
                    .filter(|&j| history[j] == target)
                    .or_else(|| history[..i].binary_search(&target).ok());
                index.map(|j| values[j])
            });
            if let Some(center) = stack.center(&mut samples) {
                let error = values[i] - center;
                if error.is_finite() {
                    global.push(error);
                    groups.entry(phase(t, unit)).or_default().push(error);
                }
            }
        }
        if global.len() < minimum {
            return Ok(None);
        }
        global.sort_unstable_by(f64::total_cmp);
        let offsets = |local: &[f64]| {
            [
                -quantile(&global, local, tail),
                quantile(&global, local, 1. - tail),
            ]
        };
        let mut phases = HashMap::with_capacity(groups.len());
        for (key, mut local) in groups {
            if req.is_cancelled() {
                return Err(RsodError::Cancelled);
            }
            local.sort_unstable_by(f64::total_cmp);
            phases.insert(key, offsets(&local));
        }
        Ok(Some(Self {
            unit,
            tail,
            global: offsets(&[]),
            phases,
            adjustment: [0.; 2],
        }))
    }

    pub(super) fn bounds(&mut self, t: i64, center: f64, width: f64, x: f64) -> (f64, f64) {
        if !width.is_finite() || !center.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        let raw = self
            .phases
            .get(&phase(t, self.unit))
            .unwrap_or(&self.global);
        // Do not create new alarms inside the original band. Bound expansion
        // so an incident in the training window cannot mask every new spike.
        let side = |i: usize| {
            let extra = (raw[i] - width).clamp(0., LIMIT * width);
            width + (extra + self.adjustment[i] * width).clamp(0., LIMIT * width)
        };
        let (lo, hi) = (center - side(0), center + side(1));
        if x.is_finite() && lo.is_finite() && hi.is_finite() {
            for (delta, outside) in self.adjustment.iter_mut().zip([x < lo, x > hi]) {
                *delta = (*delta + GAIN * (f64::from(outside) - self.tail)).clamp(-LIMIT, LIMIT);
            }
        }
        (lo, hi)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rsod_core::TimeSeriesInput;

    #[test]
    fn mixture_inverts_empirical_cdf_including_ties_and_unseen_phases() {
        let mut global = vec![-2.; 90];
        global.extend([8.; 10]);
        assert_eq!(quantile(&global, &[], 0.80), -2.);
        assert_eq!(quantile(&global, &[8.; 10], 0.80), 8.);
        assert_eq!(quantile(&global, &[8.; 10], 0.1), -2.);
        assert_eq!(phase(-1, 24 * HOUR), 23);
    }

    #[test]
    fn feedback_is_one_sided_causal_and_bounded() {
        let mut model = Calibration {
            unit: HOUR,
            tail: 0.01,
            global: [2., 100.],
            phases: HashMap::new(),
            adjustment: [0.; 2],
        };
        assert_eq!(model.bounds(0, 10., 2., 0.), (8., 12.5));
        let next = model.bounds(1, 10., 2., f64::NAN);
        assert!(next.0 < 8. && next.1 < 12.5);
        assert_eq!(model.bounds(2, 10., 2., 0.), next);
        for t in 3..100 {
            let (lo, hi) = model.bounds(t, 10., 2., 0.);
            assert!((7.5..=8.).contains(&lo));
            assert!((12.0..=12.5).contains(&hi));
        }
        assert_eq!(model.bounds(101, 10., 2., 10.).0, 7.5);
    }

    #[test]
    fn historical_predictions_use_only_earlier_exact_shifts() {
        let times: Vec<_> = (0..=100).map(|i| i * HOUR).collect();
        let seconds: Vec<_> = times.iter().map(|t| *t as f64 / 1000.).collect();
        let values: Vec<_> = (0..=100).map(|i| i as f64).collect();
        let req = DetectRequest {
            history: TimeSeriesInput::new(&seconds, &values),
            current: TimeSeriesInput::new(&[], &[]),
            interval_ms: HOUR,
            storage: None,
            cancelled: None,
            uuid: String::new(),
            hyper_params: serde_json::Value::Null,
        };
        let mut stack = TimeStack {
            time_shift_end: 4,
            ..Default::default()
        };
        let fit = |s: &TimeStack, ts: &[i64]| {
            Calibration::fit(s, &req, ts, &values, 0..ts.len(), HOUR, 0.98).unwrap()
        };
        // The last residual is relative to the median of three previous
        // values. The first one has a single usable lag.
        assert_eq!(fit(&stack, &times).unwrap().global[1], 2.);
        assert!(fit(&stack, &times[..100]).is_none());
        stack.x_files_factor = 1.;
        assert!(fit(&stack, &times).is_none());
        stack.x_files_factor = 0.;
        let mut gap = times;
        gap[1] += 1;
        assert!(fit(&stack, &gap).is_none());
    }
}
