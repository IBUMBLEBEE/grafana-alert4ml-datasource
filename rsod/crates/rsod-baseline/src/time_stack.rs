//! Causal subset of Graphite aggregate(timeStack(...)): exact timestamps or
//! sparse UTC intervals. Holes never change the phase of later samples.
mod events;
mod level;
mod residuals;

use rsod_core::{
    parse_duration_ms, types::epoch_millis, DetectRequest, DetectionResult, Result, RsodError,
    TimeSeriesInput,
};
use serde::Deserialize;
use std::borrow::Cow;

#[derive(Clone, Copy, Debug, Default, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Aggregate {
    #[default]
    Median,
    #[serde(alias = "avg")]
    Average,
}

/// Direction of the sustained change the operator considers a fault.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LevelShift {
    High,
    Low,
}

/// Inclusive operating range for training and detection. Requires a fitted band.
#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct HistoryGuard {
    pub min: Option<f64>,
    pub max: Option<f64>,
    #[serde(default)]
    pub reserve_shifts: u32,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default, rename_all = "camelCase", deny_unknown_fields)]
pub struct TimeStack {
    pub time_shift_unit: String,
    pub time_shift_start: u32,
    pub time_shift_end: u32,
    pub aggregate: Aggregate,
    pub x_files_factor: f64,
    /// Match by UTC interval and use one training observation per interval.
    pub align_to_interval: bool,
    /// Limit the influence of consecutive same-phase extremes on one tail.
    pub limit_repeated_spikes: bool,
    /// Retain a pre-change daily reference after a verified level shift.
    pub protect_level_shift: Option<LevelShift>,
    /// None uses the sample spread without residual calibration.
    pub residual_coverage: Option<f64>,
    pub adapt_high_level: bool,
    pub reduce_only: bool,
    /// Retain pointwise sensitivity after a sustained, one-sided run.
    pub confirm_bias: bool,
    /// Confirm a change of direction with repeated same-phase extremes.
    pub early_breakout: bool,
    pub history_guard: Option<HistoryGuard>,
}

impl Default for TimeStack {
    fn default() -> Self {
        Self {
            time_shift_unit: "1d".into(),
            time_shift_start: 1,
            time_shift_end: 8,
            aggregate: Aggregate::Median,
            x_files_factor: 0.,
            align_to_interval: false,
            limit_repeated_spikes: false,
            protect_level_shift: None,
            residual_coverage: None,
            adapt_high_level: false,
            reduce_only: false,
            confirm_bias: false,
            early_breakout: false,
            history_guard: None,
        }
    }
}

impl TimeStack {
    fn durations_ms(&self) -> Result<(i64, i64)> {
        // Limit per-point work independently of Grafana's upstream point budget.
        if self.time_shift_start == 0
            || self.time_shift_end <= self.time_shift_start
            || self.time_shift_end - self.time_shift_start > 366
        {
            return Err(RsodError::Validation(
                "timeStack needs 1 to 366 shifts with 1 <= timeShiftStart < timeShiftEnd",
            ));
        }
        if !(0.0..=1.0).contains(&self.x_files_factor) {
            return Err(RsodError::Validation(
                "xFilesFactor must be between 0 and 1",
            ));
        }
        if self
            .residual_coverage
            .is_some_and(|q| !(0.90..=0.99).contains(&q))
        {
            return Err(RsodError::Validation(
                "residualCoverage must be between 0.90 and 0.99",
            ));
        }
        if self.adapt_high_level && self.residual_coverage.is_none() {
            return Err(RsodError::Validation(
                "adaptHighLevel requires residualCoverage",
            ));
        }
        if self.reduce_only && (!self.adapt_high_level || self.early_breakout) {
            return Err(RsodError::Validation(
                "reduceOnly requires adaptHighLevel without earlyBreakout",
            ));
        }
        if self.confirm_bias && !self.reduce_only {
            return Err(RsodError::Validation("confirmBias requires reduceOnly"));
        }
        if self.early_breakout && !self.adapt_high_level {
            return Err(RsodError::Validation(
                "earlyBreakout requires adaptHighLevel",
            ));
        }
        if let Some(g) = &self.history_guard {
            if (g.min.is_none() && g.max.is_none())
                || g.min.is_some_and(|x| !x.is_finite())
                || g.max.is_some_and(|x| !x.is_finite())
                || matches!((g.min,g.max), (Some(lo),Some(hi)) if lo > hi)
            {
                return Err(RsodError::Validation(
                    "historyGuard needs finite ordered training limits",
                ));
            }
            if g.reserve_shifts > 366 - (self.time_shift_end - self.time_shift_start)
                || self.time_shift_end.checked_add(g.reserve_shifts).is_none()
            {
                return Err(RsodError::Validation(
                    "timeStack including reserveShifts must fit within 366 shifts",
                ));
            }
        }
        // Graphite interprets a leading '+' as a future shift.
        if self.time_shift_unit.len() > 64
            || !self
                .time_shift_unit
                .starts_with(|c: char| c.is_ascii_digit())
        {
            return Err(RsodError::Validation(
                "timeShiftUnit must be an unsigned duration of at most 64 characters",
            ));
        }
        let unit = parse_duration_ms(&self.time_shift_unit)?;
        let lookback = unit
            .checked_mul(i64::from(self.time_shift_end - 1))
            .filter(|&ms| ms > 0)
            .ok_or(RsodError::Validation(
                "timeStack needs a positive, representable lookback",
            ))?;
        if unit
            .checked_mul(i64::from(self.time_shift_end - 1 + self.reserve()))
            .is_none()
        {
            return Err(RsodError::Validation(
                "timeStack reserve lookback is too large",
            ));
        }
        Ok((unit, lookback))
    }

    pub(crate) fn lookback_ms(&self) -> Result<i64> {
        let (unit, lookback) = self.durations_ms()?;
        if self.level_direction(unit).is_some() {
            return Ok(level::HISTORY);
        }
        Ok(lookback + unit * i64::from(self.reserve()))
    }

    fn reserve(&self) -> u32 {
        self.history_guard.as_ref().map_or(0, |g| g.reserve_shifts)
    }

    fn trusted(&self, x: f64) -> bool {
        x.is_finite()
            && self
                .history_guard
                .as_ref()
                .is_none_or(|g| g.min.is_none_or(|lo| x >= lo) && g.max.is_none_or(|hi| x <= hi))
    }

    // Replace only explicit exclusions, never ordinary gaps. A replacement
    // must be on exactly the same phase, and only the newest matches count.
    fn collect(&self, samples: &mut Vec<f64>, mut lookup: impl FnMut(u32) -> Option<f64>) {
        samples.clear();
        let mut rejected = 0;
        for k in self.time_shift_start..self.time_shift_end + self.reserve() {
            let spare = k >= self.time_shift_end;
            if spare && rejected == 0 {
                break;
            }
            if let Some(x) = lookup(k).filter(|v| v.is_finite()) {
                if self.trusted(x) {
                    samples.push(x);
                    if spare {
                        rejected -= 1;
                    }
                } else if !spare {
                    rejected += 1;
                }
            }
        }
    }

    fn center(&self, samples: &mut [f64]) -> Option<f64> {
        let count = self.time_shift_end - self.time_shift_start;
        if samples.is_empty() || samples.len() as f64 / f64::from(count) < self.x_files_factor {
            return None;
        }
        Some(match self.aggregate {
            Aggregate::Average => samples.iter().sum::<f64>() / samples.len() as f64,
            Aggregate::Median => {
                samples.sort_unstable_by(f64::total_cmp);
                let mid = samples.len() / 2;
                samples[(samples.len() - 1) / 2].midpoint(samples[mid])
            }
        })
    }

    fn width(&self, samples: &[f64], center: f64, noise: f64, multiplier: f64) -> f64 {
        let n = samples.len() as f64;
        let ss = samples.iter().map(|x| (x - center).powi(2)).sum::<f64>();
        let local = (ss / (n - 1.) * (1. + 1. / n)).sqrt();
        multiplier * local.max(noise)
    }

    // A repeated extreme can dominate the squared deviations while the median
    // still represents the ordinary level. Bound its contribution on that side
    // by one occurrence, without treating a return towards normal as another peak.
    fn repeat_limit(
        samples: &[f64],
        recent: [f64; 2],
        center: f64,
        noise: f64,
        multiplier: f64,
    ) -> Option<f64> {
        let [a, b] = recent.map(|x| x - center);
        let small = a.abs().min(b.abs());
        let large = a.abs().max(b.abs());
        if a.is_sign_positive() != b.is_sign_positive()
            || !large.is_finite()
            || small <= 8. * noise
            || large > 1.25 * small
        {
            return None;
        }
        // Median aggregation already sorted the sample. Discard the most
        // distant ends until the largest remaining distance is the upper MAD.
        let (mut left, mut right) = (0, samples.len() - 1);
        for _ in 0..right / 2 {
            if center - samples[left] > samples[right] - center {
                left += 1;
            } else {
                right -= 1;
            }
        }
        let mad = (center - samples[left]).max(samples[right] - center);
        let scale = noise.max(1.4826 * mad);
        if small <= 8. * scale {
            return None;
        }
        let n = samples.len() as f64;
        let one = large * ((1. + 1. / n) / (n - 1.)).sqrt();
        let radius = (multiplier * one.max(4. * scale)).max(large - scale);
        Some(center + radius.copysign(a))
    }

    pub(crate) fn detect(
        &self,
        req: &DetectRequest<'_>,
        multiplier: f64,
    ) -> Result<DetectionResult> {
        let (unit, lookback) = self.durations_ms()?;
        if req.interval_ms <= 0 || unit % req.interval_ms != 0 {
            return Err(RsodError::Validation(
                "timeShiftUnit must be a multiple of Detect Interval",
            ));
        }
        if !multiplier.is_finite() || multiplier <= 0. {
            return Err(RsodError::Validation("stdDevMultiplier must be positive"));
        }

        if req.is_cancelled() {
            return Err(RsodError::Cancelled);
        }
        let step = self.align_to_interval.then_some(req.interval_ms);
        if self.align_to_interval && 86_400_000 % req.interval_ms != 0 {
            return Err(RsodError::Validation(
                "alignToInterval requires Detect Interval to divide one UTC day",
            ));
        }
        let mut history = timestamps(req.history)?;
        let mut times = timestamps(req.current)?;
        let raw_times = self.align_to_interval.then(|| times.clone());
        let history_values = align(&mut history, req.history.values, step)?;
        let current_values = align(&mut times, req.current.values, step)?;
        if self.align_to_interval && history.last().is_some_and(|&t| t >= times[0]) {
            return Err(RsodError::Validation(
                "timeStack history overlaps a current interval",
            ));
        }
        // windows::evaluate supplies the hidden prefix of the same UTC day.
        // Keep the error scale frozen for that entire day, including sub-day shifts.
        let anchor = times[0].saturating_sub(times[0].rem_euclid(86_400_000));
        let start = anchor.saturating_sub(lookback);
        let (mut snapshot, pending, skip) = if let Some(direction) = self.level_direction(unit) {
            let model = level::fit(
                self,
                multiplier,
                req,
                anchor,
                &history,
                &history_values,
                direction,
            )?;
            // Extra days are evidence for the step only. Keep the ordinary
            // seven-day residual calibration identical on unshifted data.
            let skip = history.partition_point(|&t| t < start);
            let pending = if model.is_none() {
                level::Pending::new(
                    anchor,
                    &history,
                    &history_values,
                    req.interval_ms,
                    direction,
                )
            } else {
                None
            };
            (model, pending, skip)
        } else {
            (None, None, 0)
        };
        let history = &history[skip..];
        let history_values = &history_values[skip..];
        let stop = anchor.saturating_sub(i64::from(self.time_shift_start - 1) * unit);
        let oldest = start.saturating_sub(unit * i64::from(self.reserve()));
        let limit = history.partition_point(|&t| t < oldest);
        let mut range =
            history.partition_point(|&t| t < start)..history.partition_point(|&t| t < stop);
        // Preserve the error sample size where possible without extending
        // the calibration window on clean data or filling unrelated holes.
        if self.reserve() > 0 {
            let rejected = |x: f64| x.is_finite() && !self.trusted(x);
            let mut missing = history_values[range.clone()]
                .iter()
                .filter(|&&x| rejected(x))
                .count();
            while missing > 0 && range.start > limit {
                range.start -= 1;
                if self.trusted(history_values[range.start]) {
                    missing -= 1;
                }
            }
        }
        let mut calibration = match self.residual_coverage {
            Some(coverage) => residuals::Calibration::fit(
                self,
                req,
                history,
                history_values,
                range.clone(),
                unit,
                coverage,
            )?,
            None => None,
        };
        let mut roughness =
            (self.adapt_high_level && calibration.is_some()).then(events::Roughness::default);
        let noise = seasonal_error_scale(
            self,
            &history[range.clone()],
            &history_values[range.clone()],
            unit,
            req.interval_ms,
            roughness.as_mut(),
        );
        let mut events = roughness.map(|stats| {
            let mut detector = stats.detector(req.interval_ms, self);
            let end = history.partition_point(|&t| t < times[0]);
            detector.warm(
                self,
                &history[limit..end],
                &history_values[limit..end],
                unit,
                noise,
                multiplier,
            );
            detector
        });
        let mut used_snapshot = false;
        let n = times.len();
        let mut centers = vec![f64::NAN; n];
        let mut lower = vec![f64::NAN; n];
        let mut upper = vec![f64::NAN; n];
        let count = (self.time_shift_end - self.time_shift_start) as usize;
        let mut samples = Vec::with_capacity(count);
        let limit_repeats = self.limit_repeated_spikes
            && matches!(self.aggregate, Aggregate::Median)
            && self.time_shift_start == 1
            && self.reserve() == 0
            && count >= 7;
        for (i, &t) in times.iter().enumerate() {
            if i % 256 == 0 && req.is_cancelled() {
                return Err(RsodError::Cancelled);
            }
            let lookup = |target: i64| {
                let (index, values) = if target < times[0] {
                    (history, history_values)
                } else {
                    (&times[..i], &current_values[..])
                };
                index.binary_search(&target).ok().map(|j| values[j])
            };
            self.collect(&mut samples, |k| {
                lookup(t.checked_sub(i64::from(k) * unit)?)
            });
            // Rejected values are scored below against the same bounds,
            // but cannot adjust the tails or establish a new stable level.
            let x = current_values[i];
            let training = if self.trusted(x) { x } else { f64::NAN };
            // center() sorts the median samples in place. Save chronological
            // evidence first. A sparse or substituted history cannot qualify.
            let recent =
                (limit_repeats && samples.len() == count).then(|| [samples[0], samples[1]]);
            if let Some(center) = self.center(&mut samples) {
                centers[i] = center;
                // A single shift supplies a reference but no evidence of spread.
                if samples.len() >= 2 {
                    // Measure spread around the actual baseline. Account for estimating
                    // the center from a finite sample, then apply the historical floor.
                    let width = self.width(&samples, center, noise, multiplier);
                    (lower[i], upper[i]) = match &mut calibration {
                        Some(model) => model.bounds(t, center, width, training),
                        None => (center - width, center + width),
                    };
                }
            }
            if let Some(events) = &mut events {
                let (lo, hi) = events.bounds(t, training, centers[i], lower[i], upper[i], &samples);
                // Compare with the actual reference bounds, including rounding.
                if self.reduce_only && lower[i].is_finite() && upper[i].is_finite() {
                    lower[i] = lower[i].min(lo);
                    upper[i] = upper[i].max(hi);
                } else {
                    lower[i] = lo;
                    upper[i] = hi;
                }
            }
            // Apply after calibration so a changed tail cannot feed back into
            // unrelated timestamps, event state, or the opposite tail.
            if let Some(limit) = recent.and_then(|pair| {
                let center = centers[i];
                let limit = Self::repeat_limit(&samples, pair, center, noise, multiplier)?;
                // After the median shifts, a flat recovery can look like a
                // repeated spike in reverse. Both historical peaks must have
                // jumped from a trusted adjacent slot near the old center.
                for (k, peak) in [1, 2].into_iter().zip(pair) {
                    let prev = t.checked_sub(k * unit)?.checked_sub(req.interval_ms)?;
                    let x = lookup(prev)?;
                    if !self.trusted(x) || (x - center).abs() > 0.5 * (peak - center).abs() {
                        return None;
                    }
                }
                Some(limit)
            }) {
                if lower[i].is_finite() && upper[i].is_finite() {
                    if limit > centers[i] {
                        upper[i] = upper[i].min(limit);
                    } else if limit < centers[i] {
                        lower[i] = lower[i].max(limit);
                    }
                }
            }
            if let Some(check) = pending.as_ref().filter(|check| check.at == t) {
                snapshot =
                    check.confirm(self, multiplier, req, &times[..i], &current_values[..i])?;
            }
            if let Some(model) = &mut snapshot {
                if let Some((center, lo, hi)) = model.bounds(self, t, multiplier) {
                    if lower[i].is_finite() && upper[i].is_finite() {
                        if let Some(bounds) =
                            model.select(t, (centers[i], lower[i], upper[i]), (center, lo, hi))
                        {
                            (centers[i], lower[i], upper[i]) = bounds;
                            used_snapshot = true;
                        }
                    }
                    model.observe(t, x, center);
                }
            }
            // Intersect both modes with the same operating range. Never turn
            // a missing model into an available decision via f64::min/max.
            if let Some(g) = &self.history_guard {
                if lower[i].is_finite() && upper[i].is_finite() {
                    if let Some(min) = g.min {
                        lower[i] = lower[i].max(min);
                    }
                    if let Some(max) = g.max {
                        upper[i] = upper[i].min(max);
                    }
                }
            }
        }
        // A slot's forecast is fixed before its last observation updates the
        // model. Score every raw observation, even an earlier spike in that slot.
        if let Some(raw) = raw_times {
            if raw.len() != times.len() {
                let expand = |column: &[f64]| {
                    let mut slot = 0;
                    raw.iter()
                        .map(|&t| {
                            if slot + 1 < times.len() && t >= times[slot + 1] {
                                slot += 1;
                            }
                            column[slot]
                        })
                        .collect()
                };
                centers = expand(&centers);
                lower = expand(&lower);
                upper = expand(&upper);
            }
            times = raw;
        }
        let mut result = DetectionResult::from_bounds(
            times,
            req.current.values.to_vec(),
            centers,
            lower,
            upper,
            "Check timeStack coverage and xFilesFactor. Bounds require at least two matching shifts.",
        )?;
        if used_snapshot {
            if let Some(status) = &mut result.diagnostics {
                status.reason.get_or_insert_with(|| {
                    "Sustained shift · pre-change median used in the latest UTC window".into()
                });
            }
        } else if self.residual_coverage.is_some() && calibration.is_none() {
            if let Some(status) = &mut result.diagnostics {
                status.reason.get_or_insert_with(|| {
                    "Symmetric interval · insufficient historical errors for residual calibration".into()
                });
            }
        }
        Ok(result)
    }
}

/// Average absolute error of predicting each historical observation with
/// the preceding period. Convert MAE to a normal-equivalent error scale.
/// Merge the two sorted timelines in linear time without imputing holes.
fn seasonal_error_scale(
    stack: &TimeStack,
    times: &[i64],
    values: &[f64],
    unit: i64,
    step: i64,
    mut roughness: Option<&mut events::Roughness>,
) -> f64 {
    let mut earlier = 0;
    let mut count = 0usize;
    let mut sum = 0.;
    for (i, &t) in times.iter().enumerate() {
        let Some(target) = t.checked_sub(unit) else {
            continue;
        };
        while earlier < i && times[earlier] < target {
            earlier += 1;
        }
        if times[earlier] == target && stack.trusted(values[i]) && stack.trusted(values[earlier]) {
            let error = values[i] - values[earlier];
            if let Some(r) = roughness.as_mut() {
                r.add(t, values[i], error, step);
            }
            sum += error.abs();
            count += 1;
        }
    }
    if count == 0 {
        return 0.;
    }
    sum / count as f64 * std::f64::consts::FRAC_PI_2.sqrt()
}

// Collapse only occupied slots, retaining the last row (including a null or
// rejected value). Never borrow across a gap or count a slot twice.
fn align<'a>(times: &mut Vec<i64>, values: &'a [f64], step: Option<i64>) -> Result<Cow<'a, [f64]>> {
    let Some(step) = step else {
        return Ok(Cow::Borrowed(values));
    };
    let mut count = 0;
    let mut compact = Cow::Borrowed(values);
    for i in 0..times.len() {
        let t = times[i]
            .checked_sub(times[i].rem_euclid(step))
            .ok_or(RsodError::Validation(
                "timeStack interval outside time range",
            ))?;
        if count == 0 || times[count - 1] != t {
            times[count] = t;
            count += 1;
        }
        if count <= i {
            compact.to_mut()[count - 1] = values[i];
        }
    }
    times.truncate(count);
    if let Cow::Owned(v) = &mut compact {
        v.truncate(count);
    }
    Ok(compact)
}

fn timestamps(input: TimeSeriesInput<'_>) -> Result<Vec<i64>> {
    if input.timestamps.len() != input.values.len()
        || input.timestamps.iter().any(|t| !t.is_finite())
    {
        return Err(RsodError::Validation(
            "timeStack needs aligned values and finite timestamps",
        ));
    }
    let times: Vec<_> = input.timestamps.iter().copied().map(epoch_millis).collect();
    if times.windows(2).any(|p| p[0] >= p[1]) {
        return Err(RsodError::Validation(
            "timeStack timestamps must increase strictly in milliseconds",
        ));
    }
    Ok(times)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DynamicsEngine;
    use rsod_core::Detector;
    use serde_json::{json, Value};
    use std::sync::{atomic::AtomicBool, Arc};

    const DAY: f64 = 86400.;

    fn request<'a>(
        history: (&'a [f64], &'a [f64]),
        current: (&'a [f64], &'a [f64]),
        stack: Value,
    ) -> DetectRequest<'a> {
        DetectRequest {
            history: TimeSeriesInput::new(history.0, history.1),
            current: TimeSeriesInput::new(current.0, current.1),
            hyper_params: json!({"timeStack":stack}),
            interval_ms: 300_000,
            uuid: String::new(),
            storage: None,
            cancelled: None,
        }
    }

    #[test]
    fn level_protection_only_extends_compatible_daily_queries() {
        let history = |stack| {
            DynamicsEngine
                .minimum_history_ms(&json!({"timeStack":stack}))
                .unwrap()
        };
        for direction in ["high", "low"] {
            assert_eq!(
                history(json!({"protectLevelShift":direction})),
                49 * level::DAY
            );
        }
        for mut stack in [
            json!({"aggregate":"average"}),
            json!({"timeShiftStart":2}),
            json!({"timeShiftEnd":5}),
            json!({"timeShiftUnit":"1w"}),
            json!({"historyGuard":{"min":0,"reserveShifts":2}}),
        ] {
            let standard = history(stack.clone());
            stack["protectLevelShift"] = json!("high");
            assert_eq!(history(stack), standard);
        }
        assert!(DynamicsEngine
            .minimum_history_ms(&json!({"timeStack":{"protectLevelShift":"both"}}))
            .is_err());
    }

    #[test]
    fn level_protection_preserves_phase_and_checks_daily_pair_coverage() {
        let times: Vec<_> = (-23 * 24..0).map(|h| h as f64 * 3600.).collect();
        let phase = |i: usize| (i % 24) as f64;
        for (direction, sign) in [("high", 1.), ("low", -1.)] {
            let values: Vec<_> = (0..times.len())
                .map(|i| phase(i) + if i >= 14 * 24 + 11 { sign * 20. } else { 0. })
                .collect();
            let run = |ts: &[f64], xs: &[f64], stack: Value| {
                let current = [20. * sign, 1.];
                let mut r = request((ts, xs), (&[0., 3600.], &current), stack);
                r.interval_ms = 3_600_000;
                DynamicsEngine.detect(&r).unwrap().result
            };
            let config = json!({"protectLevelShift":direction});
            let original = run(&times, &values, json!({}));
            assert_eq!(original.values, [20. * sign, 1. + 20. * sign]);
            let result = run(&times, &values, config.clone());
            assert_eq!(result.values, [0., 1.]);
            assert_eq!(result.anomalies, [1., 0.]);
            assert_eq!(result.lower_bound.unwrap(), [-10., -9.]);
            assert_eq!(result.upper_bound.unwrap(), [10., 11.]);
            assert!(result
                .diagnostics
                .unwrap()
                .reason
                .unwrap()
                .contains("pre-change"));
            let mut missing = values.clone();
            missing[2 * 24] = f64::NAN;
            assert_eq!(run(&times, &missing, config.clone()).values, result.values);
            let mut sparse = times.clone();
            sparse.remove(2 * 24);
            missing.remove(2 * 24);
            assert_eq!(run(&sparse, &missing, config.clone()).values, result.values);
            sparse.remove(2 * 24);
            missing.remove(2 * 24);
            assert_eq!(
                run(&sparse, &missing, config.clone()).values,
                original.values
            );
            let jitter: Vec<_> = times
                .iter()
                .enumerate()
                .map(|(i, t)| t + (i % 5) as f64)
                .collect();
            let aligned = run(
                &jitter,
                &values,
                json!({"protectLevelShift":direction,"alignToInterval":true}),
            );
            assert_eq!(aligned.values, result.values);
            assert_eq!(aligned.anomalies, result.anomalies);
        }
    }

    #[test]
    fn level_protection_does_not_lock_normal_returns_or_short_peaks() {
        let times: Vec<_> = (-28 * 24..0).map(|h| h as f64 * 3600.).collect();
        for (start, end, direction) in [
            (14, 23, "low"),
            (0, 16, "high"),
            (15, 16, "high"),
            (20, 20, "high"),
        ] {
            let mut values = vec![10.; times.len()];
            values[start * 24..end * 24 + 6].fill(22.);
            let mut r = request(
                (&times, &values),
                (&[0.], &[10.]),
                json!({"protectLevelShift":direction}),
            );
            r.interval_ms = 3_600_000;
            let fixed = DynamicsEngine.detect(&r).unwrap().result;
            r.hyper_params = json!({"timeStack":{}});
            let raw = DynamicsEngine.detect(&r).unwrap().result;
            assert_eq!(fixed.values, raw.values);
            assert_eq!(fixed.upper_bound, raw.upper_bound);
            assert_eq!(fixed.lower_bound, raw.lower_bound);
        }
    }

    #[test]
    fn repeated_spikes_use_complete_chronological_evidence_and_score_every_row() {
        let times: Vec<_> = (-7..0)
            .flat_map(|d| (0..288).map(move |j| d as f64 * DAY + j as f64 * 300. + (d + 7) as f64))
            .collect();
        for sign in [-1., 1.] {
            let peak = 10. + sign * 12.;
            let mut values = vec![10.; times.len()];
            for d in [5, 6] {
                values[d * 288] = peak;
            }
            let current = [1., 120., 300.];
            let observed = [peak, 10., 10.];
            for mut stack in [
                json!({"alignToInterval":true}),
                json!({"alignToInterval":true,"residualCoverage":0.98,
                       "adaptHighLevel":true,"reduceOnly":true}),
            ] {
                let run = |params| {
                    DynamicsEngine
                        .detect(&request((&times, &values), (&current, &observed), params))
                        .unwrap()
                        .result
                };
                let original = run(stack.clone());
                stack["limitRepeatedSpikes"] = json!(true);
                let fixed = run(stack);
                assert_eq!(original.anomalies, [0., 0., 0.]);
                assert_eq!(fixed.anomalies, [1., 0., 0.]);
                assert_eq!(fixed.values, original.values);
                assert_eq!(fixed.validity, original.validity);
                let bounds = [
                    (original.lower_bound.unwrap(), fixed.lower_bound.unwrap()),
                    (original.upper_bound.unwrap(), fixed.upper_bound.unwrap()),
                ];
                for (i, (before, after)) in bounds.iter().enumerate() {
                    if (i == 1) == (sign > 0.) {
                        assert!(sign * (before[0] - after[0]) > 0.);
                        assert_eq!(after[0], after[1]);
                        assert_eq!(before[2], after[2]);
                    } else {
                        assert_eq!(before, after);
                    }
                }
            }
        }
    }

    #[test]
    fn repeated_spike_limit_respects_noise_direction_similarity_and_even_mad() {
        let samples = [8., 9., 10., 10., 10., 11., 38., 40.];
        // Upper median absolute deviation of [0,0,0,1,1,2,28,30] is 1.
        let limit = |pair, floor| TimeStack::repeat_limit(&samples, pair, 10., floor, 2.);
        assert!((limit([40., 38.], 0.).unwrap() - 38.5174).abs() < 1e-12);
        assert_eq!(limit([38., 40.], 2.), Some(38.));
        assert_eq!(limit([38., 40.], 3.5), None);
        assert_eq!(limit([40., -20.], 0.), None);
        assert_eq!(limit([40., 33.], 0.), None);
        assert_eq!(limit([20., 20.], 0.), None);
    }

    #[test]
    fn repeated_spike_limit_skips_incompatible_or_incomplete_histories() {
        let times: Vec<_> = (-8..0)
            .flat_map(|d| (0..24).map(move |j| d as f64 * DAY + j as f64 * 3600.))
            .collect();
        let mut values = vec![10.; times.len()];
        for d in [5, 6, 7] {
            values[d * 24] = 22.;
        }
        for mut stack in [
            json!({"aggregate":"average"}),
            json!({"timeShiftEnd":7}),
            json!({"timeShiftStart":2,"timeShiftEnd":9}),
            json!({"historyGuard":{"min":0,"reserveShifts":1}}),
            json!({"timeShiftEnd":9}),
        ] {
            if stack.get("timeShiftStart").is_none() && stack["timeShiftEnd"] == 9 {
                values[0] = f64::NAN;
            }
            let run = |params| {
                DynamicsEngine
                    .detect(&request((&times, &values), (&[0.], &[22.]), params))
                    .unwrap()
                    .result
            };
            let original = run(stack.clone());
            stack["limitRepeatedSpikes"] = json!(true);
            let fixed = run(stack);
            assert_eq!(fixed.upper_bound, original.upper_bound);
            assert_eq!(fixed.lower_bound, original.lower_bound);
        }
    }

    #[test]
    fn default_keeps_five_minute_phase_and_excludes_eighth_day() {
        let t = 9. * 3600. + 25. * 60.;
        let times: Vec<_> = (1..=8)
            .rev()
            .flat_map(|k| [t - k as f64 * DAY, t + 300. - k as f64 * DAY])
            .collect();
        let values: Vec<_> = (1..=8)
            .rev()
            .flat_map(|k| [if k == 8 { 0. } else { 1000. }, 100.])
            .collect();
        let current_times = [t, t + 300.];
        let req = request(
            (&times, &values),
            (&current_times, &[999., 100.]),
            json!({}),
        );
        let r = DynamicsEngine.detect(&req).unwrap().result;
        assert_eq!(r.values, [1000., 100.]);
        assert_eq!(r.anomalies, [1., 0.]);
        assert_eq!(
            DynamicsEngine
                .minimum_history_ms(&req.hyper_params)
                .unwrap(),
            604_800_000
        );
        assert_eq!(
            DynamicsEngine
                .minimum_history_ms(&json!({"trend":"daily"}))
                .unwrap(),
            0
        );
    }

    #[test]
    fn interval_alignment_scores_all_rows_and_only_trains_once_per_slot() {
        let times = [-2. * DAY + 17., -DAY + 6., -DAY + 25., -DAY + 300.];
        let current = [1., 299., 300.];
        let mut req = request(
            (&times, &[10., 100., 10., 99.]),
            (&current, &[50., 10., 99.]),
            json!({"timeShiftEnd":3,"xFilesFactor":1.}),
        );
        assert!(DynamicsEngine.detect(&req).unwrap().result.values[0].is_nan());
        req.hyper_params["timeStack"]["alignToInterval"] = json!(true);
        let r = DynamicsEngine.detect(&req).unwrap().result;
        assert_eq!(r.timestamps, [1000, 299000, 300000]);
        assert_eq!(r.observed_values, [50., 10., 99.]);
        assert_eq!(&r.values[..2], &[10., 10.]);
        assert_eq!(r.anomalies, [1., 0., 0.]);
        assert_eq!(r.validity.unwrap(), [true, true, false]);
        assert!(r.values[2].is_nan());
    }

    #[test]
    fn interval_alignment_keeps_guard_replacements_distinct_from_gaps() {
        let times = [-3. * DAY + 3., -2. * DAY + 2., -DAY + 20., -DAY + 50.];
        let stack = json!({"alignToInterval":true, "timeShiftEnd":3, "xFilesFactor":1.,
                          "historyGuard":{"min":0,"reserveShifts":1}});
        for last in [-1., f64::NAN] {
            let values = [8., 12., 200., last];
            let req = request((&times, &values), (&[2.], &[-1.]), stack.clone());
            let r = DynamicsEngine.detect(&req).unwrap().result;
            if last.is_finite() {
                assert_eq!(r.values, [10.]);
                assert_eq!(r.anomalies, [1.]);
            } else {
                assert!(r.values[0].is_nan());
                assert_eq!(r.validity.unwrap(), [false]);
            }
        }
    }

    #[test]
    fn interval_alignment_is_causal_with_subday_shifts_and_feedback() {
        let history: Vec<_> = (1..=288).rev().map(|k| -300. * k as f64 + 1.).collect();
        let values: Vec<_> = (1..=288).rev().map(|k| (k % 7) as f64).collect();
        let stack = json!({"alignToInterval":true, "timeShiftUnit":"1h","timeShiftEnd":13,
                          "residualCoverage":0.98,"adaptHighLevel":true,"reduceOnly":true});
        let run = |t: &[f64], x: &[f64]| {
            DynamicsEngine
                .detect(&request((&history, &values), (t, x), stack.clone()))
                .unwrap()
                .result
        };
        let prefix = run(&[2.], &[80.]);
        let all = run(&[2., 60., 3601.], &[80., 3., 2.]);
        let compact = run(&[60., 3601.], &[3., 2.]);
        assert_eq!(prefix.values[0], all.values[0]);
        assert_eq!(
            prefix.upper_bound.unwrap()[0],
            all.upper_bound.as_ref().unwrap()[0]
        );
        assert_eq!(
            prefix.lower_bound.unwrap()[0],
            all.lower_bound.as_ref().unwrap()[0]
        );
        assert_eq!(&all.values[1..], compact.values);
        assert_eq!(&all.upper_bound.unwrap()[1..], compact.upper_bound.unwrap());
        assert_eq!(&all.lower_bound.unwrap()[1..], compact.lower_bound.unwrap());
    }

    #[test]
    fn interval_alignment_rejects_overlapping_slots_and_split_days() {
        let mut req = request(
            (&[1.], &[1.]),
            (&[3.], &[2.]),
            json!({"alignToInterval":true}),
        );
        assert!(DynamicsEngine.detect(&req).is_err());
        req.interval_ms = 7 * 60_000;
        req.hyper_params["timeStack"]["timeShiftUnit"] = json!("7d");
        req.history = TimeSeriesInput::new(&[], &[]);
        assert!(DynamicsEngine.detect(&req).is_err());
    }

    #[test]
    fn weekly_shifts_respect_both_endpoints_and_aggregation() {
        let times = [-35. * DAY, -28. * DAY, -21. * DAY, -14. * DAY, -7. * DAY];
        let mut req = request(
            (&times, &[999., 100., 4., 1., 999.]),
            (&[0.], &[5.]),
            json!({"timeShiftUnit":"7d","timeShiftStart":2,"timeShiftEnd":5}),
        );
        assert_eq!(
            DynamicsEngine
                .minimum_history_ms(&req.hyper_params)
                .unwrap(),
            28 * 86_400_000
        );
        assert_eq!(DynamicsEngine.detect(&req).unwrap().result.values, [4.]);
        req.hyper_params["timeStack"]["aggregate"] = json!("average");
        assert_eq!(DynamicsEngine.detect(&req).unwrap().result.values, [35.]);
    }

    #[test]
    fn exact_gaps_xff_and_signed_prediction_bounds() {
        let times = [-4. * DAY, -3. * DAY + 0.001, -2. * DAY, -DAY];
        let mut req = request(
            (&times, &[-4., 100., f64::NAN, 0.]),
            (&[0.], &[-9.]),
            json!({"timeShiftEnd":5,"xFilesFactor":0.5}),
        );
        let r = DynamicsEngine.detect(&req).unwrap().result;
        assert_eq!(r.values, [-2.]);
        // Two matches, no adjacent historical pairs to calibrate the floor.
        let width = 2. * 12_f64.sqrt();
        assert_eq!(r.lower_bound.unwrap(), [-2. - width]);
        assert_eq!(r.upper_bound.unwrap(), [-2. + width]);
        assert_eq!(r.anomalies, [1.]);
        req.hyper_params["timeStack"]["xFilesFactor"] = json!(0.51);
        let sparse = DynamicsEngine.detect(&req).unwrap().result;
        assert!(sparse.values[0].is_nan());
        assert_eq!(sparse.validity.unwrap(), [false]);
    }

    #[test]
    fn intraday_prefix_is_causal_and_one_match_only_supplies_a_center() {
        let req = request(
            (&[], &[]),
            (&[0., 3600., 7200., 10800.], &[1., 3., 5., f64::NAN]),
            json!({"timeShiftUnit":"1h","timeShiftEnd":3}),
        );
        let r = DynamicsEngine.detect(&req).unwrap().result;
        assert!(r.values[0].is_nan());
        assert_eq!(r.values[1..], [1., 2., 4.]);
        assert!(r.upper_bound.unwrap()[1].is_nan());
        assert_eq!(r.validity.unwrap(), [false, false, true, false]);
    }

    #[test]
    fn seasonal_floor_uses_only_finite_pairs_in_requested_periods() {
        // Skip yesterday and anything older than three days. At midnight the
        // two samples agree but five minutes later the daily error was four.
        let times = [
            -4. * DAY,
            -3. * DAY,
            -3. * DAY + 300.,
            -3. * DAY + 600.,
            -2. * DAY,
            -2. * DAY + 300.,
            -2. * DAY + 600.,
            -2. * DAY + 900.,
            -DAY,
        ];
        let values = [1000., 10., 20., f64::NAN, 10., 24., 1000., 1000., 1000.];
        let stack = json!({"timeShiftStart":2, "timeShiftEnd":4});
        for (x, expected) in [(14., 0.), (16., 1.)] {
            let observed = [x, 9999.];
            let req = request((&times, &values), (&[0., 300.], &observed), stack.clone());
            let r = DynamicsEngine.detect(&req).unwrap().result;
            assert_eq!(r.values, [10., 22.]);
            assert_eq!(r.anomalies[0], expected);
            assert_eq!(
                r.upper_bound.unwrap()[0],
                10. + 4. * std::f64::consts::FRAC_PI_2.sqrt()
            );
        }
    }

    #[test]
    fn median_spread_includes_the_offset_from_the_mean() {
        let req = request(
            (&[-3. * DAY, -2. * DAY, -DAY], &[1., 1., 7.]),
            (&[0.], &[10.]),
            json!({}),
        );
        let r = DynamicsEngine.detect(&req).unwrap().result;
        assert_eq!(r.values, [1.]);
        assert_eq!(r.upper_bound.unwrap(), [1. + 2. * 24_f64.sqrt()]);
        assert_eq!(r.anomalies, [0.]);
    }

    #[test]
    fn insufficient_residuals_keep_v2_decisions_and_report_fallback() {
        let mut req = request(
            (&[-3. * DAY, -2. * DAY, -DAY], &[1., 1., 7.]),
            (&[0.], &[10.]),
            json!({}),
        );
        let original = DynamicsEngine.detect(&req).unwrap().result;
        req.hyper_params["timeStack"]["residualCoverage"] = json!(0.98);
        let result = DynamicsEngine.detect(&req).unwrap().result;
        assert_eq!(result.values, original.values);
        assert_eq!(result.lower_bound, original.lower_bound);
        assert_eq!(result.upper_bound, original.upper_bound);
        assert_eq!(result.anomalies, original.anomalies);
        assert!(result
            .diagnostics
            .unwrap()
            .reason
            .unwrap()
            .contains("insufficient historical errors"));
        req.hyper_params["timeStack"]["adaptHighLevel"] = json!(true);
        let event = DynamicsEngine.detect(&req).unwrap().result;
        assert_eq!(event.lower_bound, original.lower_bound);
        assert_eq!(event.upper_bound, original.upper_bound);
    }

    #[test]
    fn rejects_misaligned_or_ambiguous_history() {
        for history in [
            (&[0., 0.][..], &[1., 2.][..]),
            (&[1., 0.], &[1., 2.]),
            (&[0., f64::NAN], &[1., 2.]),
            (&[0.], &[]),
        ] {
            let req = request(history, (&[DAY], &[5.]), json!({}));
            assert!(DynamicsEngine.detect(&req).is_err());
        }
    }

    #[test]
    fn guard_replaces_rejected_shifts_in_order_but_preserves_holes() {
        let times = [-5. * DAY, -4. * DAY, -3. * DAY, -2. * DAY, -DAY];
        let guard = json!({"timeShiftEnd":4, "xFilesFactor":1., "historyGuard":{"min":0.,"max":50.,"reserveShifts":2}});
        let mut req = request((&times, &[50., 40., 30., -1., 10.]), (&[0.], &[0.]), guard);
        assert_eq!(
            DynamicsEngine
                .minimum_history_ms(&req.hyper_params)
                .unwrap(),
            5 * 86_400_000
        );
        let r = DynamicsEngine.detect(&req).unwrap().result;
        assert_eq!(r.values, [30.]); // 10, 30, 40. The fifth shift is unused.
        assert_eq!(r.lower_bound.unwrap(), [0.]);
        assert_eq!(r.upper_bound.unwrap(), [50.]);
        assert_eq!(r.anomalies, [0.]); // inclusive
        req.history = TimeSeriesInput::new(&times, &[50., 40., 30., f64::NAN, 10.]);
        let gap = DynamicsEngine.detect(&req).unwrap().result;
        assert!(gap.values[0].is_nan());
        assert_eq!(gap.validity.unwrap(), [false]);
        req.history = TimeSeriesInput::new(&times, &[50., 40., 99., -1., 10.]);
        assert_eq!(DynamicsEngine.detect(&req).unwrap().result.values, [40.]);
    }

    #[test]
    fn rejected_subday_value_is_scored_but_never_trains_later_phases() {
        let h = 3600.;
        let stack = json!({"timeShiftUnit":"1h","timeShiftEnd":3,"historyGuard":{"min":0,"reserveShifts":1}});
        let history = [-2. * h, -h];
        let current = [0., h, 2. * h];
        let req = request((&history, &[0., 20.]), (&current, &[-1., -1., -1.]), stack);
        let r = DynamicsEngine.detect(&req).unwrap().result;
        assert_eq!(r.values, [10., 10., 20.]);
        assert_eq!(&r.anomalies[..2], &[1., 1.]);
        assert_eq!(r.validity.unwrap(), [true, true, false]);
        assert!(r.lower_bound.unwrap()[2].is_nan());
    }

    #[test]
    fn rejected_magnitudes_cannot_change_calibration_or_adaptation() {
        let ts: Vec<_> = (-288 * 9..0).map(|i| i as f64 * 300.).collect();
        let current: Vec<_> = (0..288).map(|i| i as f64 * 300.).collect();
        let run = |bad: f64, reduce: bool| {
            let xs: Vec<_> = (0..ts.len())
                .map(|i| {
                    if i % 17 == 0 {
                        bad
                    } else {
                        10. + (i % 7) as f64
                    }
                })
                .collect();
            let observations: Vec<_> = (0..288).map(|i| if i < 96 { bad } else { 20. }).collect();
            let stack = json!({"historyGuard":{"max":25,"reserveShifts":2},"residualCoverage":0.98,
                "adaptHighLevel":reduce,"reduceOnly":reduce});
            DynamicsEngine
                .detect(&request((&ts, &xs), (&current, &observations), stack))
                .unwrap()
                .result
        };
        let a = run(50., true);
        let b = run(1e9, true);
        assert_eq!(a.values, b.values);
        assert_eq!(a.upper_bound, b.upper_bound);
        assert_eq!(a.lower_bound, b.lower_bound);
        assert!(a.anomalies[..96].iter().all(|&x| x == 1.));
        let reference = run(50., false);
        assert_eq!(a.validity, reference.validity);
        assert!(a
            .anomalies
            .iter()
            .zip(reference.anomalies)
            .all(|(&x, y)| x <= y));
    }

    #[test]
    fn guard_validates_limits_and_history_budget() {
        for stack in [
            json!({"historyGuard":{}}),
            json!({"historyGuard":{"min":12,"max":11}}),
            json!({"historyGuard":{"min":0,"reserveShifts":360}}),
            json!({"timeShiftStart":4294967294u32,"timeShiftEnd":4294967295u32,
                "historyGuard":{"min":0,"reserveShifts":1}}),
            json!({"residualCoverage":0.98,"reduceOnly":true}),
            json!({"confirmBias":true}),
            json!({"residualCoverage":0.98,"adaptHighLevel":true,"confirmBias":true}),
            json!({"residualCoverage":0.98,"adaptHighLevel":true,"reduceOnly":true,"earlyBreakout":true}),
        ] {
            assert!(DynamicsEngine
                .minimum_history_ms(&json!({"timeStack":stack}))
                .is_err());
        }
    }

    #[test]
    fn rejects_invalid_shifts_and_honors_cancellation() {
        for stack in [
            json!({"timeShiftUnit":"-1d"}),
            json!({"timeShiftUnit":"+1d"}),
            json!({"timeShiftUnit":"1m"}),
            json!({"timeShiftStart":0}),
            json!({"timeShiftEnd":1}),
            json!({"timeShiftEnd":368}),
            json!({"timeShiftUnit":"2000w","timeShiftStart":4000000000u32,"timeShiftEnd":4000000001u32}),
            json!({"aggregate":"sum"}),
            json!({"xFilesFactor":1.01}),
            json!({"shiftEnd":4}),
            json!({"residualCoverage":1.0}),
            json!({"residualCoverage":0.8}),
            json!({"adaptHighLevel":true}),
            json!({"residualCoverage":0.98,"earlyBreakout":true}),
        ] {
            let req = request((&[], &[]), (&[0.], &[5.]), stack);
            assert!(DynamicsEngine.detect(&req).is_err(), "{}", req.hyper_params);
        }
        let mut req = request((&[], &[]), (&[0.], &[5.]), json!({}));
        req.cancelled = Some(Arc::new(AtomicBool::new(true)));
        assert!(matches!(
            DynamicsEngine.detect(&req),
            Err(RsodError::Cancelled)
        ));
    }
}
