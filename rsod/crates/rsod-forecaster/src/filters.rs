//! Optional Forecast filters. Always replay the complete prefix of this
//! model window, before the backend trims a zoom or aggregates points.
use rsod_core::{types::epoch_millis, DetectionReadiness, DetectionResult, TimeSeriesInput};

#[derive(Default, Clone, Copy)]
pub(super) struct BandOptions {
    pub tolerance_pct: f64,
    pub volatility_scaling: bool,
}

impl BandOptions {
    /// Increase only the dense-count band. Recent absolute prediction errors
    /// are normalized by the fitted noise scale. Use a median so one spike
    /// does not cause an immediate loss of sensitivity.
    pub fn widen(
        self,
        data: TimeSeriesInput,
        step: i64,
        sigma: f64,
        predictions: &[f64],
        lower: &mut [f64],
        upper: &mut [f64],
    ) {
        if self.tolerance_pct == 0. && !self.volatility_scaling {
            return;
        }
        const WINDOW: usize = 16;
        let mut errors = [0.; WINDOW];
        let mut count = 0;
        let mut previous = None;
        for (i, &p) in predictions.iter().enumerate() {
            let t = epoch_millis(data.timestamps[i]);
            if previous != t.checked_sub(step) {
                count = 0;
            }
            previous = Some(t);
            if !p.is_finite()
                || !lower[i].is_finite()
                || !upper[i].is_finite()
                || lower[i] > upper[i]
            {
                count = 0;
                continue;
            }
            // Around 0.67 sigma is typical for absolute Gaussian errors.
            // Keep a dead zone until one sigma. Relax back to the original
            // fitted interval when the noisy stretch leaves the window.
            let extra = if count >= WINDOW {
                let mut sorted = errors;
                sorted.sort_unstable_by(f64::total_cmp);
                let median = (sorted[7] + sorted[8]) * 0.5;
                ((median - 1.) * 0.25).clamp(0., 0.20)
            } else {
                0.
            };
            if p >= super::adaptive::MIN_LEVEL {
                let pad = p * (self.tolerance_pct / 100.);
                lower[i] = (lower[i] - pad - extra * (p - lower[i]).max(0.)).max(0.);
                upper[i] += pad + extra * (upper[i] - p).max(0.);
            }
            // Observe only after publishing this point's band.
            let x = data.values[i];
            if self.volatility_scaling && sigma > 0. && x.is_finite() && x >= 0. {
                errors[count % WINDOW] = ((x - p).abs() / sigma).min(3.);
                count += 1;
            } else {
                count = 0;
            }
        }
    }
}

/// A gap invalidates decisions until enough contiguous observations exist
/// again. Pending valid detections return zero, never backfill a prior alert.
pub(super) fn confirm(
    result: &mut DetectionResult,
    history: TimeSeriesInput,
    step: i64,
    required: usize,
    warmup: usize,
) {
    if required == 1 && warmup == 0 {
        return;
    }
    let Some(valid) = &mut result.validity else {
        return;
    };
    let mut previous = None;
    let mut warming = false;
    let mut contiguous = 0;
    let mut count = 0;
    let start = history.len().saturating_sub(warmup);
    for (&time, &x) in history.timestamps[start..]
        .iter()
        .zip(&history.values[start..])
    {
        let t = epoch_millis(time);
        if previous != t.checked_sub(step) {
            contiguous = 0;
        }
        contiguous = if x.is_finite() { contiguous + 1 } else { 0 };
        previous = Some(t);
    }
    for (i, &t) in result.timestamps.iter().enumerate() {
        if previous != t.checked_sub(step) {
            count = 0;
            contiguous = 0;
        }
        previous = Some(t);
        if warmup > 0 && (contiguous < warmup || !result.observed_values[i].is_finite()) {
            warming |= valid[i];
            valid[i] = false;
            result.values[i] = f64::NAN;
            if let (Some(lo), Some(hi)) = (&mut result.lower_bound, &mut result.upper_bound) {
                lo[i] = f64::NAN;
                hi[i] = f64::NAN;
            }
        }
        contiguous = if result.observed_values[i].is_finite() {
            contiguous + 1
        } else {
            0
        };
        count = if valid[i] && result.anomalies[i] == 1. {
            count + 1
        } else {
            0
        };
        result.anomalies[i] = f64::from(count >= required);
    }
    // The prefix may start hours before the visible query. Once recovered,
    // an old gap must not keep an otherwise ready model in warmup.
    if let Some(info) = result
        .diagnostics
        .as_mut()
        .filter(|_| warming && valid.last() == Some(&false))
    {
        if valid.iter().any(|&v| v) {
            info.readiness = DetectionReadiness::PartialReady;
        } else {
            info.readiness = DetectionReadiness::WarmingUp;
        }
        info.reason = Some(format!(
            "Forecast requires {warmup} consecutive observations after a gap"
        ));
        if let Some(stats) = info.forecast.as_mut() {
            stats.latest_pattern = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse_forecast_hyper_params;
    use serde_json::json;

    #[test]
    fn legacy_defaults_and_validation() {
        let p = parse_forecast_hyper_params(&json!({"intervalMode":"adaptive"})).unwrap();
        assert_eq!(
            (p.tolerance_pct, p.confirm_points, p.gap_warmup_points),
            (0., 1, 0)
        );
        assert!(!p.volatility_scaling);
        for bad in [
            json!({"confirmPoints":0}),
            json!({"confirmPoints":11}),
            json!({"gapWarmupPoints":65}),
            json!({"intervalMode":"adaptive","tolerancePct":5.1}),
            json!({"intervalMode":"adaptive","tolerancePct":-1}),
        ] {
            assert!(parse_forecast_hyper_params(&bad).is_err());
        }
    }

    #[test]
    fn confirmation_requires_distinct_adjacent_valid_points_and_restarts_after_gaps() {
        let history = TimeSeriesInput::new(&[0., 1.], &[10.; 2]);
        let mut r = DetectionResult::from_bounds(
            vec![
                2000, 3000, 4000, 5000, 6000, 7000, 8000, 10000, 11000, 12000, 13000, 14000,
            ],
            vec![
                20.,
                20.,
                f64::NAN,
                20.,
                20.,
                20.,
                20.,
                20.,
                20.,
                20.,
                10.,
                20.,
            ],
            vec![10.; 12],
            vec![9.; 12],
            vec![11.; 12],
            "",
        )
        .unwrap();
        let mut daily = r.clone();
        confirm(&mut daily, history, 1000, 2, 0);
        assert_eq!(
            daily.anomalies,
            [0., 1., 0., 0., 1., 1., 1., 0., 1., 1., 0., 0.]
        );
        let mut interrupted = r.clone();
        interrupted.timestamps[11] += 1000;
        confirm(&mut interrupted, history, 1000, 2, 2);
        assert_eq!(
            interrupted.diagnostics.unwrap().readiness,
            DetectionReadiness::PartialReady
        );
        confirm(&mut r, history, 1000, 2, 2);
        assert_eq!(
            r.validity.unwrap(),
            [true, true, false, false, false, true, true, false, false, true, true, true]
        );
        assert_eq!(
            r.anomalies,
            [0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0.]
        );
        assert!(r.upper_bound.unwrap()[3].is_nan());
        assert_eq!(r.diagnostics.unwrap().readiness, DetectionReadiness::Ready);
    }

    #[test]
    fn widening_is_causal_bounded_and_reversible() {
        let bands = BandOptions {
            tolerance_pct: 1.,
            volatility_scaling: true,
        };
        let times: Vec<_> = (0..36).map(f64::from).collect();
        let run = |x: &[f64]| {
            let mut lo = [90.; 36];
            let mut hi = [110.; 36];
            bands.widen(
                TimeSeriesInput::new(&times, x),
                1000,
                5.,
                &[100.; 36],
                &mut lo,
                &mut hi,
            );
            (lo, hi)
        };
        let mut observations = [100.; 36];
        observations[..16].fill(110.);
        let (lo, hi) = run(&observations);
        assert_eq!((lo[15], hi[15]), (89., 111.));
        assert_eq!((lo[16], hi[16]), (87., 113.));
        assert_eq!(hi[32], 111.);
        observations[16] = f64::NAN;
        let (_, gap) = run(&observations);
        assert_eq!(gap[16], hi[16]);
        assert_eq!(gap[17], 111.);
        observations.fill(100.);
        observations[12] = 1e9;
        assert_eq!(run(&observations).1, [111.; 36]);
    }
}
