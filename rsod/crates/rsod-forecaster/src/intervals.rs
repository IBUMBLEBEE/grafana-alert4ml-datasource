//! Interval construction uses only residuals preceding the anchor and the
//! corresponding point forecast. No observation in the scoring window is used.
use serde::Deserialize;

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum IntervalMode {
    #[default]
    Standard,
    Calibrated,
    Dynamic,
    Adaptive,
    Conformal,
    Holdout,
}

impl IntervalMode {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::Calibrated => "calibrated",
            Self::Dynamic => "dynamic",
            Self::Conformal => "conformal",
            Self::Adaptive => "adaptive",
            Self::Holdout => "holdout",
        }
    }

    pub(crate) fn needs_holdout(self) -> bool {
        matches!(
            self,
            Self::Calibrated | Self::Holdout | Self::Adaptive | Self::Conformal
        )
    }
}

/// The fitted interval is independent of the booster and reusable across
/// every point at this anchor.
pub(crate) struct Interval {
    pub sigma: f64,
    offsets: (f64, f64),
    mode: IntervalMode,
    allow_negative: bool,
}

pub(super) fn residual_sigma(residuals: &[f64]) -> rsod_core::Result<f64> {
    if residuals.len() < 2 {
        return Err(rsod_core::RsodError::Validation(
            "insufficient forecast residuals",
        ));
    }
    let mean = residuals.iter().sum::<f64>() / residuals.len() as f64;
    let variance =
        residuals.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / (residuals.len() - 1) as f64;
    let sigma = variance.sqrt();
    if !sigma.is_finite() {
        return Err(rsod_core::RsodError::Validation(
            "non-finite forecast residual scale",
        ));
    }
    Ok(sigma)
}

/// Zeros can dominate an intermittent series. Estimate uncertainty
/// for expected pulses from training rows with a positive phase reference,
/// using the same interval multiplier and no current observations.
pub(super) fn pulse_sigma(offsets: &[f64], residuals: &[f64]) -> Option<f64> {
    if offsets.iter().filter(|&&x| x == 0.).count() * 2 < offsets.len() {
        return None;
    }
    let positive: Vec<_> = offsets
        .iter()
        .zip(residuals)
        .filter_map(|(&x, &e)| (x > 0.).then_some(e))
        .collect();
    if positive.len() < 24 {
        return None;
    }
    residual_sigma(&positive).ok()
}

impl Interval {
    pub fn fit(
        mode: IntervalMode,
        training_sigma: f64,
        holdout: &mut [f64],
        multiplier: f64,
        allow_negative: bool,
    ) -> rsod_core::Result<Self> {
        if mode.needs_holdout() && holdout.is_empty() {
            return Err(rsod_core::RsodError::Validation(
                "insufficient forecast residuals",
            ));
        }
        let sigma = if mode == IntervalMode::Holdout {
            residual_sigma(holdout)?
        } else {
            training_sigma
        };
        let margin = multiplier * sigma;
        let offsets = if mode == IntervalMode::Adaptive {
            // Estimate signed tails independently. Limit how much one noisy
            // holdout can widen a tail or one quiet holdout can shrink it.
            holdout.sort_unstable_by(f64::total_cmp);
            let tail = holdout.len() / 40;
            let limit = |width: f64| width.clamp(3. * sigma, 4. * sigma);
            (
                -limit(-holdout[tail]),
                limit(holdout[holdout.len() - 1 - tail]),
            )
        } else if mode == IntervalMode::Calibrated {
            // Preserve the original minimum width on both sides of the refit.
            holdout.sort_unstable_by(f64::total_cmp);
            let tail = holdout.len() / 100;
            (
                holdout[tail].min(-margin),
                holdout[holdout.len() - 1 - tail].max(margin),
            )
        } else {
            (-margin, margin)
        };
        Ok(Self {
            sigma,
            offsets,
            mode,
            allow_negative,
        })
    }

    fn dynamic_margin(&self, prediction: f64) -> f64 {
        (0.30 * prediction).clamp(2. * self.sigma, 3. * self.sigma)
    }

    pub fn bounds_at(&self, prediction: f64, seasonal: Option<f64>) -> (f64, f64) {
        let (lower, upper) = self.bounds(prediction);
        if let (IntervalMode::Adaptive, Some(level)) = (self.mode, seasonal) {
            // Cover a recurring peak or trough only up to the dynamic margin.
            // A bad reference must never repair an invalid forecast.
            if lower.is_finite() && upper.is_finite() && lower <= upper {
                let margin = self.dynamic_margin(prediction);
                return (
                    lower.min((prediction - margin).max(0.8 * level)),
                    upper.max((prediction + margin).min(1.2 * level)),
                );
            }
        }
        (lower, upper)
    }

    fn bounds(&self, prediction: f64) -> (f64, f64) {
        let (low, high) = if self.mode == IntervalMode::Adaptive && prediction >= 20. {
            let (lo, hi) = self.offsets;
            // Tighter downside cap preserves sensitivity to traffic loss.
            let cap = |fraction: f64| (fraction * prediction).max(1.5 * self.sigma);
            (lo.max(-cap(0.50)), hi.min(cap(0.60)))
        } else if self.mode == IntervalMode::Dynamic {
            let margin = self.dynamic_margin(prediction);
            (-margin, margin)
        } else {
            self.offsets
        };
        let lower = prediction + low;
        let lower = if (matches!(self.mode, IntervalMode::Dynamic | IntervalMode::Adaptive)
            || !self.allow_negative)
            && lower.is_finite()
        {
            lower.max(0.)
        } else {
            lower
        };
        // Leave inverted intervals invalid for DetectionResult::from_bounds.
        (lower, prediction + high)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn adaptive_tails_are_calibrated_independently() {
        let mut residuals = [0.; 100];
        residuals[..5].fill(-32.);
        residuals[95..].fill(70.);
        let interval =
            Interval::fit(IntervalMode::Adaptive, 10., &mut residuals, 2., false).unwrap();
        assert_eq!(interval.bounds(100.), (68., 140.));
        assert_eq!(interval.bounds(50.), (25., 80.));
        assert_eq!(interval.bounds(0.), (0., 40.));
        assert_eq!(interval.bounds(30.), (15., 48.));
        assert_eq!(interval.bounds_at(30., Some(100.)), (15., 50.));
        assert_eq!(interval.bounds_at(30., None), (15., 48.));
        assert_eq!(interval.bounds_at(-50., Some(100.)), (0., -10.));
        assert!(interval.bounds_at(f64::NAN, Some(100.)).1.is_nan());
    }

    #[test]
    fn dynamic_width_is_level_dependent_and_bounded() {
        let interval = Interval::fit(IntervalMode::Dynamic, 10., &mut [], 9., true).unwrap();
        assert_eq!(interval.bounds(5.), (0., 25.));
        assert_eq!(interval.bounds(80.), (56., 104.));
        assert_eq!(interval.bounds(120.), (90., 150.));
        assert!(interval.bounds(f64::NAN).1.is_nan());
        let flat = Interval::fit(IntervalMode::Dynamic, 0., &mut [], 2., false).unwrap();
        assert_eq!(flat.bounds(42.), (42., 42.));
    }

    #[test]
    fn holdout_sigma_is_independent_of_training_residuals() {
        for train in [0., 1., 100.] {
            let interval =
                Interval::fit(IntervalMode::Holdout, train, &mut [-10., 0., 10.], 2., true)
                    .unwrap();
            assert_eq!(interval.bounds(5.), (-15., 25.));
        }
    }
}
