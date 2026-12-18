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
    Holdout,
}

impl IntervalMode {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::Calibrated => "calibrated",
            Self::Dynamic => "dynamic",
            Self::Adaptive => "adaptive",
            Self::Holdout => "holdout",
        }
    }

    pub(crate) fn needs_holdout(self) -> bool {
        matches!(self, Self::Calibrated | Self::Holdout | Self::Adaptive)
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

impl Interval {
    pub fn fit(
        mode: IntervalMode,
        training: &[f64],
        holdout: &mut [f64],
        multiplier: f64,
        allow_negative: bool,
    ) -> rsod_core::Result<Self> {
        let residuals = if mode == IntervalMode::Holdout {
            &*holdout
        } else {
            training
        };
        if residuals.len() < 2 || (mode.needs_holdout() && holdout.is_empty()) {
            return Err(rsod_core::RsodError::Validation(
                "insufficient forecast residuals",
            ));
        }
        let mean = residuals.iter().sum::<f64>() / residuals.len() as f64;
        let variance = residuals.iter().map(|r| (r - mean).powi(2)).sum::<f64>()
            / (residuals.len() - 1) as f64;
        let sigma = variance.sqrt();
        if !sigma.is_finite() {
            return Err(rsod_core::RsodError::Validation(
                "non-finite forecast residual scale",
            ));
        }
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

    pub fn bounds(&self, prediction: f64) -> (f64, f64) {
        let (low, high) = if self.mode == IntervalMode::Adaptive && prediction >= 20. {
            let (lo, hi) = self.offsets;
            // Tighter downside cap preserves sensitivity to traffic loss.
            let cap = |fraction: f64| (fraction * prediction).max(1.5 * self.sigma);
            (lo.max(-cap(0.50)), hi.min(cap(0.60)))
        } else if self.mode == IntervalMode::Dynamic {
            let margin = (0.30 * prediction).clamp(2. * self.sigma, 3. * self.sigma);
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
        let interval = Interval::fit(
            IntervalMode::Adaptive,
            &[-10., 0., 10.],
            &mut residuals,
            2.,
            false,
        )
        .unwrap();
        assert_eq!(interval.bounds(100.), (68., 140.));
        assert_eq!(interval.bounds(50.), (25., 80.));
        assert_eq!(interval.bounds(0.), (0., 40.));
    }

    #[test]
    fn dynamic_width_is_level_dependent_and_bounded() {
        let interval =
            Interval::fit(IntervalMode::Dynamic, &[-10., 0., 10.], &mut [], 9., true).unwrap();
        assert_eq!(interval.bounds(5.), (0., 25.));
        assert_eq!(interval.bounds(80.), (56., 104.));
        assert_eq!(interval.bounds(120.), (90., 150.));
        assert!(interval.bounds(f64::NAN).1.is_nan());
        let flat = Interval::fit(IntervalMode::Dynamic, &[0., 0.], &mut [], 2., false).unwrap();
        assert_eq!(flat.bounds(42.), (42., 42.));
    }

    #[test]
    fn holdout_sigma_is_independent_of_training_residuals() {
        for train in [&[][..], &[-1., 0., 1.], &[-100., 0., 100.]] {
            let interval =
                Interval::fit(IntervalMode::Holdout, train, &mut [-10., 0., 10.], 2., true)
                    .unwrap();
            assert_eq!(interval.bounds(5.), (-15., 25.));
        }
    }
}
