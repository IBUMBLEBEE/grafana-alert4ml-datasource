use serde::{Deserialize, Serialize};

/// Column name constants shared across crates.
pub const TIMESTAMP_COL: &str = "time";
pub const VALUE_COL: &str = "value";
pub const PRED_COL: &str = "pred";
pub const BASELINE_VALUE_COL: &str = "baseline";
pub const LOWER_BOUND_COL: &str = "lower_bound";
pub const UPPER_BOUND_COL: &str = "upper_bound";
pub const ANOMALY_COL: &str = "anomaly";

/// Raw time-series input: `[timestamp, value]` pairs.
///
/// This is the primary data exchange format between Go (via FFI) and Rust.
pub type TimeSeriesData = Vec<[f64; 2]>;

/// Round epoch seconds back to the detector grid. Truncating a floating-point
/// round trip through seconds can move a sample into the previous millisecond.
pub fn epoch_millis(seconds: f64) -> i64 {
    (seconds * 1000.0).round() as i64
}

/// Columnar time-series input — zero-copy friendly.
///
/// Holds references to timestamp and value slices, allowing FFI callers
/// to pass Arrow column buffers directly without copying into `Vec<[f64; 2]>`.
#[derive(Debug, Clone, Copy)]
pub struct TimeSeriesInput<'a> {
    pub timestamps: &'a [f64],
    pub values: &'a [f64],
}

impl<'a> TimeSeriesInput<'a> {
    pub fn new(timestamps: &'a [f64], values: &'a [f64]) -> Self {
        Self { timestamps, values }
    }

    pub fn len(&self) -> usize {
        self.timestamps.len()
    }

    pub fn is_empty(&self) -> bool {
        self.timestamps.is_empty()
    }
}

/// Owned columnar time-series data.
///
/// Used when the caller owns the buffers (e.g., reading from CSV in tests).
/// Call `.as_input()` to get a zero-copy `TimeSeriesInput` reference.
#[derive(Debug, Clone)]
pub struct OwnedTimeSeries {
    pub timestamps: Vec<f64>,
    pub values: Vec<f64>,
}

impl OwnedTimeSeries {
    pub fn as_input(&self) -> TimeSeriesInput<'_> {
        TimeSeriesInput::new(&self.timestamps, &self.values)
    }

    /// Convert from legacy `&[[f64; 2]]` row-oriented format.
    pub fn from_pairs(data: &[[f64; 2]]) -> Self {
        let mut timestamps = Vec::with_capacity(data.len());
        let mut values = Vec::with_capacity(data.len());
        for &[t, v] in data {
            timestamps.push(t);
            values.push(v);
        }
        Self { timestamps, values }
    }
}

/// Per-query detector readiness. Point validity remains a separate vector.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DetectionReadiness {
    WarmingUp,
    Preliminary,
    PartialReady,
    Ready,
    Unavailable,
}

/// Prequential diagnostics. Each horizon refers to a completed window.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HorizonDiagnostics {
    pub buckets: usize,
    pub calibration_points: usize,
    pub radius: f64,
    pub prediction: Option<f64>,
    pub observed: Option<f64>,
    pub alarm: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ConformalDiagnostics {
    pub coverage: f64,
    pub fallback: bool,
    pub training_points: usize,
    pub validation_points: usize,
    pub validation_mae: f64,
    pub baseline_mae: f64,
    pub trees: usize,
    pub learning_rate: f64,
    pub online_updates: usize,
    pub drift_events: usize,
    pub drift_active: bool,
    pub horizons: Vec<HorizonDiagnostics>,
}

/// Forecast training coverage and out-of-sample errors at the last model anchor.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ForecastDiagnostics {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conformal: Option<ConformalDiagnostics>,
    #[serde(default)]
    pub n_lags: usize,
    #[serde(default)]
    pub lag_reference: Option<String>,
    #[serde(default)]
    pub interval_mode: String,
    #[serde(default)]
    pub interval_sigma: Option<f64>,
    #[serde(default)]
    pub adaptive_path: Option<String>,
    #[serde(default)]
    pub patterns_enabled: bool,
    #[serde(default)]
    pub shifts_enabled: bool,
    #[serde(default)]
    pub freezes_enabled: bool,
    #[serde(default)]
    pub latest_pattern: Option<String>,
    pub history_points: usize,
    pub usable_history: usize,
    /// (lag in samples, finite training pairs), including unsupported periods.
    pub period_pairs: Vec<(usize, usize)>,
    pub calibration_enabled: bool,
    pub calibration_points: usize,
    pub holdout_mae: Option<f64>,
    pub previous_value_mae: Option<f64>,
}

/// Model-level diagnostics for detectors with a training lifecycle.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectionDiagnostics {
    pub readiness: DetectionReadiness,
    pub active_models: usize,
    pub required_models: usize,
    #[serde(default)]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forecast: Option<ForecastDiagnostics>,
}

/// Result of anomaly detection, containing scores and optional bounds.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectionResult {
    /// Timestamps (epoch millis)
    pub timestamps: Vec<i64>,
    /// Original or predicted values
    pub values: Vec<f64>,
    /// Observed metric values aligned with `timestamps`.
    #[serde(default)]
    pub observed_values: Vec<f64>,
    /// Finite anomaly flags: 0.0 = normal, 1.0 = anomaly.
    /// Display adapters, not detection engines, turn these into sparse points.
    pub anomalies: Vec<f64>,
    /// Optional internal detector score aligned with timestamps (K-means:
    /// 0..=100). Adapters may use it for aggregation without exposing it as a
    /// Grafana result field.
    #[serde(default)]
    pub scores: Option<Vec<f64>>,
    /// Optional point validity aligned with timestamps. Invalid is not normal.
    #[serde(default)]
    pub validity: Option<Vec<bool>>,
    /// Optional model-level readiness information.
    #[serde(default)]
    pub diagnostics: Option<DetectionDiagnostics>,
    /// Upper bound of confidence interval (optional)
    pub upper_bound: Option<Vec<f64>>,
    /// Lower bound of confidence interval (optional)
    pub lower_bound: Option<Vec<f64>>,
}

impl DetectionResult {
    /// Dynamics and Forecast share the same nullable decision contract.
    /// A finite observation alone is insufficient evidence of normality.
    pub fn from_bounds(
        timestamps: Vec<i64>,
        observed_values: Vec<f64>,
        values: Vec<f64>,
        mut lower: Vec<f64>,
        mut upper: Vec<f64>,
        missing_reason: &str,
    ) -> crate::Result<Self> {
        let n = timestamps.len();
        if [
            observed_values.len(),
            values.len(),
            lower.len(),
            upper.len(),
        ]
        .iter()
        .any(|&len| len != n)
        {
            return Err(crate::RsodError::Validation("misaligned detection columns"));
        }
        let mut validity = Vec::with_capacity(n);
        let mut anomalies = Vec::with_capacity(n);
        let mut fitted = 0;
        for i in 0..n {
            let available = values[i].is_finite()
                && lower[i].is_finite()
                && upper[i].is_finite()
                && lower[i] <= upper[i];
            if !available {
                lower[i] = f64::NAN;
                upper[i] = f64::NAN;
            }
            fitted += usize::from(available);
            let x = observed_values[i];
            let valid = available && x.is_finite();
            validity.push(valid);
            anomalies.push(if valid && (x < lower[i] || x > upper[i]) {
                1.0
            } else {
                0.0
            });
        }
        let (readiness, reason) = if fitted == 0 {
            (
                DetectionReadiness::WarmingUp,
                Some(missing_reason.to_owned()),
            )
        } else if !validity.iter().any(|v| *v) {
            (
                DetectionReadiness::Unavailable,
                Some("No usable observations".into()),
            )
        } else if fitted < n {
            (
                DetectionReadiness::PartialReady,
                Some(missing_reason.to_owned()),
            )
        } else {
            (DetectionReadiness::Ready, None)
        };
        Ok(Self {
            timestamps,
            values,
            observed_values,
            anomalies,
            validity: Some(validity),
            scores: None,
            lower_bound: Some(lower),
            upper_bound: Some(upper),
            diagnostics: Some(DetectionDiagnostics {
                readiness,
                active_models: usize::from(fitted > 0),
                required_models: 1,
                reason,
                forecast: None,
            }),
        })
    }

    pub fn warming_up(current: TimeSeriesInput<'_>, reason: &str) -> crate::Result<Self> {
        let n = current.len();
        Self::from_bounds(
            current
                .timestamps
                .iter()
                .copied()
                .map(epoch_millis)
                .collect(),
            current.values.to_vec(),
            vec![f64::NAN; n],
            vec![f64::NAN; n],
            vec![f64::NAN; n],
            reason,
        )
    }
}

/// Classification of a time-series based on its statistical properties.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SeriesCharacteristic {
    /// Stationary series with no significant trend or seasonality
    Stationary,
    /// Series with a clear upward or downward trend
    Trending(TrendDirection),
    /// Series with detected seasonal patterns
    Seasonal { periods: Vec<usize> },
    /// Series with both seasonal patterns and a trend
    SeasonalWithTrend {
        periods: Vec<usize>,
        direction: TrendDirection,
    },
    /// Irregular / noisy series with high coefficient of variation and no clear pattern
    Irregular,
}

/// Direction of a detected trend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TrendDirection {
    Up,
    Down,
}

#[cfg(test)]
mod tests {
    use super::{epoch_millis, DetectionResult};

    #[test]
    fn invalid_intervals_and_missing_observations_cannot_fire_or_report_normal() {
        let r = DetectionResult::from_bounds(
            vec![0, 1, 2, 3, 4, 5],
            vec![2., 1., 4., f64::NAN, 2., 4.],
            vec![1., 1., 1., 1., 1., 1.],
            vec![0., 0., 0., 0., 2., 0.],
            vec![2., f64::NAN, f64::INFINITY, 2., 1., 2.],
            "missing",
        )
        .unwrap();
        assert_eq!(
            r.validity.unwrap(),
            [true, false, false, false, false, true]
        );
        assert_eq!(r.anomalies, [0., 0., 0., 0., 0., 1.]);
        assert!(r.upper_bound.unwrap()[4].is_nan());
        assert!(DetectionResult::from_bounds(vec![1], vec![], vec![], vec![], vec![], "").is_err());
    }

    #[test]
    fn grafana_milliseconds_survive_conversion_through_epoch_seconds() {
        for ms in 1_736_469_000_000_i64..1_736_469_001_000 {
            let nanos = ms * 1_000_000;
            assert_eq!(epoch_millis(nanos as f64 / 1e9), ms);
        }
    }
}
