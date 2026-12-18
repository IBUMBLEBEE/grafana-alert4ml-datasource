mod adaptive;
mod engine;
mod intervals;
pub use intervals::IntervalMode;

use chrono::{DateTime, Datelike, Timelike};
use perpetual::booster::config::BoosterIO;
use perpetual::{objective::Objective, Matrix, PerpetualBooster};
use rsod_core::types::ForecastDiagnostics;
use rsod_core::ModelStorage;
use rsod_core::{DetectionResult, ErrorKind, ExternalResultExt, RsodError, TimeSeriesInput};
use serde::{Deserialize, Serialize};

// Perpetual takes decimal GB per fit. Its default sizes histograms from host
// memory, even when the backend runs two fits concurrently. This is a booster
// budget, separate from the feature matrices and the process RSS limit.
const BOOSTER_MEMORY_GB: f32 = 0.128;

// Re-export shared column constants from rsod-core
pub use engine::{
    force_link, parse_forecast_hyper_params, ForecastEngine, ForecastHyperParams,
    ForecastTrainingKey,
};
pub use rsod_core::{
    ANOMALY_COL, LOWER_BOUND_COL, PRED_COL, TIMESTAMP_COL, UPPER_BOUND_COL, VALUE_COL,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ForecasterOptions {
    pub model_name: String,
    pub periods: Vec<usize>,
    pub uuid: String,
    /// Budget parameter, controls model step size and complexity
    ///
    /// Based on how PerpetualBooster works (https://perpetual-ml.com/blog/how-perpetual-works):
    /// - Step size calculation formula: alpha = 10^(-budget)
    /// - Larger budget means smaller step size, model training is more conservative, may underfit
    /// - Smaller budget means larger step size, model training is more aggressive, may overfit
    /// - Default value: 1.0 (corresponding to step size 0.1)
    /// - Recommended range: 0.3 - 3.0
    ///
    /// PerpetualBooster uses two control mechanisms:
    /// 1. Step size control: Controls step size at each step through budget parameter
    /// 2. Generalization control: Automatically validates at node splitting to prevent overfitting
    pub budget: Option<f32>,
    /// Number of threads
    pub num_threads: Option<usize>,
    /// Number of lag features (for time series forecasting)
    pub n_lags: Option<usize>,
    /// Standard deviation multiplier for calculating confidence intervals (default 2.0, corresponding to 95% confidence interval)
    pub std_dev_multiplier: Option<f64>,
    /// Whether to allow lower bound of confidence interval to be negative (default false)
    pub allow_negative_bounds: Option<bool>,
    /// Maximum number of bins for feature discretization (default 255)
    pub max_bin: Option<u16>,
    /// Hard limit on total boosting rounds
    pub iteration_limit: Option<usize>,
    /// Max training time in seconds
    pub timeout: Option<f32>,
    /// Early stopping rounds
    pub stopping_rounds: Option<usize>,
    /// Random seed for reproducibility (default 0)
    pub seed: Option<u64>,
    /// Logging frequency, 0 disables logging (default 0)
    pub log_iterations: Option<usize>,
}

impl Default for ForecasterOptions {
    fn default() -> Self {
        Self {
            model_name: "default".to_string(),
            periods: vec![],
            uuid: String::new(),
            // budget = 1.0 corresponds to step size alpha = 10^(-1) = 0.1
            // This is a balanced choice, suitable for most time series forecasting tasks
            budget: Some(1.0),
            num_threads: Some(1),
            n_lags: Some(5),
            std_dev_multiplier: Some(2.0),
            allow_negative_bounds: Some(false),
            max_bin: Some(255),
            iteration_limit: None,
            timeout: None,
            stopping_rounds: None,
            seed: Some(0),
            log_iterations: Some(0),
        }
    }
}

fn load_model_from_db(
    storage: &dyn ModelStorage,
    uuid: &str,
    fingerprint: &blake3::Hash,
) -> rsod_core::Result<PerpetualBooster> {
    let bytes = storage
        .load(uuid)?
        .ok_or_else(|| RsodError::ModelNotFound(uuid.to_owned()))?;
    let payload = bytes
        .strip_prefix(fingerprint.as_bytes().as_slice())
        .ok_or_else(|| RsodError::ModelNotFound(uuid.to_owned()))?;
    let json = std::str::from_utf8(payload).classify(ErrorKind::Model, "decode forecast model")?;
    PerpetualBooster::from_json(json).classify(ErrorKind::Model, "load forecast model")
}

// The most granular calendar feature is the UTC hour. Keep the original
// timestamp on each row and reuse only the calendar columns within that hour.
fn calendar_hour(timestamp: f64) -> i64 {
    let millis = if timestamp < 1e12 {
        (timestamp * 1000.0) as i64
    } else {
        timestamp as i64
    };
    millis.div_euclid(3_600_000)
}

fn calendar_features(hour_key: i64) -> [f64; 14] {
    let Some(dt) = DateTime::from_timestamp(hour_key * 3600, 0) else {
        return [0.; 14];
    };
    let hour = dt.hour() as f64;
    let weekday = dt.weekday().num_days_from_monday() as f64;
    let day = dt.day0() as f64;
    let month = dt.month0() as f64;
    let angle = |value: f64, period: f64| value * 2.0 * std::f64::consts::PI / period;
    let h = angle(hour, 24.);
    let w = angle(weekday, 7.);
    let m = angle(month, 12.);
    let d = angle(day, 31.);
    [
        hour / 23.,
        weekday / 6.,
        day / 30.,
        month / 11.,
        (dt.month0() / 3) as f64 / 3.,
        if weekday >= 5. { 1. } else { 0. },
        h.sin(),
        h.cos(),
        w.sin(),
        w.cos(),
        m.sin(),
        m.cos(),
        d.sin(),
        d.cos(),
    ]
}

/// Build column-major training and scoring matrices in timestamp order.
/// A row can see calendar information for its own timestamp, but only
/// observations strictly before it. Carry history into the scoring window.
fn extract_features(
    history: TimeSeriesInput<'_>,
    current: TimeSeriesInput<'_>,
    periods: &[usize],
    n_lags: usize,
    step_ms: Option<i64>,
) -> (Vec<f64>, Vec<f64>, usize) {
    let width = 19 + periods.len() + n_lags;
    let mut train = vec![f64::NAN; history.len() * width];
    let mut score = vec![f64::NAN; current.len() * width];
    let values = [history.values, current.values].concat();
    let mut ewm = f64::NAN;
    let mut last_hour = None;
    let mut calendar = [0.; 14];
    for (i, &time) in history
        .timestamps
        .iter()
        .chain(current.timestamps)
        .enumerate()
    {
        let (matrix, row, rows) = if i < history.len() {
            (&mut train, i, history.len())
        } else {
            (&mut score, i - history.len(), current.len())
        };
        let mut set = |col: usize, value: f64| {
            if value.is_finite() {
                matrix[col * rows + row] = value;
            }
        };
        let hour = calendar_hour(time);
        if last_hour != Some(hour) {
            calendar = calendar_features(hour);
            last_hour = Some(hour);
        }
        for (col, feature) in calendar.into_iter().enumerate() {
            set(col, feature);
        }
        if i == 0 {
            continue;
        }
        let recent = &values[i.saturating_sub(5)..i];
        let mean = recent.iter().sum::<f64>() / recent.len() as f64;
        let variance = recent.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / recent.len() as f64;
        set(14, mean);
        set(15, variance.sqrt());
        set(16, recent.iter().copied().fold(f64::INFINITY, f64::min));
        set(17, recent.iter().copied().fold(f64::NEG_INFINITY, f64::max));
        let previous = values[i - 1];
        ewm = if ewm.is_finite() {
            0.3 * previous + 0.7 * ewm
        } else {
            previous
        };
        set(18, ewm);
        for lag in 1..=n_lags.min(i) {
            set(19 + periods.len() + lag - 1, values[i - lag]);
        }
    }
    if !periods.is_empty() {
        let times = [history.timestamps, current.timestamps].concat();
        for (col, &lag) in periods.iter().enumerate() {
            for (i, previous) in lag_pairs(&times, lag, step_ms) {
                let x = values[previous];
                if !x.is_finite() {
                    continue;
                }
                if i < history.len() {
                    train[(19 + col) * history.len() + i] = x;
                } else {
                    score[(19 + col) * current.len() + (i - history.len())] = x;
                }
            }
        }
    }
    (train, score, width)
}

/// Convenience function for training and prediction
///
/// # Arguments
/// * `data` - Current data, used to determine prediction length (predict data.len() future values)
/// * `history_data` - Historical data, used to train the model
/// * `options` - Forecaster configuration options
///
/// # Returns
/// DetectionResult containing timestamps, predicted values, anomaly flags, and bounds.
pub fn forecast(
    data: TimeSeriesInput<'_>,
    history_data: TimeSeriesInput<'_>,
    options: &ForecasterOptions,
) -> rsod_core::Result<DetectionResult> {
    forecast_with_storage(data, history_data, options, None)
}

/// Persist only when the caller has explicitly supplied an instance store.
pub fn forecast_with_storage(
    data: TimeSeriesInput<'_>,
    history_data: TimeSeriesInput<'_>,
    options: &ForecasterOptions,
    storage: Option<&dyn ModelStorage>,
) -> rsod_core::Result<DetectionResult> {
    forecast_impl(
        data,
        history_data,
        options,
        storage,
        IntervalMode::Standard,
        false,
        None,
    )
}

// Calibrate against a chronological holdout of the available history at each
// model anchor. Neither fit is allowed to see labels from the evaluation block.
fn forecast_impl(
    data: TimeSeriesInput<'_>,
    history_data: TimeSeriesInput<'_>,
    options: &ForecasterOptions,
    storage: Option<&dyn ModelStorage>,
    mode: IntervalMode,
    detect_patterns: bool,
    step_ms: Option<i64>,
) -> rsod_core::Result<DetectionResult> {
    let storage = storage.filter(|_| !options.uuid.is_empty());
    let n_lags = options.n_lags.unwrap_or(24);
    let std_dev_multiplier = options.std_dev_multiplier.unwrap_or(2.0);
    let allow_negative_bounds = options.allow_negative_bounds.unwrap_or(false);

    if history_data.len() != history_data.values.len() || data.len() != data.values.len() {
        return Err(RsodError::Validation(
            "forecast timestamp/value length mismatch",
        ));
    }
    if options.periods.contains(&0) {
        return Err(RsodError::Validation(
            "forecast periods must span at least one sample",
        ));
    }
    if data.is_empty() {
        return Err(RsodError::EmptyData);
    }
    if history_data
        .timestamps
        .iter()
        .chain(data.timestamps)
        .try_fold(f64::NEG_INFINITY, |prev, &t| {
            (t.is_finite() && t > prev).then_some(t)
        })
        .is_none()
    {
        return Err(RsodError::Validation(
            "forecast history and observations must be strictly increasing",
        ));
    }
    // Bound user-controlled lag and period expansion before allocating
    // the two dense matrices. The booster uses additional working memory.
    const MATRIX_BYTES: usize = 256 * 1024 * 1024;
    let columns = 19usize
        .saturating_add(options.periods.len())
        .saturating_add(n_lags);
    let rows = history_data.len().saturating_add(data.len());
    if rows.saturating_mul(columns) > MATRIX_BYTES / size_of::<f64>() {
        return Err(RsodError::BudgetExceeded(
            "forecast matrices exceed 256 MiB".into(),
        ));
    }
    let usable = history_data.values.iter().filter(|v| v.is_finite()).count();
    let mut stats = ForecastDiagnostics {
        history_points: history_data.len(),
        usable_history: usable,
        period_pairs: options
            .periods
            .iter()
            .map(|&lag| (lag, training_pairs(history_data, lag, step_ms)))
            .collect(),
        n_lags,
        interval_mode: mode.name().into(),
        calibration_enabled: mode.needs_holdout(),
        ..Default::default()
    };
    let attach = |mut result: DetectionResult, stats: ForecastDiagnostics| {
        if let Some(info) = &mut result.diagnostics {
            info.forecast = Some(stats);
        }
        Ok(result)
    };
    let mut mode = mode;
    let mut pattern_step = None;
    if mode == IntervalMode::Adaptive {
        let step = step_ms.filter(|s| *s > 0).ok_or(RsodError::Validation(
            "adaptive counts need a detection interval",
        ))?;
        if usable < adaptive::MIN_HISTORY {
            return attach(
                DetectionResult::warming_up(
                    data,
                    "Adaptive counts need at least 21 finite history points",
                )?,
                stats,
            );
        }
        if !adaptive::dense(history_data.values, usable) {
            mode = IntervalMode::Dynamic;
            stats.calibration_enabled = false;
            stats.adaptive_path = Some("sparse counts, dynamic interval".into());
        } else {
            pattern_step = detect_patterns.then_some(step);
            stats.patterns_enabled = detect_patterns;
            if usable < 200 {
                stats.calibration_enabled = false;
                stats.adaptive_path = Some("short history, previous value".into());
                let mut result = adaptive::persistence(history_data, data, step)?;
                if detect_patterns {
                    stats.latest_pattern =
                        adaptive::apply_patterns(history_data, &mut result, step, false);
                }
                return attach(result, stats);
            }
            stats.adaptive_path = Some("separate residual tails".into());
        }
    }
    if usable < n_lags.max(2) {
        return attach(
            DetectionResult::warming_up(
                data,
                "Not enough finite training observations for Forecast",
            )?,
            stats,
        );
    }
    if !matches!(mode, IntervalMode::Dynamic | IntervalMode::Adaptive)
        && (!std_dev_multiplier.is_finite() || std_dev_multiplier <= 0.)
    {
        return Err(RsodError::Validation(
            "Forecast standard deviation multiplier must be positive",
        ));
    }
    let mut holdout = if mode.needs_holdout() {
        let errors = holdout_residuals(history_data, options, storage, &mut stats, step_ms)?;
        if errors.len() < MIN_CALIBRATION {
            let cold = DetectionResult::warming_up(
                data,
                "Forecast calibration needs at least 100 training and 100 held-out observations",
            )?;
            return attach(cold, stats);
        }
        errors
    } else {
        Vec::new()
    };
    let prediction = predict(
        data,
        history_data,
        options,
        storage,
        mode != IntervalMode::Holdout,
        step_ms,
    )?;
    let interval = intervals::Interval::fit(
        mode,
        &prediction.training_residuals,
        &mut holdout,
        std_dev_multiplier,
        allow_negative_bounds,
    )?;
    stats.interval_sigma = Some(interval.sigma);
    let (lower, upper) = prediction
        .values
        .iter()
        .map(|&p| interval.bounds(p))
        .unzip();
    let mut result = DetectionResult::from_bounds(
        data.timestamps
            .iter()
            .copied()
            .map(rsod_core::types::epoch_millis)
            .collect(),
        data.values.to_vec(),
        prediction.values,
        lower,
        upper,
        "Forecast prediction or interval unavailable",
    )?;
    if let Some(step) = pattern_step {
        stats.latest_pattern = adaptive::apply_patterns(history_data, &mut result, step, true);
    }
    attach(result, stats)
}

// Grafana periods represent durations. Use a monotone cursor so a missing
// row cannot shift every later seasonal feature. Standalone callers without
// a sampling interval continue to express periods in rows.
fn lag_pairs(
    times: &[f64],
    lag: usize,
    step_ms: Option<i64>,
) -> impl Iterator<Item = (usize, usize)> + '_ {
    use rsod_core::types::epoch_millis;
    let mut previous = 0;
    let duration = step_ms.and_then(|step| step.checked_mul(i64::try_from(lag).ok()?));
    times.iter().enumerate().filter_map(move |(i, &time)| {
        if step_ms.is_none() {
            return Some((i, i.checked_sub(lag)?));
        }
        let target = epoch_millis(time).checked_sub(duration?)?;
        while previous < i && epoch_millis(times[previous]) < target {
            previous += 1;
        }
        (previous < i && epoch_millis(times[previous]) == target).then_some((i, previous))
    })
}

fn training_pairs(history: TimeSeriesInput<'_>, lag: usize, step_ms: Option<i64>) -> usize {
    lag_pairs(history.timestamps, lag, step_ms)
        .filter(|&(i, j)| history.values[i].is_finite() && history.values[j].is_finite())
        .count()
}

const MIN_CALIBRATION: usize = 100;

fn holdout_residuals(
    history: TimeSeriesInput<'_>,
    options: &ForecasterOptions,
    storage: Option<&dyn ModelStorage>,
    stats: &mut ForecastDiagnostics,
    step_ms: Option<i64>,
) -> rsod_core::Result<Vec<f64>> {
    let n = history.len();
    let holdout = (n / 5).clamp(MIN_CALIBRATION, 2048);
    let cut = n.saturating_sub(holdout);
    let train = TimeSeriesInput::new(&history.timestamps[..cut], &history.values[..cut]);
    let test = TimeSeriesInput::new(&history.timestamps[cut..], &history.values[cut..]);
    if train.values.iter().filter(|v| v.is_finite()).count() < options.n_lags.unwrap_or(24).max(100)
        || test.values.iter().filter(|v| v.is_finite()).count() < MIN_CALIBRATION
    {
        return Ok(Vec::new());
    }
    let mut prefix = options.clone();
    // A separate slot prevents the prefix fit from evicting the full-history fit.
    prefix.uuid.push_str(":calibration");
    let pred = predict(test, train, &prefix, storage, false, step_ms)?.values;
    let mut errors = Vec::new();
    let mut prev_absolute = 0.;
    let mut model_absolute = 0.;
    let mut paired = 0;
    for (i, estimate) in pred.into_iter().enumerate() {
        let error = test.values[i] - estimate;
        if error.is_finite() {
            errors.push(error);
            let naive_error = test.values[i] - history.values[cut + i - 1];
            if naive_error.is_finite() {
                prev_absolute += naive_error.abs();
                model_absolute += error.abs();
                paired += 1;
            }
        }
    }
    stats.calibration_points = errors.len();
    if paired > 0 {
        stats.holdout_mae = Some(model_absolute / paired as f64);
        stats.previous_value_mae = Some(prev_absolute / paired as f64);
    }
    Ok(errors)
}

struct PointForecast {
    values: Vec<f64>,
    training_residuals: Vec<f64>,
}

fn predict(
    data: TimeSeriesInput<'_>,
    history_data: TimeSeriesInput<'_>,
    options: &ForecasterOptions,
    storage: Option<&dyn ModelStorage>,
    collect_residuals: bool,
    step_ms: Option<i64>,
) -> rsod_core::Result<PointForecast> {
    let n_lags = options.n_lags.unwrap_or(24);
    // Check the actual training prefix separately for both fits. A lag
    // observed only in the holdout cannot become a training feature.
    let periods: Vec<_> = options
        .periods
        .iter()
        .copied()
        .filter(|&lag| training_pairs(history_data, lag, step_ms) > 0)
        .collect();
    let model_key = format!("forecast:v3:{n_lags}:{:?}:{}", periods, options.uuid);
    let (mut history_features, data_features, width) =
        extract_features(history_data, data, &periods, n_lags, step_ms);
    // Keep the original time grid for lag features, then omit missing labels
    // from each column of the column-major training matrix.
    let mut history_targets = history_data.values;
    let finite;
    if history_targets.iter().any(|v| !v.is_finite()) {
        let mut row = 0;
        history_features.retain(|_| {
            let keep = history_targets[row % history_targets.len()].is_finite();
            row += 1;
            keep
        });
        finite = history_targets
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .collect::<Vec<_>>();
        history_targets = &finite;
    }
    let matrix = Matrix::new(&data_features, data.len(), width);
    let matrix_history = Matrix::new(&history_features, history_targets.len(), width);

    // One replaceable slot per model. Backfills and different anchors must
    // invalidate the booster even when all query options are unchanged.
    let mut hash = blake3::Hasher::new();
    // Node capacity can affect training. Invalidate older boosters in place.
    hash.update(&BOOSTER_MEMORY_GB.to_le_bytes());
    if let Some(step) = step_ms {
        hash.update(b"timestamp-periods");
        hash.update(&step.to_le_bytes());
    }
    if history_data.len() != history_targets.len() {
        hash.update(b"finite-labels");
    }
    hash.update(bytemuck::cast_slice(history_data.timestamps));
    hash.update(bytemuck::cast_slice(history_data.values));
    let fingerprint = hash.finalize();
    let model = if let Some(model) =
        storage.and_then(|db| load_model_from_db(db, &model_key, &fingerprint).ok())
    {
        MODEL_USAGE.record_reuse();
        model
    } else {
        let budget = options.budget.unwrap_or(1.0);
        let mut model = PerpetualBooster::default()
            .set_objective(Objective::SquaredLoss)
            .set_memory_limit(Some(BOOSTER_MEMORY_GB))
            .set_num_threads(options.num_threads)
            .set_budget(budget)
            .set_max_bin(options.max_bin.unwrap_or(255))
            .set_seed(options.seed.unwrap_or(0))
            .set_log_iterations(options.log_iterations.unwrap_or(0))
            .set_iteration_limit(options.iteration_limit)
            .set_timeout(options.timeout)
            .set_stopping_rounds(options.stopping_rounds);

        model
            .fit(&matrix_history, history_targets, None, None)
            .classify(ErrorKind::Detection, "fit forecast model")?;
        MODEL_USAGE.record_training();
        // After training, save model to database
        if let Some(db) = storage {
            let json = model
                .json_dump()
                .classify(ErrorKind::Model, "serialize forecast model")?;
            db.save(
                &model_key,
                &[fingerprint.as_bytes().as_slice(), json.as_bytes()].concat(),
            )?;
        }
        model
    };
    let training_residuals = if collect_residuals {
        let mut residuals = model.predict(&matrix_history, true);
        for (value, target) in residuals.iter_mut().zip(history_targets) {
            *value = target - *value;
        }
        residuals
    } else {
        Vec::new()
    };
    Ok(PointForecast {
        values: model.predict(&matrix, true),
        training_residuals,
    })
}

/// Completed training runs and successfully reused models.
pub static MODEL_USAGE: std::sync::LazyLock<rsod_core::usage::ModelUsage> =
    std::sync::LazyLock::new(Default::default);

#[cfg(test)]
mod tests {
    use super::*;
    use rsod_core::OwnedTimeSeries;
    use rsod_utils::eval::{self, ForecastMetrics};

    #[test]
    fn calibration_is_causal_and_requires_usable_history() {
        let times: Vec<_> = (0..202).map(|t| t as f64 * 300.).collect();
        let vals: Vec<_> = (0..200).map(|i| (i % 19) as f64).collect();
        let opts = ForecasterOptions {
            periods: vec![12, 200],
            iteration_limit: Some(4),
            ..Default::default()
        };
        let detect = |n, x| {
            forecast_impl(
                TimeSeriesInput::new(&times[200..], &[x, f64::NAN]),
                TimeSeriesInput::new(&times[..n], &vals[..n]),
                &opts,
                None,
                IntervalMode::Calibrated,
                false,
                Some(300000),
            )
            .unwrap()
        };
        let cold = detect(199, 0.);
        assert_eq!(cold.validity.unwrap(), [false, false]);
        assert_eq!(
            cold.diagnostics.unwrap().readiness,
            rsod_core::DetectionReadiness::WarmingUp
        );
        let a = detect(200, 3.);
        let legacy = forecast(
            TimeSeriesInput::new(&times[200..], &[3., f64::NAN]),
            TimeSeriesInput::new(&times[..200], &vals),
            &opts,
        )
        .unwrap();
        assert_eq!(a.values, legacy.values);
        assert!(a.lower_bound.as_ref().unwrap()[0] <= legacy.lower_bound.unwrap()[0]);
        assert!(a.upper_bound.as_ref().unwrap()[0] >= legacy.upper_bound.unwrap()[0]);
        let b = detect(200, 1e6);
        assert_eq!(a.validity.unwrap(), [true, false]);
        assert_eq!(a.values[0], b.values[0]);
        assert_eq!(a.upper_bound.unwrap()[0], b.upper_bound.unwrap()[0]);
        assert_eq!(a.lower_bound.unwrap()[0], b.lower_bound.unwrap()[0]);
        assert_eq!(b.anomalies[0], 1.);
        let stats = a.diagnostics.unwrap().forecast.unwrap();
        assert_eq!(stats.calibration_points, 100);
        assert_eq!(stats.period_pairs, [(12, 188), (200, 0)]);
        assert!(stats.holdout_mae.unwrap().is_finite());
        assert!(stats.previous_value_mae.unwrap().is_finite());
    }

    const CURRENT_FIXTURE: &str = "realAdExchange/p24h7d_anom_curr_exchange2_cpm.csv";
    const HISTORY_FIXTURE: &str = "realAdExchange/p24h7d_clean_hist_exchange2_cpm.csv";

    #[test]
    fn calendar_columns_follow_utc_hours_across_the_history_boundary() {
        const MIDNIGHT: f64 = 1_735_689_600.; // 2025-01-01 UTC
        let history = TimeSeriesInput::new(&[MIDNIGHT - 60., MIDNIGHT], &[3., 4.]);
        let current = TimeSeriesInput::new(&[MIDNIGHT + 60., MIDNIGHT + 3600.], &[5., 6.]);
        let (train, score, _) = extract_features(history, current, &[], 0, None);
        assert_eq!(&train[..2], &[1., 0.]);
        assert_eq!(&train[6..8], &[1., 0.]);
        assert_eq!(&score[..2], &[0., 1. / 23.]);
        for col in 0..14 {
            assert_eq!(train[2 * col + 1], score[2 * col]);
        }
        assert_eq!(score[14 * 2], 3.5);
        assert_eq!(calendar_hour(MIDNIGHT), calendar_hour(MIDNIGHT * 1000.));
        assert_eq!(calendar_hour(-1.), -1);
    }

    #[test]
    fn seasonal_features_match_elapsed_time_across_missing_rows() {
        let history = TimeSeriesInput::new(&[0., 300., 900.], &[10., 20., 40.]);
        assert_eq!(training_pairs(history, 2, Some(300000)), 1);
        assert_eq!(training_pairs(history, 2, Some(60000)), 0);
        let current = TimeSeriesInput::new(&[1200., 1500.], &[50., 60.]);
        let (train, score, _) = extract_features(history, current, &[2], 0, Some(300000));
        assert_eq!(train[19 * 3 + 2], 20.);
        assert!(score[19 * 2].is_nan());
        assert_eq!(score[19 * 2 + 1], 40.);
    }

    #[test]
    fn current_target_cannot_change_its_own_features() {
        let history = TimeSeriesInput::new(&[1., 2., 3.], &[1., 2., 3.]);
        let extract = |values: &[f64]| {
            extract_features(
                history,
                TimeSeriesInput::new(&[4., 5.], values),
                &[1, 3],
                2,
                None,
            )
        };
        let (_, a, width) = extract(&[4., 5.]);
        let (_, b, _) = extract(&[400., 500.]);
        for col in 0..width {
            assert_eq!(a[2 * col].to_bits(), b[2 * col].to_bits());
        }
        assert_eq!(a[14 * 2], 2.);
        assert_eq!(a[19 * 2], 3.);
        assert_eq!(a[20 * 2], 1.);
        assert_ne!(a[19 * 2 + 1], b[19 * 2 + 1]);
    }

    #[test]
    fn invalid_lags_and_large_matrices_fail_before_training() {
        let ts: Vec<_> = (0..6000).map(f64::from).collect();
        let history = TimeSeriesInput::new(&ts, &ts);
        let current = TimeSeriesInput::new(&[6000.], &[1.]);
        let mut options = ForecasterOptions {
            n_lags: Some(6000),
            ..Default::default()
        };
        assert!(matches!(
            forecast(current, history, &options),
            Err(RsodError::BudgetExceeded(_))
        ));
        options.periods = vec![0];
        assert!(matches!(
            forecast(current, history, &options),
            Err(RsodError::Validation(_))
        ));
    }

    #[test]
    fn test_forecast_metrics() {
        let (current_timestamps, current_values, _) = eval::read_testdata_csv(CURRENT_FIXTURE);
        let (history_timestamps, history_values, _) = eval::read_testdata_csv(HISTORY_FIXTURE);

        let owned_current = OwnedTimeSeries {
            timestamps: current_timestamps,
            values: current_values.clone(),
        };
        let owned_history = OwnedTimeSeries {
            timestamps: history_timestamps,
            values: history_values.clone(),
        };

        let options = ForecasterOptions {
            model_name: "test_model".to_string(),
            periods: vec![24, 168],
            uuid: "test_uuid".to_string(),
            budget: Some(0.5),
            num_threads: Some(1),
            n_lags: Some(24),
            std_dev_multiplier: Some(2.0),
            allow_negative_bounds: Some(false),
            max_bin: Some(255),
            iteration_limit: None,
            timeout: None,
            stopping_rounds: None,
            seed: Some(0),
            log_iterations: Some(0),
        };

        let result = forecast(owned_current.as_input(), owned_history.as_input(), &options)
            .expect("forecast should succeed on fixed testdata fixtures");

        assert_eq!(result.timestamps.len(), current_values.len());
        assert_eq!(result.values.len(), current_values.len());
        assert_eq!(result.anomalies.len(), current_values.len());
        assert!(result.upper_bound.is_some());
        assert!(result.lower_bound.is_some());
        assert_eq!(
            result.upper_bound.as_ref().unwrap().len(),
            current_values.len()
        );

        let (baseline_mae, baseline_rmse) = eval::naive_forecast_baseline_metrics(&current_values);
        let metrics = ForecastMetrics::compute(&current_values, &result.values, &history_values);
        println!(
            "forecast — MAE={:.4} RMSE={:.4} MASE={:.4} baseline_mae={:.4} baseline_rmse={:.4}",
            metrics.mae, metrics.rmse, metrics.mase, baseline_mae, baseline_rmse,
        );
        metrics.assert_default(baseline_mae, baseline_rmse);
    }
}
