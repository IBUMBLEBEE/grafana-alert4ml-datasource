mod engine;

use chrono::{DateTime, Datelike, Timelike};
use perpetual::booster::config::BoosterIO;
use perpetual::{objective::Objective, Matrix, PerpetualBooster};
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

/// Extract time features from timestamp
///
/// # Arguments
/// * `timestamp` - Timestamp (seconds or milliseconds, auto-detected)
///
/// # Returns
/// Time feature vector, containing:
/// - Normalized hour (0-1)
/// - Normalized weekday (0-1)
/// - Normalized day of month (0-1)
/// - Normalized month (0-1)
/// - Periodic encoding of hour (sin, cos)
/// - Periodic encoding of weekday (sin, cos)
fn extract_time_features(timestamp: f64) -> Vec<f64> {
    // Auto-detect whether timestamp is in seconds or milliseconds
    let timestamp_millis = if timestamp < 1e12 {
        (timestamp * 1000.0) as i64
    } else {
        timestamp as i64
    };

    let mut features = Vec::with_capacity(14);

    if let Some(dt) = DateTime::from_timestamp_millis(timestamp_millis) {
        let hour = dt.hour() as f64;
        let day_of_week = dt.weekday().num_days_from_monday() as f64;
        let day_of_month = dt.day() as f64;
        let month = dt.month() as f64;
        // Quarter: 1-4 derived from month
        let quarter = ((dt.month() - 1) / 3 + 1) as f64;
        // Weekend indicator: Saturday(5) or Sunday(6) -> 1.0, otherwise 0.0
        let is_weekend = if dt.weekday().num_days_from_monday() >= 5 {
            1.0
        } else {
            0.0
        };

        // Linear normalized features [0, 1]
        let hour_norm = (hour / 23.0).clamp(0.0, 1.0);
        let day_of_week_norm = (day_of_week / 6.0).clamp(0.0, 1.0);
        let day_of_month_norm = ((day_of_month - 1.0) / 30.0).clamp(0.0, 1.0);
        let month_norm = ((month - 1.0) / 11.0).clamp(0.0, 1.0);
        let quarter_norm = ((quarter - 1.0) / 3.0).clamp(0.0, 1.0);

        features.push(hour_norm);
        features.push(day_of_week_norm);
        features.push(day_of_month_norm);
        features.push(month_norm);
        features.push(quarter_norm); // Quarter (0-1)
        features.push(is_weekend); // Weekend indicator (0 or 1)

        // Periodic features (sine/cosine encoding for cyclic calendar variables)
        let hour_rad = hour * 2.0 * std::f64::consts::PI / 24.0;
        features.push(hour_rad.sin());
        features.push(hour_rad.cos());

        let week_rad = day_of_week * 2.0 * std::f64::consts::PI / 7.0;
        features.push(week_rad.sin());
        features.push(week_rad.cos());

        // Periodic encoding for month (captures annual seasonality)
        let month_rad = (month - 1.0) * 2.0 * std::f64::consts::PI / 12.0;
        features.push(month_rad.sin());
        features.push(month_rad.cos());

        // Periodic encoding for day-of-month (captures monthly sub-patterns)
        let dom_rad = (day_of_month - 1.0) * 2.0 * std::f64::consts::PI / 31.0;
        features.push(dom_rad.sin());
        features.push(dom_rad.cos());
    } else {
        // If timestamp is invalid, fill with zeros
        features.resize(14, 0.0);
    }

    features
}

/// Build column-major training and scoring matrices in timestamp order.
/// A row can see calendar information for its own timestamp, but only
/// observations strictly before it. Carry history into the scoring window.
fn extract_features(
    history: TimeSeriesInput<'_>,
    current: TimeSeriesInput<'_>,
    periods: &[usize],
    n_lags: usize,
) -> (Vec<f64>, Vec<f64>, usize) {
    let width = 19 + periods.len() + n_lags;
    let mut train = vec![f64::NAN; history.len() * width];
    let mut score = vec![f64::NAN; current.len() * width];
    let values = [history.values, current.values].concat();
    let mut ewm = f64::NAN;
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
        let mut set = |col: usize, value: f64| matrix[col * rows + row] = value;
        for (col, feature) in extract_time_features(time).into_iter().enumerate() {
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
        for (col, lag) in periods.iter().copied().chain(1..=n_lags).enumerate() {
            if let Some(index) = i.checked_sub(lag) {
                set(19 + col, values[index]);
            }
        }
    }
    (train, score, width)
}

/// Calculate residual standard deviation
fn calculate_residual_std(targets: &[f64], predictions: &[f64]) -> f64 {
    if targets.len() != predictions.len() || targets.is_empty() {
        return 0.0;
    }

    let residuals: Vec<f64> = targets
        .iter()
        .zip(predictions.iter())
        .map(|(y_true, y_pred)| y_true - y_pred)
        .collect();

    let residual_mean = residuals.iter().sum::<f64>() / residuals.len() as f64;
    let residual_variance = residuals
        .iter()
        .map(|r| (r - residual_mean).powi(2))
        .sum::<f64>()
        / (residuals.len() - 1) as f64; // Sample standard deviation

    residual_variance.sqrt().max(0.0)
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
    if history_data.len() < n_lags.max(2) {
        return Err(RsodError::InsufficientData {
            need: n_lags.max(2),
            got: history_data.len(),
        });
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
    let model_key = format!(
        "forecast:v3:{n_lags}:{:?}:{}",
        options.periods, options.uuid
    );
    let (history_features, data_features, width) =
        extract_features(history_data, data, &options.periods, n_lags);
    let history_targets = history_data.values;
    let matrix = Matrix::new(&data_features, data.len(), width);
    let matrix_history = Matrix::new(&history_features, history_data.len(), width);

    // One replaceable slot per model. Backfills and different anchors must
    // invalidate the booster even when all query options are unchanged.
    let mut hash = blake3::Hasher::new();
    // Node capacity can affect training. Invalidate older boosters in place.
    hash.update(&BOOSTER_MEMORY_GB.to_le_bytes());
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
    // Residual std must be computed on the training set (history), not on the
    // current evaluation window — using current-data residuals would be data leakage.
    let history_pred = model.predict(&matrix_history, true);
    let residual_std = calculate_residual_std(history_targets, &history_pred);
    let pred = model.predict(&matrix, true);

    Ok(compute_anomaly(
        data.timestamps,
        data.values,
        &pred,
        residual_std,
        std_dev_multiplier,
        allow_negative_bounds,
    ))
}

fn compute_anomaly(
    timestamps: &[f64],
    values: &[f64],
    pred: &[f64],
    residual_std: f64,
    std_dev_multiplier: f64,
    allow_negative_bounds: bool,
) -> DetectionResult {
    let n = timestamps.len();
    let margin = std_dev_multiplier * residual_std;

    let mut result_timestamps = Vec::with_capacity(n);
    let mut result_values = Vec::with_capacity(n);
    let mut anomalies = Vec::with_capacity(n);
    let mut upper = Vec::with_capacity(n);
    let mut lower = Vec::with_capacity(n);

    for i in 0..n {
        result_timestamps.push(rsod_core::types::epoch_millis(timestamps[i]));
        result_values.push(pred[i]);

        let ub = pred[i] + margin;
        let lb = if allow_negative_bounds {
            pred[i] - margin
        } else {
            (pred[i] - margin).max(0.0)
        };
        upper.push(ub);
        lower.push(lb);

        anomalies.push(
            if values[i].is_finite() && (values[i] < lb || values[i] > ub) {
                1.0
            } else {
                0.0
            },
        );
    }

    DetectionResult {
        timestamps: result_timestamps,
        values: result_values,
        observed_values: values.to_vec(),
        anomalies,
        scores: None,
        validity: None,
        diagnostics: None,
        upper_bound: Some(upper),
        lower_bound: Some(lower),
    }
}

/// Completed training runs and successfully reused models.
pub static MODEL_USAGE: std::sync::LazyLock<rsod_core::usage::ModelUsage> =
    std::sync::LazyLock::new(Default::default);

#[cfg(test)]
mod tests {
    use super::*;
    use rsod_core::OwnedTimeSeries;
    use rsod_utils::eval::{self, ForecastMetrics};

    const CURRENT_FIXTURE: &str = "realAdExchange/p24h7d_anom_curr_exchange2_cpm.csv";
    const HISTORY_FIXTURE: &str = "realAdExchange/p24h7d_clean_hist_exchange2_cpm.csv";

    #[test]
    fn current_target_cannot_change_its_own_features() {
        let history = TimeSeriesInput::new(&[1., 2., 3.], &[1., 2., 3.]);
        let extract = |values: &[f64]| {
            extract_features(history, TimeSeriesInput::new(&[4., 5.], values), &[1, 3], 2)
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
