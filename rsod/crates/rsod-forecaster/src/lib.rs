mod adaptive;
mod conformal;
mod engine;
mod filters;
mod intervals;
mod lags;
mod snapshot;
mod stability;
pub use intervals::IntervalMode;

use chrono::{DateTime, Datelike, Timelike};
use lags::Plan;
use perpetual::{objective::Objective, Matrix, PerpetualBooster};
use rsod_core::types::ForecastDiagnostics;
use rsod_core::ModelStorage;
use rsod_core::{DetectionResult, ErrorKind, ExternalResultExt, RsodError, TimeSeriesInput};
use serde::{Deserialize, Serialize};
use snapshot::{Cache, Calibration, Scorer, Snapshot};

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
    /// Select a causal reference feature on each fit. Keep manual lag columns.
    #[serde(default)]
    pub auto_lags: bool,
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
            auto_lags: false,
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

/// Build only the requested rows, with the preceding observations as context.
/// A row can see calendar information for its own timestamp, but only
/// observations strictly before it. Carry history into the scoring window.
fn features(
    history: TimeSeriesInput<'_>,
    current: TimeSeriesInput<'_>,
    periods: &[usize],
    n_lags: usize,
    step_ms: Option<i64>,
    plan: Plan,
) -> Vec<f64> {
    let width = 19 + periods.len() + n_lags;
    let mut score = Vec::with_capacity(current.len() * (width + plan.extra()));
    score.resize(current.len() * width, f64::NAN);
    let times = [history.timestamps, current.timestamps].concat();
    let grid = step_ms.filter(|_| plan != Plan::Fixed);
    let gap = |i: usize| {
        grid.is_some_and(|step| {
            rsod_core::types::epoch_millis(times[i])
                .checked_sub(rsod_core::types::epoch_millis(times[i - 1]))
                != Some(step)
        })
    };
    let mut start = if grid.is_some() {
        (1..history.len()).rev().find(|&i| gap(i)).unwrap_or(0)
    } else {
        0
    };
    let values = [history.values, current.values].concat();
    let smooth = |ewm: f64, previous: f64| {
        if ewm.is_finite() {
            0.3 * previous + 0.7 * ewm
        } else {
            previous
        }
    };
    let mut interrupted = start > 0;
    let mut ewm = history
        .values
        .iter()
        .take(history.len().saturating_sub(1))
        .skip(start)
        .copied()
        .fold(f64::NAN, smooth);
    let mut last_hour = None;
    let mut calendar = [0.; 14];
    for (row, &time) in current.timestamps.iter().enumerate() {
        let i = history.len() + row;
        let mut set = |col: usize, value: f64| {
            if value.is_finite() {
                score[col * current.len() + row] = value;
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
        if gap(i) {
            interrupted = true;
            start = i;
            ewm = f64::NAN;
            continue;
        }
        let recent = &values[start.max(i.saturating_sub(5))..i];
        let mean = recent.iter().sum::<f64>() / recent.len() as f64;
        let variance = recent.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / recent.len() as f64;
        set(14, mean);
        set(15, variance.sqrt());
        set(16, recent.iter().copied().fold(f64::INFINITY, f64::min));
        set(17, recent.iter().copied().fold(f64::NEG_INFINITY, f64::max));
        ewm = smooth(ewm, values[i - 1]);
        set(18, ewm);
        for lag in 1..=n_lags.min(i - start) {
            set(19 + periods.len() + lag - 1, values[i - lag]);
        }
    }
    // A missing bucket does not shift older lag columns. A short rolling
    // window restarts at a gap, but an exact lag may still be available.
    let exact = if interrupted { n_lags } else { 0 };
    for (col, lag) in periods.iter().copied().chain(1..=exact).enumerate() {
        for (i, previous) in lag_pairs(&times, lag, step_ms) {
            if i >= history.len() && values[previous].is_finite() {
                score[(19 + col) * current.len() + (i - history.len())] = values[previous];
            }
        }
    }
    score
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
    forecast_impl(data, history_data, options, storage, Policy::default())
}

#[derive(Default)]
struct Policy {
    bands: filters::BandOptions,
    mode: IntervalMode,
    coverage: f64,
    patterns: adaptive::PatternOptions,
    step_ms: Option<i64>,
}

// Calibrate against a chronological holdout of the available history at each
// model anchor. Neither fit is allowed to see labels from the evaluation block.
fn forecast_impl(
    data: TimeSeriesInput<'_>,
    history_data: TimeSeriesInput<'_>,
    options: &ForecasterOptions,
    storage: Option<&dyn ModelStorage>,
    policy: Policy,
) -> rsod_core::Result<DetectionResult> {
    let Policy {
        mode,
        bands,
        patterns,
        step_ms,
        ..
    } = policy;
    let storage = storage.filter(|_| !options.uuid.is_empty());
    let n_lags = options.n_lags.unwrap_or(24);
    let mut std_dev_multiplier = options.std_dev_multiplier.unwrap_or(2.0);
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
        .saturating_add(usize::from(options.auto_lags))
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
    if mode == IntervalMode::Conformal {
        if let Some(result) =
            conformal::forecast(history_data, data, options, storage, policy, &mut stats)?
        {
            return attach(result, stats);
        }
        if allow_negative_bounds {
            // Count intervals clamp at zero. Use a signed band when the
            // chronological split has too few samples to calibrate.
            mode = IntervalMode::Standard;
            std_dev_multiplier = 2.;
            stats.interval_mode = mode.name().into();
            stats.calibration_enabled = false;
        } else {
            mode = IntervalMode::Adaptive;
        }
    }
    // Standard and fallback models use all available history. Conformal
    // reports its smaller training subset before the early return above.
    stats.period_pairs = options
        .periods
        .iter()
        .map(|&lag| (lag, training_pairs(history_data, lag, step_ms)))
        .collect();
    let mut stability_step = None;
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
            if stability::continuous(history_data.values, usable) {
                stability_step = Some(step);
                stats.shifts_enabled = patterns.shifts;
                stats.patterns_enabled = patterns.shifts;
                stats.adaptive_path = Some("continuous values, robust interval".into());
            } else {
                stats.adaptive_path = Some("sparse counts, dynamic interval".into());
            }
        } else {
            stability_step = Some(step);
            stats.shifts_enabled = patterns.shifts;
            stats.freezes_enabled = patterns.freezes;
            stats.patterns_enabled = patterns.shifts || patterns.freezes;
            if usable < 200 {
                stats.calibration_enabled = false;
                stats.adaptive_path = Some("short history, previous value".into());
                let mut result = adaptive::persistence(history_data, data, step)?;
                if stats.patterns_enabled {
                    stats.latest_pattern =
                        adaptive::apply_patterns(history_data, &mut result, step, patterns, None);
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
    let periods: Vec<_> = stats
        .period_pairs
        .iter()
        .filter_map(|&(lag, count)| (count > 0).then_some(lag))
        .collect();
    let cut = mode.needs_holdout().then(|| {
        let n = history_data.len();
        n.saturating_sub((n / 5).clamp(MIN_CALIBRATION, 2048))
    });
    let warming_up = || {
        DetectionResult::warming_up(
            data,
            "Forecast calibration needs at least 100 training and 100 held-out observations",
        )
    };
    if let Some(cut) = cut {
        let held = history_data.values[cut..]
            .iter()
            .filter(|v| v.is_finite())
            .count();
        if held < MIN_CALIBRATION || usable - held < n_lags.max(MIN_CALIBRATION) {
            return attach(warming_up()?, stats);
        }
    }
    let fit = get_or_fit(history_data, options, &periods, step_ms, cut, storage)?;
    let mut holdout = Vec::new();
    if mode.needs_holdout() {
        let calibration = fit
            .calibration
            .ok_or(RsodError::Validation("missing forecast calibration"))?;
        stats.calibration_points = calibration.errors.len();
        stats.holdout_mae = calibration.model_mae;
        stats.previous_value_mae = calibration.previous_mae;
        if stats.calibration_points < MIN_CALIBRATION {
            return attach(warming_up()?, stats);
        }
        holdout = calibration.errors;
    }
    stats.lag_reference = Some(fit.plan.describe());
    let score = fit
        .plan
        .build(history_data, data, &periods, n_lags, step_ms);
    let values = fit.plan.predict(&fit.scorer, &score, data.len());
    let interval = intervals::Interval::fit(
        mode,
        fit.sigma,
        &mut holdout,
        std_dev_multiplier,
        allow_negative_bounds,
    )?;
    stats.interval_sigma = Some(interval.sigma);
    let adaptive_step = stability_step.filter(|_| mode == IntervalMode::Adaptive);
    let seasonal = adaptive_step.map(|step| {
        adaptive::seasonal_levels(history_data, data.timestamps, step, &options.periods)
    });
    let pulse = fit
        .pulse_sigma
        .filter(|_| mode == IntervalMode::Dynamic)
        .map(|sigma| {
            intervals::Interval::fit(
                mode,
                sigma.max(fit.sigma),
                &mut [],
                std_dev_multiplier,
                allow_negative_bounds,
            )
        })
        .transpose()?;
    let (mut lower, mut upper): (Vec<_>, Vec<_>) = values
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            let band = pulse
                .as_ref()
                .filter(|_| score[score.len() - data.len() + i] > 0.)
                .unwrap_or(&interval);
            band.bounds_at(p, seasonal.as_ref().and_then(|levels| levels[i]))
        })
        .unzip();
    let shifts = stability_step.map(|step| {
        let context = stability::Context::new(
            history_data,
            step,
            &periods,
            interval.sigma,
            mode == IntervalMode::Dynamic,
        );
        context.adjust(history_data, data, &values, &mut lower, &mut upper)
    });
    if let Some(step) = adaptive_step {
        bands.widen(data, step, interval.sigma, &values, &mut lower, &mut upper);
    }
    let mut result = DetectionResult::from_bounds(
        data.timestamps
            .iter()
            .copied()
            .map(rsod_core::types::epoch_millis)
            .collect(),
        data.values.to_vec(),
        values,
        lower,
        upper,
        "Forecast prediction or interval unavailable",
    )?;
    if let Some(step) = adaptive_step.filter(|_| stats.patterns_enabled) {
        stats.latest_pattern = adaptive::apply_patterns(
            history_data,
            &mut result,
            step,
            patterns,
            seasonal.as_deref(),
        );
    }
    if let Some(shifts) = shifts.filter(|_| patterns.shifts) {
        for (i, side) in shifts.into_iter().enumerate() {
            if side != 0 && result.validity.as_ref().is_some_and(|v| v[i]) {
                result.anomalies[i] = 1.;
                if i + 1 == data.len() && stats.latest_pattern.is_none() {
                    stats.latest_pattern = Some(
                        if side > 0 {
                            "sustained increase"
                        } else {
                            "sustained decline"
                        }
                        .into(),
                    );
                }
            }
        }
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

// A snapshot contains everything needed to score any current window at this
// anchor. Serialize concurrent misses only within the same instance and slot.
fn get_or_fit(
    history: TimeSeriesInput<'_>,
    options: &ForecasterOptions,
    periods: &[usize],
    step_ms: Option<i64>,
    cut: Option<usize>,
    storage: Option<&dyn ModelStorage>,
) -> rsod_core::Result<Snapshot> {
    let n_lags = options.n_lags.unwrap_or(24);
    let width = 19 + periods.len() + n_lags;
    let cache = storage.map(|db| Cache::new(db, options, periods, history, step_ms));
    let _guard = cache
        .as_ref()
        .map(|c| c.lock.lock().unwrap_or_else(|e| e.into_inner()));
    let cached = match cache.as_ref().and_then(|c| c.load(width)) {
        Some(fit) if cut.is_none() || fit.calibration.is_some() => {
            MODEL_USAGE.record_batch(0, 1 + usize::from(cut.is_some()));
            return Ok(fit);
        }
        Some(fit) => {
            MODEL_USAGE.record_reuse();
            Some(fit)
        }
        None => None,
    };
    let select = |h, active: &[usize]| {
        if options.auto_lags {
            Plan::select(h, active, step_ms)
        } else {
            Plan::Fixed
        }
    };
    let plan = cached
        .as_ref()
        .map(|fit| fit.plan)
        .unwrap_or_else(|| select(history, periods));
    let width = width + plan.extra();
    let empty = TimeSeriesInput::new(&[], &[]);
    let mut training = None;
    let mut calibration = None;
    if let Some(cut) = cut {
        let prefix = TimeSeriesInput::new(&history.timestamps[..cut], &history.values[..cut]);
        let test = TimeSeriesInput::new(&history.timestamps[cut..], &history.values[cut..]);
        // A period first observed in the holdout cannot enter the prefix fit.
        let active: Vec<_> = periods
            .iter()
            .copied()
            .filter(|&lag| training_pairs(prefix, lag, step_ms) > 0)
            .collect();
        let prefix_plan = select(prefix, &active);
        let mut train = prefix_plan.build(empty, prefix, &active, n_lags, step_ms);
        let (scorer, _, _) = fit_scorer(&mut train, prefix, options, false, prefix_plan)?;
        let held = prefix_plan.build(prefix, test, &active, n_lags, step_ms);
        let pred = prefix_plan.predict(&scorer, &held, test.len());
        calibration = Some(calibrate(history, test, cut, pred));
        // All features are causal. Reuse both blocks when no missing label
        // was removed and both fits use exactly the same seasonal columns.
        if cached.is_none()
            && prefix_plan == plan
            && active == periods
            && train.len() == cut * width
        {
            train.reserve_exact(test.len() * width);
            train.resize(history.len() * width, f64::NAN);
            // Grow columns from the end so no unread prefix is overwritten.
            for col in (0..width).rev() {
                let start = col * history.len();
                train.copy_within(col * cut..(col + 1) * cut, start);
                train[start + cut..start + history.len()]
                    .copy_from_slice(&held[col * test.len()..(col + 1) * test.len()]);
            }
            training = Some(train);
        }
    }
    let fit = if let Some(mut fit) = cached {
        fit.calibration = calibration;
        fit
    } else {
        let mut train =
            training.unwrap_or_else(|| plan.build(empty, history, periods, n_lags, step_ms));
        let (scorer, sigma, pulse_sigma) = fit_scorer(&mut train, history, options, true, plan)?;
        Snapshot {
            plan,
            pulse_sigma,
            scorer,
            sigma,
            calibration,
        }
    };
    if let Some(cache) = &cache {
        cache.save(&fit)?;
    }
    Ok(fit)
}

fn calibrate(
    history: TimeSeriesInput<'_>,
    test: TimeSeriesInput<'_>,
    cut: usize,
    pred: Vec<f64>,
) -> Calibration {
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
    Calibration {
        errors,
        model_mae: (paired > 0).then(|| model_absolute / paired as f64),
        previous_mae: (paired > 0).then(|| prev_absolute / paired as f64),
    }
}

// Perpetual 2.6 reserves a histogram arena up front. A smaller arena is
// equivalent only if no split was capped. The arena uses at most 70% of
// the safe limit; leave additional headroom for data and hash table overhead.
fn may_be_truncated(model: &PerpetualBooster, limit: f32) -> bool {
    let mut bytes = 0;
    for tree in &model.trees {
        if tree.stopper == perpetual::tree::TreeStopper::MaxNodes {
            return true;
        }
        bytes += tree.nodes.capacity() * 2 * size_of::<perpetual::node::Node>();
    }
    bytes as f32 >= limit * 1e9 * 0.20
}

fn fit_scorer(
    history_features: &mut Vec<f64>,
    history_data: TimeSeriesInput<'_>,
    options: &ForecasterOptions,
    collect_sigma: bool,
    plan: Plan,
) -> rsod_core::Result<(Scorer, f64, Option<f64>)> {
    let width = history_features.len() / history_data.len();
    // Keep the original time grid for lag features, then omit missing labels
    // from each column of the column-major training matrix.
    let mut history_targets = history_data.values;
    let deviations;
    if plan.lag().is_some() {
        let offset = &history_features[history_features.len() - history_targets.len()..];
        deviations = history_targets
            .iter()
            .zip(offset)
            .map(|(v, b)| v - b)
            .collect::<Vec<_>>();
        history_targets = &deviations;
    }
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
    let matrix_history = Matrix::new(history_features, history_targets.len(), width);
    let train = |limit| -> rsod_core::Result<PerpetualBooster> {
        let budget = options.budget.unwrap_or(1.0);
        let mut model = PerpetualBooster::default()
            .set_objective(Objective::SquaredLoss)
            .set_memory_limit(Some(limit))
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
        Ok(model)
    };
    let limit = match history_targets.len() {
        _ if options.timeout.is_some()
            || options.iteration_limit.unwrap_or(1000) > 1000
            || width > 32
            || options.max_bin.unwrap_or(255) > 255 =>
        {
            BOOSTER_MEMORY_GB
        }
        0..=512 => 0.064,
        513..=1024 => 0.090,
        _ => BOOSTER_MEMORY_GB,
    };
    let mut model = train(limit)?;
    if limit < BOOSTER_MEMORY_GB && may_be_truncated(&model, limit) {
        drop(model);
        model = train(BOOSTER_MEMORY_GB)?;
    }
    let scorer = Scorer::from_model(&model, width)?;
    drop(model);
    let mut pulse_sigma = None;
    let sigma = if collect_sigma {
        let mut residuals = scorer.predict(&matrix_history);
        for (value, target) in residuals.iter_mut().zip(history_targets) {
            *value = target - *value;
        }
        if matches!(plan, Plan::Phase(_)) {
            let offsets = &history_features[history_features.len() - residuals.len()..];
            pulse_sigma = intervals::pulse_sigma(offsets, &residuals);
        }
        intervals::residual_sigma(&residuals)?
    } else {
        0.
    };
    Ok((scorer, sigma, pulse_sigma))
}

/// Completed training runs (including any full-budget retry) and fits
/// reused from storage. A reused calibration summary saves one prefix fit.
pub static MODEL_USAGE: std::sync::LazyLock<rsod_core::usage::ModelUsage> =
    std::sync::LazyLock::new(Default::default);

#[cfg(test)]
mod tests {
    use super::*;
    use rsod_core::OwnedTimeSeries;
    use rsod_utils::eval::{self, ForecastMetrics};

    #[test]
    fn auto_selection_for_calibration_cannot_see_the_holdout() {
        let t: Vec<_> = (0..500).map(|i| i as f64 * 60.).collect();
        let x: Vec<_> = (0..500)
            .map(|i| {
                if i < 400 {
                    100. + (i % 9) as f64 + (i % 7) as f64 * 0.01
                } else {
                    100. + (i - 400) as f64 * 20.
                }
            })
            .collect();
        let prefix = TimeSeriesInput::new(&t[..400], &x[..400]);
        let held = TimeSeriesInput::new(&t[400..], &x[400..]);
        let full = TimeSeriesInput::new(&t, &x);
        let opts = ForecasterOptions {
            auto_lags: true,
            iteration_limit: Some(3),
            ..Default::default()
        };
        let step = Some(60_000);
        let first = get_or_fit(prefix, &opts, &[], step, None, None).unwrap();
        let both = get_or_fit(full, &opts, &[], step, Some(400), None).unwrap();
        // The two periodic terms repeat together every 63 samples.
        assert_eq!(first.plan, Plan::Phase(63));
        assert_ne!(both.plan, first.plan);
        let features = first.plan.build(prefix, held, &[], 5, step);
        let predicted = first.plan.predict(&first.scorer, &features, held.len());
        let expected = calibrate(full, held, 400, predicted);
        assert_eq!(both.calibration.unwrap().errors, expected.errors);
    }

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
                Policy {
                    mode: IntervalMode::Calibrated,
                    step_ms: Some(300000),
                    ..Default::default()
                },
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
        let train = features(
            TimeSeriesInput::new(&[], &[]),
            history,
            &[],
            0,
            None,
            Plan::Fixed,
        );
        let score = features(history, current, &[], 0, None, Plan::Fixed);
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
        let train = features(
            TimeSeriesInput::new(&[], &[]),
            history,
            &[2],
            0,
            Some(300000),
            Plan::Fixed,
        );
        let score = features(history, current, &[2], 0, Some(300000), Plan::Fixed);
        assert_eq!(train[19 * 3 + 2], 20.);
        assert!(score[19 * 2].is_nan());
        assert_eq!(score[19 * 2 + 1], 40.);
    }

    #[test]
    fn current_target_cannot_change_its_own_features() {
        let history = TimeSeriesInput::new(&[1., 2., 3.], &[1., 2., 3.]);
        let extract = |values: &[f64]| {
            features(
                history,
                TimeSeriesInput::new(&[4., 5.], values),
                &[1, 3],
                2,
                None,
                Plan::Fixed,
            )
        };
        let a = extract(&[4., 5.]);
        let b = extract(&[400., 500.]);
        for col in 0..a.len() / 2 {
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
            auto_lags: false,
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
