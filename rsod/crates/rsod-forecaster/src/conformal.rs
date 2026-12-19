//! Split history in time order. Train once, select on the next block,
//! then calibrate on predictions made before observing each target. Rebuild
//! the small online state by replaying the anchor, including its hidden
//! prefix, so that retries, backfills and parallel queries are independent.
use super::{
    adaptive, get_or_fit, stability, training_pairs, Cache, Calibration, ForecasterOptions, Policy,
    Snapshot, MIN_CALIBRATION, MODEL_USAGE,
};
use rsod_core::{
    types::{epoch_millis, ConformalDiagnostics, ForecastDiagnostics, HorizonDiagnostics},
    DetectionResult, ModelStorage, Result, RsodError, TimeSeriesInput,
};
use serde::{Deserialize, Serialize};

fn radius(mut errors: Vec<f64>, coverage: f64) -> Option<f64> {
    let rank = ((errors.len() + 1) as f64 * coverage).ceil() as usize;
    if rank == 0 || rank > errors.len() {
        return None;
    }
    Some(*errors.select_nth_unstable_by(rank - 1, f64::total_cmp).1)
}

// Two-sided CUSUM on clipped, standardized innovations. A single extreme
// observation cannot trigger a transition. Adapt faster during recovery.
#[derive(Default, Serialize, Deserialize)]
struct Online {
    bias: f64,
    pos: f64,
    neg: f64,
    fast: usize,
    quiet_errors: [f64; 5],
}

// Only absorb numerical noise, including subtraction around zero.
fn tolerance(level: f64) -> f64 {
    64. * f64::EPSILON * level.abs().max(1.)
}

impl Online {
    // With no measurable validation noise, a standardized innovation is
    // undefined. Keep exact predictions after an isolated spike. A run of
    // same-side misses estimates the new offset robustly, without allowing
    // one extreme sample to set the level. Applies only to later forecasts.
    fn learn_quiet(&mut self, error: f64, level: f64) -> bool {
        let errors = &mut self.quiet_errors;
        errors.rotate_left(1);
        errors[4] = if error.abs() <= tolerance(level) {
            0.
        } else {
            error
        };
        if !errors.iter().all(|e| *e > 0.) && !errors.iter().all(|e| *e < 0.) {
            return false;
        }
        errors.sort_unstable_by(f64::total_cmp);
        self.bias += errors[2];
        errors.fill(0.);
        true
    }

    fn learn(&mut self, error: f64, scale: f64, rate: f64) -> bool {
        let z = (error / scale).clamp(-3., 3.);
        self.pos = (self.pos + z - 0.6).max(0.);
        self.neg = (self.neg - z - 0.6).max(0.);
        let change = self.fast == 0 && self.pos.max(self.neg) > 12.;
        self.fast = self.fast.saturating_sub(1);
        if change {
            self.fast = 16;
        }
        if self.fast > 0 {
            self.pos = 0.;
            self.neg = 0.;
        }
        // Stochastic gradient descent on the Huber loss for the intercept.
        self.bias += if self.fast > 0 { 0.35 } else { rate } * z * scale;
        change
    }
}

fn adjacent(t: &[f64], i: usize, step: i64) -> bool {
    i > 0 && epoch_millis(t[i]).checked_sub(epoch_millis(t[i - 1])) == Some(step)
}

#[derive(Clone, Copy, Serialize, Deserialize)]
struct Params {
    scale: f64,
    rate: f64,
    step: i64,
    negative: bool,
}

impl Params {
    fn run(
        self,
        input: TimeSeriesInput,
        mut pred: Vec<f64>,
        online: &mut Online,
        stats: &mut ConformalDiagnostics,
    ) -> Vec<f64> {
        for (i, p) in pred.iter_mut().enumerate() {
            if i > 0 && !adjacent(input.timestamps, i, self.step) {
                *online = Online::default();
            }
            *p += online.bias;
            if !self.negative && p.is_finite() {
                *p = p.max(0.);
            }
            let error = input.values[i] - *p;
            if error.is_finite() {
                let change = if self.scale == 0. {
                    online.learn_quiet(error, *p)
                } else {
                    online.learn(error, self.scale, self.rate)
                };
                stats.drift_events += usize::from(change);
                stats.online_updates += 1;
            } else {
                *online = Online::default();
            }
        }
        stats.drift_active = online.fast > 0;
        pred
    }
}

fn mae(input: TimeSeriesInput, pred: &[f64]) -> f64 {
    let mut n = 0;
    let sum: f64 = input
        .values
        .iter()
        .zip(pred)
        .map(|(x, p)| (x - p).abs())
        .filter(|e| e.is_finite())
        .inspect(|_| n += 1)
        .sum();
    if n == 0 {
        f64::INFINITY
    } else {
        sum / n as f64
    }
}

fn tune(
    fit: &mut Snapshot,
    matrix: &[f64],
    input: TimeSeriesInput,
    step: i64,
    negative: bool,
    stats: &mut ConformalDiagnostics,
) -> Params {
    let n = input.len();
    let x = perpetual::Matrix::new(matrix, n, matrix.len() / n);
    let full = fit.scorer.len();
    let mut params = Params {
        scale: 1.,
        rate: 0.01,
        step,
        negative,
    };
    stats.validation_mae = f64::INFINITY;
    for trees in [full, full / 2, full / 4] {
        if trees == 0 && full != 0 {
            break;
        }
        let base = fit.plan.restore(matrix, fit.scorer.predict_n(&x, trees));
        let loss = mae(input, &base);
        if trees == full {
            stats.baseline_mae = loss;
        }
        let quiet = base
            .iter()
            .zip(input.values)
            .filter(|(_, y)| y.is_finite())
            .all(|(&p, &y)| p.is_finite() && (p - y).abs() <= tolerance(p));
        let scale = if quiet {
            0.
        } else {
            loss.max(f64::MIN_POSITIVE)
        };
        for rate in [0.01, 0.08, 0.25] {
            let candidate = Params {
                scale,
                rate,
                step,
                negative,
            };
            let pred = candidate.run(
                input,
                base.clone(),
                &mut Online::default(),
                &mut Default::default(),
            );
            let loss = mae(input, &pred);
            if loss < stats.validation_mae {
                stats.validation_mae = loss;
                stats.trees = trees;
                stats.learning_rate = rate;
                params = candidate;
            }
        }
        if trees == 0 {
            break;
        }
    }
    fit.scorer.truncate(stats.trees);
    params
}

// For each target, all references are at least k buckets old. Thus
// predictions for every member of a k-window are known before it starts.
fn phases(input: TimeSeriesInput, period: Option<usize>, step: i64) -> Vec<Option<f64>> {
    let mut run = 0;
    input
        .values
        .iter()
        .enumerate()
        .map(|(i, x)| {
            if !adjacent(input.timestamps, i, step) {
                run = 0;
            }
            let phase = period.filter(|&p| p > 0 && run / p >= 3).map(|p| {
                let mut buf = [0.; 7];
                let n = (run / p).min(buf.len());
                for (j, v) in buf[..n].iter_mut().enumerate() {
                    *v = input.values[i - p * (j + 1)];
                }
                buf[..n].sort_unstable_by(f64::total_cmp);
                0.5 * buf[(n - 1) / 2] + 0.5 * buf[n / 2]
            });
            run = if x.is_finite() { run + 1 } else { 0 };
            phase
        })
        .collect()
}

struct Aggregate {
    prediction: f64,
    actual: f64,
    sustained: bool,
}

fn aggregates(
    input: TimeSeriesInput,
    k: usize,
    phases: &[Option<f64>],
    step: i64,
) -> Vec<Option<Aggregate>> {
    let mut run = 0;
    input
        .values
        .iter()
        .enumerate()
        .map(|(i, x)| {
            if !adjacent(input.timestamps, i, step) {
                run = 0;
            }
            run = if x.is_finite() { run + 1 } else { 0 };
            if run < 2 * k {
                return None;
            }
            let start = i + 1 - k;
            let window = &input.values[start..=i];
            let seasonal = phases
                .get(start..=i)
                .filter(|v| v.iter().all(Option::is_some));
            let last_mean = input.values[start - k..start].iter().sum::<f64>() / k as f64;
            let reference = |j: usize| seasonal.and_then(|p| p[j]).unwrap_or(last_mean);
            let prediction = (0..k).map(reference).sum::<f64>() / k as f64;
            let actual = window.iter().sum::<f64>() / k as f64;
            let sign = (actual - prediction).signum();
            let distinct = |j: usize| sign * (window[j] - reference(j)) > 0.15 * reference(j).abs();
            let sustained = distinct(k - 1) && (0..k).filter(|&j| distinct(j)).count() * 4 >= 3 * k;
            (actual - prediction).is_finite().then_some(Aggregate {
                prediction,
                actual,
                sustained,
            })
        })
        .collect()
}

// Store only the immutable state at the UTC boundary. A refresh must never
// advance the state used by another query. Coverage changes reuse the errors.
#[derive(Serialize, Deserialize)]
struct Anchor {
    fit: Snapshot,
    params: Params,
    online: Online,
    info: ConformalDiagnostics,
    calibration: Calibration,
}

impl Anchor {
    fn valid(&self, width: usize, step: i64, negative: bool) -> bool {
        self.fit.valid(width)
            && self.params.step == step
            && self.params.negative == negative
            && self.params.scale.is_finite()
            && self.params.scale >= 0.
            && self.online.quiet_errors.iter().all(|e| e.is_finite())
            && self.params.rate.is_finite()
            && self.online.bias.is_finite()
            && self.online.pos.is_finite()
            && self.online.neg.is_finite()
            && self.info.trees == self.fit.scorer.len()
            && (MIN_CALIBRATION..=2048).contains(&self.calibration.errors.len())
            && self.calibration.errors.iter().all(|e| e.is_finite())
    }
}

fn split(n: usize) -> (usize, usize) {
    let cut = n.saturating_sub((n / 5).clamp(MIN_CALIBRATION, 2048));
    (cut.saturating_sub((n / 8).clamp(32, 1024)), cut)
}

fn load_or_fit(
    history: TimeSeriesInput,
    options: &ForecasterOptions,
    storage: Option<&dyn ModelStorage>,
    stats: &mut ForecastDiagnostics,
    step: i64,
    mut info: ConformalDiagnostics,
) -> Result<Option<(Anchor, Vec<usize>)>> {
    let n = history.len();
    let step_ms = Some(step);
    let lags = stats.n_lags;
    let (train_end, cut) = split(n);
    let train = TimeSeriesInput::new(
        &history.timestamps[..train_end],
        &history.values[..train_end],
    );
    let validation = TimeSeriesInput::new(
        &history.timestamps[train_end..cut],
        &history.values[train_end..cut],
    );
    let finite = |x: &[f64]| x.iter().filter(|v| v.is_finite()).count();
    info.training_points = finite(train.values);
    info.validation_points = finite(validation.values);
    if info.training_points < MIN_CALIBRATION.max(lags)
        || info.validation_points < 32
        || finite(&history.values[cut..]) < MIN_CALIBRATION
    {
        return Ok(None);
    }
    stats.period_pairs = options
        .periods
        .iter()
        .map(|&lag| (lag, training_pairs(train, lag, step_ms)))
        .collect();
    let periods: Vec<_> = stats
        .period_pairs
        .iter()
        .filter_map(|&(lag, n)| (n > 0).then_some(lag))
        .collect();
    let negative = options.allow_negative_bounds.unwrap_or(false);
    let mut opts = options.clone();
    opts.uuid.push_str(if negative {
        ":conformal-v2-signed"
    } else {
        ":conformal-v2"
    });
    let cache = storage.map(|db| Cache::new(db, &opts, &periods, history, step_ms));
    let _guard = cache
        .as_ref()
        .map(|c| c.lock.lock().unwrap_or_else(|e| e.into_inner()));
    let cached = cache
        .as_ref()
        .and_then(|c| c.read::<Anchor>())
        .filter(|a| a.valid(19 + lags + periods.len(), step, negative));
    let anchor = if let Some(anchor) = cached {
        MODEL_USAGE.record_reuse();
        anchor
    } else {
        let mut fit = get_or_fit(train, options, &periods, step_ms, None, None)?;
        let params = {
            let matrix = fit.plan.build(train, validation, &periods, lags, step_ms);
            tune(&mut fit, &matrix, validation, step, negative, &mut info)
        };
        let prefix = TimeSeriesInput::new(&history.timestamps[..cut], &history.values[..cut]);
        let held = TimeSeriesInput::new(&history.timestamps[cut..], &history.values[cut..]);
        let matrix = fit.plan.build(prefix, held, &periods, lags, step_ms);
        let raw = fit.plan.predict(&fit.scorer, &matrix, held.len());
        let mut online = Online::default();
        let pred = params.run(held, raw, &mut online, &mut Default::default());
        let calibration = super::calibrate(history, held, cut, pred);
        let anchor = Anchor {
            fit,
            params,
            online,
            info,
            calibration,
        };
        if !anchor.valid(19 + lags + periods.len(), step, negative) {
            return Ok(None);
        }
        if let Some(c) = &cache {
            c.save(&anchor)?;
        }
        anchor
    };
    Ok(Some((anchor, periods)))
}

pub(super) fn forecast(
    history: TimeSeriesInput,
    data: TimeSeriesInput,
    options: &ForecasterOptions,
    storage: Option<&dyn ModelStorage>,
    policy: Policy,
    stats: &mut ForecastDiagnostics,
) -> Result<Option<DetectionResult>> {
    let Policy {
        coverage,
        patterns,
        step_ms,
        ..
    } = policy;
    let step = step_ms.filter(|&s| s > 0).ok_or(RsodError::Validation(
        "Conformal needs a detection interval",
    ))?;
    let info = ConformalDiagnostics {
        coverage,
        fallback: true,
        ..Default::default()
    };
    stats.conformal = Some(info.clone());
    let dense = adaptive::dense(history.values, stats.usable_history);
    let small = stability::continuous(history.values, stats.usable_history);
    // Intermittent non-negative counts have a point mass at zero. The
    // absolute-error quantile can be zero even when pulses are expected.
    if !dense && !small && !options.allow_negative_bounds.unwrap_or(false) {
        return Ok(None);
    }
    let n = history.len();
    let negative = options.allow_negative_bounds.unwrap_or(false);
    let Some((anchor, periods)) = load_or_fit(history, options, storage, stats, step, info)? else {
        return Ok(None);
    };
    let Anchor {
        fit,
        params,
        mut online,
        mut info,
        calibration,
    } = anchor;
    info.coverage = coverage;
    let times = [history.timestamps, data.timestamps].concat();
    let values = [history.values, data.values].concat();
    let all = TimeSeriesInput::new(&times, &values);
    if !adjacent(&times, n, step) {
        online = Online::default();
    }
    let point = {
        let matrix = fit
            .plan
            .build(history, data, &periods, stats.n_lags, step_ms);
        let raw = fit.plan.predict(&fit.scorer, &matrix, data.len());
        params.run(data, raw, &mut online, &mut info)
    };
    let count = calibration.errors.len();
    let Some(width) = radius(
        calibration.errors.iter().map(|x| x.abs()).collect(),
        coverage,
    ) else {
        return Ok(None);
    };
    stats.calibration_points = count;
    stats.holdout_mae = calibration.model_mae;
    stats.previous_value_mae = calibration.previous_mae;
    stats.lag_reference = Some(fit.plan.describe());
    stats.shifts_enabled = patterns.shifts;
    stats.freezes_enabled = patterns.freezes && dense;
    stats.patterns_enabled = stats.shifts_enabled || stats.freezes_enabled;
    // Grafana draws operational bounds. Retain the unfiltered conformal
    // radius in diagnostics so coverage can be evaluated independently.
    let counts = dense
        && !negative
        && history.values.iter().filter(|v| v.fract() == 0.).count() * 10
            >= stats.usable_history * 9;
    let margin = if dense || small {
        width.max(3. * fit.sigma)
    } else {
        width
    };
    let mut levels = if dense {
        adaptive::seasonal_levels(history, data.timestamps, step, &options.periods)
    } else {
        vec![None; data.len()]
    };
    // With less than one full cycle there is no phase reference.
    // An outage can drive both the lag features and the short aggregate
    // down. Reuse the robust pre-incident level to recognize recovery.
    if counts && periods.is_empty() {
        for (i, level) in levels.iter_mut().enumerate() {
            let end = n + i;
            if level.is_none()
                && (end - 35..=end).all(|j| adjacent(&times, j, step))
                && values[end - 36..end].iter().all(|v| v.is_finite())
            {
                *level = stability::local_level(&values[end - 36..end]);
            }
        }
    }
    let (mut lower, mut upper): (Vec<_>, Vec<_>) = point
        .iter()
        .zip(&levels)
        .map(|(&p, &phase)| {
            let margin = margin.max(tolerance(p));
            let limit = |fraction: f64| {
                if counts && p >= adaptive::MIN_LEVEL {
                    margin.min((fraction * p).max(1.5 * fit.sigma))
                } else {
                    margin
                }
            };
            let lo = p - limit(0.50);
            let hi = p + limit(0.60);
            let mut band = (if negative { lo } else { lo.max(0.) }, hi);
            if let Some(level) = phase.filter(|_| counts && !periods.is_empty()) {
                let noise = (0.30 * p).clamp(2. * fit.sigma, 3. * fit.sigma);
                band.0 = band.0.min((p - noise).max(0.8 * level));
                band.1 = band.1.max((p + noise).min(1.2 * level));
            }
            band
        })
        .unzip();
    let shifts = if dense || small {
        let context = stability::Context::new(history, step, &periods, fit.sigma, !dense);
        Some(context.adjust(history, data, &point, &mut lower, &mut upper))
    } else {
        None
    };
    let mut result = DetectionResult::from_bounds(
        data.timestamps.iter().copied().map(epoch_millis).collect(),
        data.values.to_vec(),
        point,
        lower,
        upper,
        "Conformal interval unavailable",
    )?;
    info.fallback = false;
    info.horizons.push(HorizonDiagnostics {
        buckets: 1,
        calibration_points: count,
        radius: width,
        prediction: result.values.last().copied(),
        observed: data.values.last().copied().filter(|v| v.is_finite()),
        alarm: result.anomalies.last() == Some(&1.),
    });
    if dense && stats.patterns_enabled {
        stats.latest_pattern =
            adaptive::apply_patterns(history, &mut result, step, patterns, Some(&levels));
    }
    let valid = result.validity.as_ref().unwrap();
    if let Some(shifts) = shifts.filter(|_| patterns.shifts) {
        for (i, side) in shifts.into_iter().enumerate() {
            if side != 0 && valid[i] {
                result.anomalies[i] = 1.;
                if i + 1 == data.len() && stats.latest_pattern.is_none() {
                    stats.latest_pattern = Some("sustained change".into());
                }
            }
        }
    }
    let period = match fit.plan {
        super::Plan::Phase(p) => Some(p),
        _ => periods.iter().copied().min(),
    };
    apply_horizons(
        all,
        period,
        step,
        counts.then_some(levels.as_slice()),
        &mut result,
        stats,
        &mut info,
    );
    stats.conformal = Some(info);
    Ok(Some(result))
}

fn apply_horizons(
    all: TimeSeriesInput,
    period: Option<usize>,
    step: i64,
    count_levels: Option<&[Option<f64>]>,
    result: &mut DetectionResult,
    stats: &mut ForecastDiagnostics,
    info: &mut ConformalDiagnostics,
) {
    let n = stats.history_points;
    let (train_end, cut) = split(n);
    let valid = result.validity.as_ref().unwrap();
    let lower = result.lower_bound.as_ref().unwrap();
    let upper = result.upper_bound.as_ref().unwrap();
    let period = period.filter(|&p| train_end / 3 >= p);
    let phase = phases(all, period, step);
    if let Some(levels) = count_levels.filter(|_| stats.shifts_enabled) {
        // A local transition is convincing when it is unexpected both at
        // this phase and relative to the recent level, and the model misses
        // more than one observation in the same direction.
        for (i, a) in aggregates(all, 4, &[], step)[n..].iter().enumerate() {
            let Some(a) = a else { continue };
            let diff = a.actual - a.prediction;
            let side = diff.signum();
            if i < 3
                || !valid[i]
                || !a.sustained
                || a.prediction < adaptive::MIN_LEVEL
                || diff.abs() <= 0.30 * a.prediction
            {
                continue;
            }
            let unexpected = |j: usize| {
                let x = result.observed_values[j];
                let p = result.values[j];
                side * (x - p) > 0.10 * p
                    && levels[j].is_none_or(|level| side * (x - level) > 0.20 * level)
            };
            if unexpected(i) && (i - 3..i).any(unexpected) {
                result.anomalies[i] = 1.;
                if i + 1 == result.values.len() {
                    stats.latest_pattern = Some("local level change".into());
                }
            }
        }
    }
    for k in [4, 16] {
        let estimates = aggregates(
            all,
            k,
            if period.is_some_and(|p| p >= k) {
                &phase
            } else {
                &[]
            },
            step,
        );
        let errors: Vec<_> = estimates[cut + k - 1..n]
            .iter()
            .flatten()
            .map(|a| (a.actual - a.prediction).abs())
            .collect();
        let m = errors.len();
        let Some(r) = radius(errors, info.coverage) else {
            continue;
        };
        let mut diag = HorizonDiagnostics {
            buckets: k,
            calibration_points: m,
            radius: r,
            ..Default::default()
        };
        for (i, pair) in estimates[n..].iter().enumerate() {
            let Some(a) = pair else { continue };
            let (p, x) = (a.prediction, a.actual);
            let confirmed = (period.is_some_and(|p| p >= k)
                && (x - p).abs() > 0.25 * p.abs()
                && (r < 0.5 * p.abs()
                    || (x - p).signum() * (result.observed_values[i] - result.values[i]) > 0.))
                || (x - p).signum() * (result.observed_values[i] - result.values[i])
                    > 0.6
                        * if x > p {
                            upper[i] - result.values[i]
                        } else {
                            result.values[i] - lower[i]
                        };
            let recovered = period.is_none()
                && count_levels
                    .and_then(|levels| levels[i])
                    .is_some_and(|level| (result.observed_values[i] - level).abs() <= 0.12 * level);
            let alarm = stats.shifts_enabled
                && !recovered
                && confirmed
                && (x - p).abs() > r
                && a.sustained
                && valid[i];
            if alarm {
                result.anomalies[i] = 1.;
                if i + 1 == result.values.len() {
                    stats.latest_pattern = Some(format!("{k}-bucket mean"));
                }
            }
            if i + 1 == result.values.len() {
                diag.prediction = Some(p);
                diag.observed = Some(x);
                diag.alarm = alarm;
            }
        }
        info.horizons.push(diag);
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{forecast_impl, parse_forecast_hyper_params, IntervalMode};
    use serde_json::json;

    #[test]
    fn finite_rank_and_coverage_validation() {
        let scores = || (1..=100).rev().map(f64::from).collect();
        assert_eq!(radius(scores(), 0.95), Some(96.));
        assert_eq!(radius(scores(), 0.99), Some(100.));
        assert_eq!(radius(vec![1.; 16], 0.99), None);
        for v in [0., 0.79, 1., 95.] {
            assert!(
                parse_forecast_hyper_params(&json!({"intervalMode":"conformal","coverage":v}))
                    .is_err()
            );
        }
    }

    #[test]
    fn drift_is_two_sided_and_cannot_be_triggered_by_one_spike() {
        for sign in [-1., 1.] {
            let mut model = Online::default();
            assert!(!model.learn(sign * 1e6, 1., 0.01));
            assert!(model.bias.abs() <= 0.03);
            for _ in 0..24 {
                assert!(!model.learn(0., 1., 0.01));
            }
            let mut events = 0;
            for _ in 0..14 {
                events += usize::from(model.learn(sign * 5. - model.bias, 1., 0.01));
            }
            assert_eq!(events, 1);
            assert!(model.fast > 0 && sign * model.bias > 4.);
            for _ in 0..20 {
                model.learn(0., 1., 0.01);
            }
            assert_eq!(model.fast, 0);
        }
    }

    #[test]
    fn gaps_and_missing_observations_clear_learning_and_pending_windows() {
        let params = Params {
            rate: 0.25,
            scale: 1.,
            negative: false,
            step: 1000,
        };
        let x = [2., 2., f64::NAN, 2., 2., 2., 2., 2., 2.];
        let t = [0., 1., 2., 3., 4., 6., 7., 8., 9.];
        let input = TimeSeriesInput::new(&t, &x);
        let mut info = ConformalDiagnostics::default();
        let pred = params.run(input, vec![1.; 9], &mut Online::default(), &mut info);
        assert_eq!([pred[1], pred[3], pred[5]], [1.25, 1., 1.]);
        assert_eq!(info.online_updates, 8);
        let windows = aggregates(input, 2, &[], 1000);
        assert!(windows[..8].iter().all(Option::is_none));
        assert!(windows[8].is_some());
    }

    #[test]
    fn multi_step_forecasts_precede_the_entire_window() {
        let times: Vec<_> = (0..160).map(f64::from).collect();
        let x: Vec<_> = (0..160).map(|i| 100. + f64::from(i % 32)).collect();
        for k in [4, 16] {
            let forecast = |v: &[f64]| {
                let input = TimeSeriesInput::new(&times, v);
                let phases = phases(input, Some(32), 1000);
                aggregates(input, k, &phases, 1000).pop().unwrap().unwrap()
            };
            let base = forecast(&x);
            let mut changed = x.clone();
            changed[160 - k..].fill(0.);
            let outage = forecast(&changed);
            assert_eq!(base.prediction, base.actual);
            assert_eq!(base.prediction, outage.prediction);
            assert!(outage.sustained && !base.sustained);
        }
    }

    #[test]
    fn tuning_is_independent_of_calibration_and_online_predictions_are_causal() {
        let t: Vec<_> = (0..660).map(f64::from).collect();
        let mut x: Vec<_> = (0..660).map(|i| 100. + f64::from(i % 30)).collect();
        let run = |v: &[f64], n: usize, end: usize, coverage: f64| {
            forecast_impl(
                TimeSeriesInput::new(&t[n..end], &v[n..end]),
                TimeSeriesInput::new(&t[..n], &v[..n]),
                &ForecasterOptions {
                    n_lags: Some(5),
                    num_threads: Some(1),
                    iteration_limit: Some(8),
                    periods: vec![30, 405],
                    auto_lags: true,
                    ..Default::default()
                },
                None,
                Policy {
                    bands: Default::default(),
                    mode: IntervalMode::Conformal,
                    coverage,
                    step_ms: Some(1000),
                    patterns: adaptive::PatternOptions {
                        shifts: true,
                        freezes: true,
                    },
                },
            )
            .unwrap()
        };
        let short = run(&x, 150, 170, 0.95);
        assert!(
            short
                .diagnostics
                .unwrap()
                .forecast
                .unwrap()
                .conformal
                .unwrap()
                .fallback
        );
        let a = run(&x, 600, 640, 0.95);
        x[630..].fill(999.);
        let b = run(&x, 600, 660, 0.95);
        assert_eq!(a.values[..31], b.values[..31]);
        assert_eq!(a.lower_bound.unwrap()[..31], b.lower_bound.unwrap()[..31]);
        assert_eq!(a.upper_bound.unwrap()[..31], b.upper_bound.unwrap()[..31]);
        assert_eq!(a.anomalies[..30], b.anomalies[..30]);
        assert_eq!(b.anomalies[30], 1.);
        let diagnostics = b.diagnostics.unwrap().forecast.unwrap();
        assert_eq!(diagnostics.period_pairs, [(30, 375), (405, 0)]);
        let info = diagnostics.conformal.unwrap();
        assert_eq!(
            (
                info.training_points,
                info.validation_points,
                info.online_updates
            ),
            (405, 75, 60)
        );
        assert_eq!(info.horizons.len(), 3);
        assert!(info.horizons.iter().skip(1).all(|h| h.alarm));
        x[480..600].fill(500.);
        let c = run(&x, 600, 660, 0.95);
        let other = c.diagnostics.unwrap().forecast.unwrap().conformal.unwrap();
        assert_eq!(
            (info.trees, info.learning_rate, info.validation_mae),
            (other.trees, other.learning_rate, other.validation_mae)
        );
        assert_ne!(info.horizons[0].radius, other.horizons[0].radius);
    }
    fn replay(history: &[f64], current: &[f64], step: i64, signed: bool) -> DetectionResult {
        let times: Vec<_> = (0..history.len() + current.len())
            .map(|i| i as f64 * step as f64 / 1000.)
            .collect();
        forecast_impl(
            TimeSeriesInput::new(&times[history.len()..], current),
            TimeSeriesInput::new(&times[..history.len()], history),
            &ForecasterOptions {
                periods: vec![(86_400_000 / step) as usize, (604_800_000 / step) as usize],
                auto_lags: true,
                allow_negative_bounds: Some(signed),
                ..Default::default()
            },
            None,
            Policy {
                bands: Default::default(),
                mode: IntervalMode::Conformal,
                coverage: 0.95,
                step_ms: Some(step),
                patterns: adaptive::PatternOptions {
                    shifts: true,
                    freezes: true,
                },
            },
        )
        .unwrap()
    }

    #[test]
    fn constant_history_recovers_immediately_after_one_spike() {
        for spike in [140., 0.] {
            let mut current = [100.; 288];
            current[0] = spike;
            let r = replay(&[100.; 288], &current, 300_000, false);
            assert!(r.validity.unwrap().iter().all(|v| *v));
            assert_eq!(r.anomalies[0], 1.);
            assert_eq!(r.anomalies.iter().sum::<f64>(), 1.);
            assert_eq!(
                r.diagnostics
                    .unwrap()
                    .forecast
                    .unwrap()
                    .conformal
                    .unwrap()
                    .drift_events,
                0
            );
        }
    }

    #[test]
    fn constant_history_learns_confirmed_shifts_in_both_directions() {
        for level in [60., 140.] {
            let mut current = [100.; 96];
            current[..48].fill(level);
            current[2] = 1e6;
            let r = replay(&[100.; 600], &current, 300_000, false);
            assert_eq!(r.values[0], 100.);
            assert!((r.values[40] - level).abs() < 0.01);
            assert!((r.values[95] - 100.).abs() < 0.01);
            assert_eq!(
                r.diagnostics
                    .unwrap()
                    .forecast
                    .unwrap()
                    .conformal
                    .unwrap()
                    .drift_events,
                2
            );
        }
    }

    #[test]
    fn signed_short_history_keeps_negative_bounds() {
        let values: Vec<_> = (0..192).map(|i| -60. + f64::from(i % 7)).collect();
        let r = replay(&values[..168], &values[168..], 3_600_000, true);
        assert!(r.validity.unwrap().iter().all(|v| *v));
        assert!(r.lower_bound.unwrap().iter().all(|&v| v < 0.));
        let stats = r.diagnostics.unwrap().forecast.unwrap();
        assert!(stats.conformal.unwrap().fallback);
        assert!(!stats.calibration_enabled);
        assert_eq!(stats.interval_mode, "standard");
    }
}
