//! Score each epoch-aligned model window with its own strictly earlier history.
//! A zoom into a window replays its prefix before discarding hidden rows.
use crate::detection_query_plan::{DetectionQueryPlan, MAX_RAW_POINTS_PER_QUERY};
use hashlink::LinkedHashMap;
use rsod_core::types::epoch_millis as ms;
use rsod_core::{
    DetectOutput, DetectRequest, DetectionResult, Detector, Result, RsodError, TimeSeriesInput,
};
use std::sync::{Arc, LazyLock, Mutex};

#[derive(Debug, Clone, Copy)]
pub struct Schedule {
    pub from: i64,
    pub to: i64,
    /// Original evaluation end, retained when the pipeline slices this schedule.
    pub query_end: i64,
    pub cadence: i64,
    pub history: i64,
}

impl Schedule {
    pub fn new(plan: &DetectionQueryPlan, cadence: i64, context: bool) -> Result<Self> {
        if cadence <= 0 {
            return Err(RsodError::Validation("invalid model cadence"));
        }
        let from = plan.eval_range.from.timestamp_millis();
        let to = plan.eval_range.to.timestamp_millis();
        let history = from
            - if context {
                plan.context_range.from
            } else {
                plan.history_range.from
            }
            .timestamp_millis();
        let schedule = Self {
            from,
            to,
            query_end: to,
            cadence,
            history,
        };
        let extra = from.rem_euclid(cadence) / plan.detect_interval_ms;
        if (plan.expected_eval_points + plan.expected_history_points + 8).saturating_add(extra)
            > MAX_RAW_POINTS_PER_QUERY
        {
            return Err(RsodError::BudgetExceeded(
                "aligned history exceeds raw point budget".into(),
            ));
        }
        Ok(schedule)
    }
    pub fn start(self, step: i64) -> Result<chrono::DateTime<chrono::Utc>> {
        let first = self
            .from
            .checked_sub(self.from.rem_euclid(self.cadence))
            .and_then(|t| t.checked_sub(self.history))
            .ok_or(RsodError::Validation("anchor outside time range"))?;
        chrono::DateTime::from_timestamp_millis(first.saturating_sub(first.rem_euclid(step)))
            .ok_or(RsodError::Validation("anchor outside time range"))
    }
}

type Key = [u8; 32];
const BUDGET: usize = 32 * 1024 * 1024;
#[derive(Default)]
struct Cache {
    entries: LinkedHashMap<Key, (Arc<DetectOutput>, usize)>,
    bytes: usize,
}
impl Cache {
    fn put(&mut self, key: Key, value: Arc<DetectOutput>) {
        // Seven numeric columns, validity, diagnostics and index overhead.
        let bytes = 1024 + 64 * value.result.timestamps.len();
        if bytes > BUDGET / 4 || self.entries.contains_key(&key) {
            return;
        }
        while self.bytes + bytes > BUDGET {
            let Some((_, (_, size))) = self.entries.pop_front() else {
                break;
            };
            self.bytes -= size;
        }
        self.entries.insert(key, (value, bytes));
        self.bytes += bytes;
    }
}
static CACHE: LazyLock<Mutex<Cache>> = LazyLock::new(Default::default);

fn fingerprint(hash: &mut blake3::Hasher, input: TimeSeriesInput<'_>) {
    hash.update(&input.len().to_le_bytes());
    hash.update(bytemuck::cast_slice(input.timestamps));
    hash.update(bytemuck::cast_slice(input.values));
}

fn append(dst: &mut DetectionResult, src: &DetectionResult, start: usize) {
    dst.timestamps.extend_from_slice(&src.timestamps[start..]);
    dst.values.extend_from_slice(&src.values[start..]);
    dst.observed_values
        .extend_from_slice(&src.observed_values[start..]);
    dst.anomalies.extend_from_slice(&src.anomalies[start..]);
    fn extend<T: Copy>(dst: &mut Option<Vec<T>>, src: &Option<Vec<T>>, start: usize) {
        if let (Some(out), Some(input)) = (dst, src) {
            out.extend_from_slice(&input[start..]);
        }
    }
    extend(&mut dst.scores, &src.scores, start);
    extend(&mut dst.validity, &src.validity, start);
    extend(&mut dst.upper_bound, &src.upper_bound, start);
    extend(&mut dst.lower_bound, &src.lower_bound, start);
    dst.diagnostics = src.diagnostics.clone();
}

fn empty_like(source: &DetectOutput) -> DetectOutput {
    let r = &source.result;
    DetectOutput {
        method: source.method.clone(),
        result: DetectionResult {
            timestamps: vec![],
            values: vec![],
            observed_values: vec![],
            anomalies: vec![],
            scores: r.scores.as_ref().map(|_| vec![]),
            validity: r.validity.as_ref().map(|_| vec![]),
            diagnostics: None,
            upper_bound: r.upper_bound.as_ref().map(|_| vec![]),
            lower_bound: r.lower_bound.as_ref().map(|_| vec![]),
        },
    }
}

pub fn evaluate(
    engine: &dyn Detector,
    request: &DetectRequest<'_>,
    plan: Schedule,
) -> Result<Option<DetectOutput>> {
    let last = request
        .history
        .timestamps
        .partition_point(|&t| ms(t) < plan.from);
    let first = request
        .current
        .timestamps
        .partition_point(|&t| ms(t) < plan.from);
    let stop = request
        .current
        .timestamps
        .partition_point(|&t| ms(t) < plan.to);
    if first == stop {
        return Ok(None);
    }
    let times = [
        &request.history.timestamps[..last],
        &request.current.timestamps[first..stop],
    ]
    .concat();
    let values = [
        &request.history.values[..last],
        &request.current.values[first..stop],
    ]
    .concat();
    let columns = |lo: usize, hi: usize| TimeSeriesInput::new(&times[lo..hi], &values[lo..hi]);
    let mut identity = blake3::Hasher::new();
    let scope = request.storage.map_or("", |db| db.namespace());
    identity.update(&serde_json::to_vec(&(
        scope,
        engine.name(),
        &request.uuid,
        request.interval_ms,
        &request.hyper_params,
    ))?);
    let mut output = None;
    let mut index = last;
    let mut work = 0usize;
    while index < times.len() {
        if request.is_cancelled() {
            return Err(RsodError::Cancelled);
        }
        let time = ms(times[index]);
        let anchor = time - time.rem_euclid(plan.cadence);
        let next = anchor.saturating_add(plan.cadence);
        let end = times.partition_point(|&t| ms(t) < next);
        let begin = times[..index].partition_point(|&t| ms(t) < anchor);
        let lo = times[..begin].partition_point(|&t| ms(t) < anchor.saturating_sub(plan.history));
        work = work.saturating_add(end - lo);
        // Bound repeated reads of overlapping training history for extremely
        // short custom retraining periods within a single block.
        if work > 64_000_000 {
            return Err(RsodError::BudgetExceeded(
                "too many overlapping training windows".into(),
            ));
        }
        let history = columns(lo, begin);
        let current = columns(begin, end);
        let mut hash = identity.clone();
        hash.update(&anchor.to_le_bytes());
        fingerprint(&mut hash, history);
        let mut req = DetectRequest {
            history,
            current,
            uuid: request.uuid.clone(),
            interval_ms: request.interval_ms,
            hyper_params: request.hyper_params.clone(),
            storage: request.storage,
            cancelled: request.cancelled.clone(),
        };
        // A block may end halfway through a model window. Only the tail of
        // the entire forecast query may update the persisted booster.
        let forecast_replay =
            engine.name() == "forecast" && (plan.to < plan.query_end || end < times.len());
        if forecast_replay {
            req.storage = None;
        }
        // Fingerprinting the full prefix keeps a partial day's result distinct
        // from a later evaluation that extends it or backfills observations.
        let cacheable = if engine.name() == "forecast" {
            forecast_replay
        } else {
            next < plan.to
        };
        let key = if cacheable && !req.uuid.is_empty() {
            fingerprint(&mut hash, current);
            Some(*hash.finalize().as_bytes())
        } else {
            None
        };
        let cached = key.and_then(|k| CACHE.lock().ok()?.entries.to_back(&k).map(|v| v.0.clone()));
        let segment = if let Some(value) = cached {
            crate::metrics::WINDOW_HITS.inc();
            value
        } else {
            let value = Arc::new(engine.detect(&req)?);
            if request.is_cancelled() {
                return Err(RsodError::Cancelled);
            }
            if let Some(k) = key {
                if let Ok(mut cache) = CACHE.lock() {
                    cache.put(k, value.clone());
                }
            }
            value
        };
        let skip = segment
            .result
            .timestamps
            .partition_point(|&t| t < plan.from);
        let out = output.get_or_insert_with(|| empty_like(&segment));
        append(&mut out.result, &segment.result, skip);
        index = end;
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rsod_core::detector_by_name;
    use serde_json::json;
    const STEP: i64 = 300_000;
    const DAY: i64 = 86_400_000;

    fn run(name: &str, from: i64, to: i64, change: Option<i64>, id: &str) -> DetectionResult {
        run_block(name, from, to, to, change, id)
    }

    fn run_block(
        name: &str,
        from: i64,
        to: i64,
        query_end: i64,
        mut change: Option<i64>,
        id: &str,
    ) -> DetectionResult {
        crate::pipeline::assert_engines_registered();
        let engine = detector_by_name(
            if matches!(
                name,
                "timeStack" | "calibrated" | "events" | "breakout" | "guard" | "grid"
            ) {
                "dynamics"
            } else {
                name
            },
        )
        .unwrap();
        let params = match name {
            "kmeans" => {
                json!({"trainWindowSecs":10800,"retrainEverySecs":10800,"maxModels":3,"minModelsForAlert":3,"minTrainVectors":15,"seed":42,"v2":{"profile":"seasonal","smoothing":0.7,"windowPoints":3,"confirmPoints":2,"recoveryPoints":3,"noiseFilter":true}})
            }
            "forecast" => json!({"periods":"1h","numThreads":1,"iterationLimit":4,"seed":42}),
            "timeStack" => json!({"timeStack":{"timeShiftUnit":"1h"}}),
            "grid" => json!({"timeStack":{"timeShiftUnit":"6h","residualCoverage":0.98,
                "alignToInterval":true, "adaptHighLevel":true, "reduceOnly":true}}),
            "guard" => json!({"timeStack":{"timeShiftUnit":"6h","residualCoverage":0.98,
                "adaptHighLevel":true, "reduceOnly":true, "historyGuard":{"min":0,"max":100,"reserveShifts":5}}}),
            "breakout" => {
                json!({"timeStack":{"timeShiftUnit":"6h","residualCoverage":0.98,"adaptHighLevel":true,"earlyBreakout":true}})
            }
            "events" => {
                json!({"timeStack":{"timeShiftUnit":"6h","residualCoverage":0.98,"adaptHighLevel":true}})
            }
            "calibrated" => json!({"timeStack":{"timeShiftUnit":"6h","residualCoverage":0.98}}),
            _ => json!({"trend":"daily"}),
        };
        let plan = DetectionQueryPlan::new(
            chrono::DateTime::from_timestamp_millis(from).unwrap(),
            chrono::DateTime::from_timestamp_millis(query_end).unwrap(),
            if to - from > DAY { 3600000 } else { 1000 },
            STEP,
            STEP,
            3 * DAY,
            800,
        )
        .unwrap();
        let mut schedule = Schedule::new(
            &plan,
            engine.anchor_interval_ms(&params).unwrap(),
            name == "kmeans",
        )
        .unwrap();
        schedule.to = to;
        let start = schedule.start(STEP).unwrap().timestamp_millis();
        let split = ((from - start) / STEP) as usize;
        let times: Vec<_> = (start..=to)
            .step_by(STEP as usize)
            .map(|t| {
                let jitter = if name == "grid" {
                    (t / STEP).rem_euclid(17) * 1000
                } else {
                    0
                };
                (t + jitter) as f64 / 1000.
            })
            .collect();
        let values: Vec<_> = times
            .iter()
            .map(|&t| {
                if change == Some(ms(t)) {
                    change = None;
                    return 1234.;
                }
                let i = ms(t) / STEP;
                if (12 * 288 - 5..12 * 288 + 6).contains(&i) {
                    10000.
                } else if i % 53 < 4 {
                    300.
                } else {
                    10. + (i % 17) as f64
                }
            })
            .collect();
        let req = DetectRequest {
            storage: None,
            uuid: uuid::Uuid::new_v5(&uuid::Uuid::NAMESPACE_OID, id.as_bytes()).to_string(),
            history: TimeSeriesInput::new(&times[..=split], &values[..=split]),
            current: TimeSeriesInput::new(&times[split..], &values[split..]),
            hyper_params: params,
            interval_ms: STEP,
            cancelled: None,
        };
        evaluate(engine, &req, schedule).unwrap().unwrap().result
    }

    #[test]
    fn zoom_preserves_raw_flags_and_bounds_across_anchor_boundaries() {
        let end = 12 * DAY + 7 * STEP;
        for name in [
            "kmeans",
            "dynamics",
            "timeStack",
            "calibrated",
            "events",
            "breakout",
            "guard",
            "grid",
            "forecast",
        ] {
            let week = run(name, end - 7 * DAY, end, None, "week");
            assert_eq!(week.timestamps.len(), 7 * 288);
            assert!(
                week.anomalies.contains(&1.),
                "{name} has no positive signal"
            );
            for duration in [DAY, 3_600_000] {
                let short = run(name, end - duration, end, None, "short");
                let i = week.timestamps.len() - short.timestamps.len();
                assert_eq!(short.timestamps.len(), (duration / STEP) as usize);
                assert_eq!(short.timestamps, week.timestamps[i..]);
                assert_eq!(short.anomalies, week.anomalies[i..], "{name}");
                if matches!(
                    name,
                    "timeStack" | "calibrated" | "events" | "breakout" | "guard" | "grid"
                ) {
                    assert_eq!(short.values, week.values[i..]);
                }
                if let Some(valid) = short.validity {
                    assert!(valid.iter().all(|v| *v));
                    assert_eq!(valid, week.validity.as_ref().unwrap()[i..]);
                }
                if let Some(bounds) = short.upper_bound {
                    for (a, b) in bounds.iter().zip(&week.upper_bound.as_ref().unwrap()[i..]) {
                        assert!((a - b).abs() < 1e-6, "{name}: {a} {b}");
                    }
                }
            }
        }
    }

    #[test]
    fn partial_forecast_blocks_reuse_only_matching_observations() {
        let start = 6 * DAY;
        let block = |points, edit| {
            run_block(
                "forecast",
                start,
                start + points * STEP,
                start + DAY,
                edit,
                "partial",
            )
        };
        let first = block(12, None);
        let hits = crate::metrics::WINDOW_HITS.get();
        let repeat = block(12, None);
        assert!(crate::metrics::WINDOW_HITS.get() > hits);
        assert_eq!(first.values, repeat.values);
        let extended = block(24, None);
        assert_eq!(extended.timestamps.len(), 24);
        assert_eq!(&extended.values[..12], &first.values);
        let edited = block(12, Some(start + STEP));
        assert_eq!(edited.observed_values[1], 1234.);
        assert_eq!(edited.anomalies[1], 1.);
    }

    #[test]
    fn historical_cache_reuses_overlap_but_rechecks_backfills() {
        let start = 6 * DAY;
        let run_range = |edit| run("kmeans", start, start + DAY, edit, "cache");
        let first = run_range(None);
        let hits = crate::metrics::WINDOW_HITS.get();
        let repeat = run_range(None);
        assert!(crate::metrics::WINDOW_HITS.get() >= hits + 7);
        assert_eq!(first.anomalies, repeat.anomalies);
        let edited = run_range(Some(start + STEP));
        assert_eq!(edited.observed_values[1], 1234.);
        let fresh = run("kmeans", start, start + DAY, Some(start + STEP), "fresh");
        assert_eq!(edited.scores, fresh.scores);
        assert_ne!(first.scores, edited.scores);
    }
}
